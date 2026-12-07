"""Fixed SAE track (runbook Part Eighteen): one Top-K SAE trained on family f0, frozen, applied to everything.

Discovery = warm_f0 @8 + the six f0 branches @40, SAE-bank train prompts (layer 24). Validation prompts choose K and
the seed. Family f1 and the final-test prompts are never used for any choice. Runs on a GPU when available.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from analysis.full.ids import read_jsonl, sha256_file, stable_seed, write_json, write_jsonl

LAYER = 24
WIDTH_MULT = 8
K_CANDIDATES = (16, 32, 64)
SEEDS = (0, 1, 2)
LR, BATCH, MAX_EPOCHS, PATIENCE, MIN_EPOCHS, PILOT_EPOCHS = 1e-4, 2048, 50, 5, 15, 10
# AuxK (Gao et al. 2024, "Scaling and evaluating sparse autoencoders", cited by the runbook): features that did not
# fire during the previous epoch reconstruct the main reconstruction error with their own top-k_aux; this revives
# dead latents. OFF = the runbook architecture exactly; ON = post-freeze change (run "analysis_sae_auxk").
AUXK = {"enabled": False, "k_aux": 512, "coef": 1 / 32}


def _torch():
    import torch

    return torch, ("cuda" if torch.cuda.is_available() else "cpu")


class TopKSAE:
    def __init__(self, d, width, k, seed, b_dec_init, device):
        torch, _ = _torch()
        g = torch.Generator().manual_seed(seed)
        W = torch.randn(width, d, generator=g)
        W = W / W.norm(dim=1, keepdim=True)
        self.W_dec = W.clone().to(device).requires_grad_(True)
        self.W_enc = W.T.clone().contiguous().to(device).requires_grad_(True)
        self.b_enc = torch.zeros(width, device=device, requires_grad=True)
        self.b_dec = torch.tensor(b_dec_init, device=device, dtype=torch.float32).requires_grad_(True)
        self.k, self.width = k, width
        self.tie = (-torch.arange(width, device=device, dtype=torch.float32) * 1e-12)

    def params(self):
        return [self.W_enc, self.b_enc, self.W_dec, self.b_dec]

    def encode(self, x):
        torch, _ = _torch()
        pre = (x - self.b_dec) @ self.W_enc + self.b_enc
        pos = torch.relu(pre).float()  # select in float32 so the 1e-12 tie offset is representable
        vals, idx = torch.topk(pos + self.tie, self.k, dim=1)  # deterministic tie-break: lower index wins
        z = torch.zeros_like(pos).scatter_(1, idx, pos.gather(1, idx))
        return z

    def decode(self, z):
        return z @ self.W_dec + self.b_dec

    def state(self):
        return {k: v.detach().cpu().numpy() for k, v in zip(("W_enc", "b_enc", "W_dec", "b_dec"), self.params())}


def geometric_median(X, iters=20):
    m = X.mean(0)
    for _ in range(iters):
        d = np.linalg.norm(X - m, axis=1)
        w = 1 / np.maximum(d, 1e-8)
        m = (X * w[:, None]).sum(0) / w.sum()
    return m


def _metrics(sae, X, mean_val=None):
    torch, dev = _torch()
    se, tot, active, counts, cos = 0.0, 0.0, [], None, []
    mv = torch.tensor(X.mean(0) if mean_val is None else mean_val, device=dev)
    with torch.no_grad():
        for b in range(0, len(X), 4096):
            x = torch.tensor(X[b:b + 4096], device=dev)
            z = sae.encode(x)
            xh = sae.decode(z)
            se += float(((xh - x) ** 2).sum())
            tot += float(((x - mv) ** 2).sum())
            active.append((z > 0).sum(1).cpu().numpy())
            c = (z > 0).sum(0).cpu().numpy()
            counts = c if counts is None else counts + c
            cos.append(torch.nn.functional.cosine_similarity(xh, x, dim=1).cpu().numpy())
    n = len(X)
    act = np.concatenate(active)
    per100k = counts * (100_000 / n)
    return {"mse": se / (n * X.shape[1]), "explained_variance": 1 - se / tot,
            "dead_rate": float(np.mean(per100k < 5)), "mean_active": float(act.mean()),
            "frac_rows_below_k": float(np.mean(act < sae.k)), "max_feature_freq": float((counts / n).max()),
            "median_cosine": float(np.median(np.concatenate(cos)))}


def train(X, Xv, k, seed, epochs, b_dec_init, out_dir, log):
    torch, dev = _torch()
    d = X.shape[1]
    sae = TopKSAE(d, WIDTH_MULT * d, k, seed, b_dec_init, dev)
    opt = torch.optim.AdamW(sae.params(), lr=LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    Xt = torch.tensor(X, device=dev)
    best, best_state, bad, hist = None, None, 0, []
    batch = BATCH
    dead = torch.zeros(sae.width, dtype=torch.bool, device=dev)
    fired = torch.zeros(sae.width, dtype=torch.bool, device=dev)
    for ep in range(epochs):
        perm = np.random.default_rng(stable_seed("sae-epoch", seed, ep) % 2**32).permutation(len(X))
        t = time.time()
        for b in range(0, len(X), batch):
            x = Xt[perm[b:b + batch]]
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                z = sae.encode(x)
                xh = sae.decode(z)
            loss = ((xh.float() - x) ** 2).mean()
            fired |= (z > 0).any(0)
            if AUXK["enabled"] and bool(dead.any()):
                pre = torch.relu((x - sae.b_dec) @ sae.W_enc + sae.b_enc).masked_fill(~dead, 0.0)
                ka = int(min(AUXK["k_aux"], int(dead.sum())))
                v, i = torch.topk(pre, ka, dim=1)
                za = torch.zeros_like(pre).scatter_(1, i, v)
                e = (x - xh.float()).detach()
                ea = za @ sae.W_dec
                loss = loss + AUXK["coef"] * ((ea - e) ** 2).mean() / ((e ** 2).mean() + 1e-12)
            opt.zero_grad()
            loss.backward()
            with torch.no_grad():  # remove the decoder-parallel gradient component
                W, G = sae.W_dec, sae.W_dec.grad
                G -= (G * W).sum(1, keepdim=True) * W
            torch.nn.utils.clip_grad_norm_(sae.params(), 1.0)
            opt.step()
            with torch.no_grad():
                sae.W_dec /= sae.W_dec.norm(dim=1, keepdim=True)
        dead = ~fired
        fired = torch.zeros_like(fired)
        m = _metrics(sae, Xv)
        m.update(epoch=ep, seconds=round(time.time() - t, 1), train_dead_frac=float(dead.float().mean()))
        hist.append(m)
        log(f"K={k} seed={seed} epoch {ep}: val mse {m['mse']:.5f} EV {m['explained_variance']:.4f} dead {m['dead_rate']:.3f}")
        if best is None or m["mse"] < best - 1e-6:
            best, best_state, bad = m["mse"], sae.state(), 0
        else:
            bad += 1
            if ep + 1 >= MIN_EPOCHS and bad >= PATIENCE:
                break
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "model.npz"), **best_state)
    write_json(os.path.join(out_dir, "history.json"), hist)
    for kk, v in zip(("W_enc", "b_enc", "W_dec", "b_dec"), sae.params()):
        v.data = torch.tensor(best_state[kk], device=dev)
    return sae, _metrics(sae, Xv)


def _load_bank(store, ckpts, splits):
    out = {}
    for c in ckpts:
        pids, X = store.load(c, "fixed_sae", LAYER, splits)
        out[c] = (pids, X)
    return out


def run_sae(store, out, auxk: bool = False):
    torch, dev = _torch()
    AUXK["enabled"] = auxk
    if auxk:
        write_json(os.path.join(out, "post_freeze_change.json"),
                   {"post_freeze_change": True, "change": "AuxK auxiliary loss (k_aux=512, coef=1/32), Gao et al. 2024",
                    "reason": "the runbook-exact Top-K SAE failed the dead-feature gate (76% dead > 20%); width, K grid, "
                              "seeds, data, normalization, selection rules and f0->f1 replication are unchanged",
                    "original_attempt": "analysis_sae (status failed, kept)"})
    log_path = os.path.join(out, "train.log")

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    disc = store.sel["sae_discovery_checkpoints"]
    repl = store.sel["sae_replication_checkpoints"]
    tr = _load_bank(store, disc, "train")
    va = _load_bank(store, disc, "validation")
    missing = [c for c, (p, X) in tr.items() if X is None]
    if missing:
        write_json(os.path.join(out, "MISSING_INPUTS.json"), {"missing": missing})
        return
    common = set.intersection(*[set(p) for p, _ in tr.values()])  # intersection of prompt ids (never oversample)
    X = np.vstack([X[[i for i, p in enumerate(pids) if p in common]] for pids, X in tr.values()])
    Xv = np.vstack([X_ for _, X_ in va.values()])
    mean = X.mean(0)
    rms = float(np.sqrt(((X - mean) ** 2).mean()))
    np.savez(os.path.join(out, "normalization.npz"), mean=mean, rms=rms)
    norm = lambda A: ((A - mean) / max(rms, 1e-8)).astype(np.float32)  # noqa: E731
    Xn, Xvn = norm(X), norm(Xv)
    sub = Xn[np.random.default_rng(stable_seed("sae-gm") % 2**32).permutation(len(Xn))[:10_000]]
    b0 = geometric_median(sub)
    log(f"discovery rows {len(Xn)} x {Xn.shape[1]}, validation rows {len(Xvn)}, device {dev}")

    pilots = {}
    for k in K_CANDIDATES:
        _, m = train(Xn, Xvn, k, 0, PILOT_EPOCHS, b0, os.path.join(out, "pilots", f"k_{k}"), log)
        m["selection_score"] = m["explained_variance"] - 0.10 * m["dead_rate"]
        pilots[k] = m
    ok = [k for k in K_CANDIDATES if pilots[k]["explained_variance"] >= 0.90 and pilots[k]["dead_rate"] <= 0.20]
    K = min(ok) if ok else max(K_CANDIDATES, key=lambda k: (round(pilots[k]["selection_score"], 6), -k))
    write_json(os.path.join(out, "pilots.json"), {"pilots": pilots, "selected_k": K, "rule_met": bool(ok)})
    seeds = {}
    models = {}
    for s in SEEDS:
        sae, m = train(Xn, Xvn, K, s, MAX_EPOCHS, b0, os.path.join(out, "seeds", f"seed_{s}"), log)
        seeds[s], models[s] = m, sae
    good = [s for s in SEEDS if seeds[s]["dead_rate"] <= 0.10]
    chosen = min(good, key=lambda s: (seeds[s]["mse"], s)) if good else max(
        SEEDS, key=lambda s: (round(seeds[s]["explained_variance"] - 0.10 * seeds[s]["dead_rate"], 6), -s))
    sae = models[chosen]
    os.makedirs(os.path.join(out, "frozen"), exist_ok=True)
    np.savez(os.path.join(out, "frozen", "model.npz"), **sae.state())
    with open(os.path.join(out, "frozen", "model_sha256.txt"), "w") as f:
        f.write(sha256_file(os.path.join(out, "frozen", "model.npz")) + "\n")
    q = seeds[chosen]
    gates = {"finite": bool(all(np.isfinite(v).all() for v in sae.state().values())),
             "explained_variance>=0.85": q["explained_variance"] >= 0.85,
             "rows_below_k<0.001": q["frac_rows_below_k"] < 0.001, "dead_rate<=0.20": q["dead_rate"] <= 0.20,
             "max_feature_freq<=0.50": q["max_feature_freq"] <= 0.50, "median_cosine>=0.90": q["median_cosine"] >= 0.90}
    # held-out f1 final-test quality (reported, never used for choices)
    f1test = _load_bank(store, repl, "final_test")
    if all(X_ is not None for _, X_ in f1test.values()):
        q_f1 = _metrics(sae, norm(np.vstack([X_ for _, X_ in f1test.values()])))
    else:
        q_f1 = None
    status = "validated" if all(gates.values()) else "failed"
    write_json(os.path.join(out, "quality.json"), {"selected_k": K, "selected_seed": chosen, "seeds": seeds,
                                                   "gates": gates, "status": status,
                                                   "error_code": None if status == "validated" else "INVALID_SAE_QUALITY",
                                                   "f1_final_test_quality": q_f1})
    log(f"frozen SAE: K={K} seed={chosen} gates={gates}")
    features(store, out, sae, norm, disc, repl, status)


def _encode(sae, A, batch=4096):
    torch, dev = _torch()
    outs = []
    with torch.no_grad():
        for b in range(0, len(A), batch):
            outs.append(sae.encode(torch.tensor(A[b:b + batch], device=dev)).cpu().numpy())
    return np.concatenate(outs)


def features(store, out, sae, norm, disc, repl, status):
    """Reward-associated features: discovered in f0 (train prompts), frozen, replicated on f1 final-test prompts."""
    from scipy.stats import ttest_1samp

    from analysis.full.analyze import bh

    rows = store.rows("fixed_sae")

    def z_of(c, split):
        pids, X = store.load(c, "fixed_sae", LAYER, split)
        return pids, _encode(sae, norm(X))

    def reward_diff(f, split):
        """Per-prompt (distance - semantic) feature difference, averaged over the two sampling copies; and per copy."""
        per_copy, pids0 = [], None
        for s in (0, 1):
            pd_, zd = z_of(f"branch_f{f}_distance_r{s}__iter_0040", split)
            ps_, zs = z_of(f"branch_f{f}_semantic_r{s}__iter_0040", split)
            assert pd_ == ps_
            pids0 = pd_
            per_copy.append(zd - zs)
        return pids0, (per_copy[0] + per_copy[1]) / 2, per_copy

    pids, diff, copies = reward_diff(0, "train")
    _, zall = z_of("branch_f0_distance_r0__iter_0040", "train")
    sd = np.sqrt(np.var(np.concatenate([zall, zall - diff]), axis=0)) + 1e-8
    eff = diff.mean(0) / sd
    top = np.argsort(-np.abs(eff))[:100]
    frozen = [{"feature": int(j), "discovery_effect": float(eff[j]), "sign": int(np.sign(eff[j]))} for j in top]
    write_jsonl(os.path.join(out, "reward_candidates_frozen.jsonl"), frozen)
    with open(os.path.join(out, "reward_candidates_frozen.sha256"), "w") as f:
        f.write(sha256_file(os.path.join(out, "reward_candidates_frozen.jsonl")) + "\n")
    # replication: f1, final-test prompts; unit = room family (both prompts of a room averaged)
    pids1, diff1, copies1 = reward_diff(1, "final_test")
    fam = {}
    for i, p in enumerate(pids1):
        fam.setdefault(rows[p]["family_id"], []).append(i)
    groups = list(fam.values())
    _, z1 = z_of("branch_f1_distance_r0__iter_0040", "final_test")
    sd1 = np.sqrt(np.var(np.concatenate([z1, z1 - diff1]), axis=0)) + 1e-8
    rep = []
    for c in frozen:
        j = c["feature"]
        per_room = np.array([diff1[g, j].mean() for g in groups])
        t = ttest_1samp(per_room, 0.0)
        e1 = float(diff1[:, j].mean() / sd1[j])
        copy_signs = [int(np.sign(cp[:, j].mean())) for cp in copies1]
        rep.append({**c, "f1_effect": e1, "p": float(t.pvalue) if np.isfinite(t.pvalue) else 1.0,
                    "f1_copy_signs": copy_signs, "sign_match": int(np.sign(e1)) == c["sign"]})
    for r, q in zip(rep, bh([r["p"] for r in rep])):
        r["q"] = q
        r["replicates"] = bool(r["sign_match"] and q < 0.05 and abs(r["f1_effect"]) >= 0.20)
        r["replicates_both_copies"] = bool(r["replicates"] and all(s == r["sign"] for s in r["f1_copy_signs"]))
    write_jsonl(os.path.join(out, "replication_f1.jsonl"), rep)
    n_rep = sum(r["replicates"] for r in rep)
    n_rep2 = sum(r["replicates_both_copies"] for r in rep)
    # positive-control style comparison: same procedure for sampling copy (r0 vs r1, same reward) in f0 -> f1
    examples = {}
    for r in rep:
        if r["replicates"]:
            j = r["feature"]
            order = np.argsort(-z1[:, j])
            examples[j] = {"top": [{"prompt_id": pids1[i], "activation": float(z1[i, j]),
                                    "mission": rows[pids1[i]]["mission"], "labels": rows[pids1[i]]["labels"]} for i in order[:50]],
                           "low": [{"prompt_id": pids1[i], "activation": float(z1[i, j])} for i in order[-50:]]}
    os.makedirs(os.path.join(out, "examples"), exist_ok=True)
    for j, ex in examples.items():
        write_json(os.path.join(out, "examples", f"feature_{j}.json"), ex)
    # feature statistics per checkpoint (final-test split)
    stats = []
    for c in sorted(set(store.sel["datasets"]["fixed_sae"]["checkpoints"])):
        p_, X_ = store.load(c, "fixed_sae", LAYER, "final_test")
        if X_ is None:
            continue
        z = _encode(sae, norm(X_))
        stats.append({"checkpoint_id": c, "mean_active_features": float((z > 0).sum(1).mean()),
                      "frac_features_ever_active": float(((z > 0).sum(0) > 0).mean()),
                      **{f"freq_feature_{r['feature']}": float((z[:, r["feature"]] > 0).mean()) for r in rep[:5]}})
    write_json(os.path.join(out, "feature_stats.json"), stats)
    lines = [f"Frozen SAE status: **{status}** (see quality.json).",
             f"Reward-associated features: 100 frozen from f0 (train prompts, iteration 40, distance vs semantic averaged over "
             f"2 sampling copies); replication on held-out family f1, final-test prompts, room families as units, BH over the 100.",
             "", f"- replicate (sign match, q<0.05, |effect|>=0.20): **{n_rep}/100**",
             f"- replicate AND same sign in both f1 sampling copies: **{n_rep2}/100**",
             f"- sign agreement f0 -> f1 among the 100: {sum(r['sign_match'] for r in rep)}/100 (50 expected by chance)",
             "", "Caveat: f1 is one held-out training family (2 sampling copies per reward), so this tests transfer to one "
             "independent family; room families are the statistical unit."]
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("# Fixed SAE track\n\n" + "\n".join(lines) + "\n")
    write_json(os.path.join(out, "result.json"), {"status": status, "replicated": n_rep, "replicated_both_copies": n_rep2,
                                                  "sign_agreement": sum(r["sign_match"] for r in rep)})
