"""Does the REWARD leave a signature that generalizes across training seeds?

    python -m analysis.reward_signature [--tags auto] [--layers 13,19,24,28] [--out results/probing/reward_signature]

The test that separates "reward effect" from "seed effect" directly:
  features   the RL update of every probe state, D_r(state) = H_r(state) - H_base(state), for the final
             checkpoint of every run r (both rewards, every seed with a probing dir)
  classifier linear (ridge, closed form) predicting the reward label (distance vs semantic) from D
  test       LEAVE-ONE-SEED-OUT: train on the runs of all other seeds, test on the held-out seed's two runs.
             Chance = 50%. A reward signature consistent across seeds gives held-out accuracy >> 50%;
             seed-specific differences give ~50% (or a coin flip per held-out seed).
  null       run-level label permutation: reassign the reward labels within each seed pair (swap or not),
             rerun the whole leave-one-seed-out procedure, and compare. With S seed pairs there are 2^S
             labelings (S=5 -> 32, minimum p = 1/32 one-sided; also reported: per-held-out-seed accuracies).

Also reported per layer: cosine similarity of the runs' mean updates (same vs different reward).
Note: a per-state linear classifier can only use differences in the MEAN of D between labels, so it tests
the run-level offset plus any label-specific mean shift. Label-specific differences in the state-dependent
GEOMETRY are tested by analysis/update_subspace.py (subspace overlap, within vs between reward).
(An earlier "state_dependent" variant centered each run and was ~50% by construction; removed.)
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import time

import numpy as np


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Primal ridge regression to +-1 labels (features already standardized)."""
    d = X.shape[1]
    w = np.linalg.solve(X.T @ X + alpha * np.eye(d), X.T @ y)
    return w, float(y.mean() - X.mean(0) @ w)


def loso_accuracy(feats: dict, labels: dict, seeds: list, alpha: float) -> dict:
    """feats: run -> (N, d) array; labels: run -> +1/-1; seeds: run -> seed id. Leave-one-seed-out."""
    out = {}
    for held in sorted(set(seeds.values())):
        tr = [r for r in feats if seeds[r] != held]
        te = [r for r in feats if seeds[r] == held]
        Xtr = np.concatenate([feats[r] for r in tr])
        ytr = np.concatenate([np.full(len(feats[r]), labels[r], dtype=np.float64) for r in tr])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        w, b = ridge_fit((Xtr - mu) / sd, ytr, alpha)
        accs, run_correct = [], []
        for r in te:
            score = ((feats[r] - mu) / sd) @ w + b
            accs.append(float(np.mean(np.sign(score) == labels[r])))
            run_correct.append(bool(np.sign(score.mean()) == labels[r]))
        out[held] = {"state_acc": float(np.mean(accs)), "runs_correct": run_correct}
    return {"per_seed": out, "mean_state_acc": float(np.mean([v["state_acc"] for v in out.values()])),
            "runs_correct": int(sum(sum(v["runs_correct"]) for v in out.values())),
            "n_runs": int(sum(len(v["runs_correct"]) for v in out.values()))}


def pca_reduce(mats: dict, k: int) -> dict:
    """Project every run's features onto the top-k PCs of all runs pooled (keeps the ridge problem small)."""
    X = np.concatenate(list(mats.values()))
    mu = X.mean(0)
    _, _, vt = np.linalg.svd(X - mu, full_matrices=False)
    P = vt[:k].T
    return {r: (m - mu) @ P for r, m in mats.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tags", default="auto")
    p.add_argument("--root", default="results/probing", help="directory holding the probing dirs")
    p.add_argument("--rewards", default="distance,semantic",
                   help="label reward: exactly two (first = +1); label stage: any (one is allowed)")
    p.add_argument("--layers", default="13,19,24,28")
    p.add_argument("--pcs", type=int, default=256, help="PCA dims (pooled over runs) before the classifier")
    p.add_argument("--alpha", type=float, default=100.0)
    p.add_argument("--iteration", default="32", help="checkpoint compared for EVERY run (32 exists in all runs and is "
                                                     "past the plateau); 'max' = each probing dir's last iteration")
    p.add_argument("--early", type=int, default=4, help="label stage: the early checkpoint")
    p.add_argument("--label", default="reward", choices=["reward", "stage"],
                   help="reward: distance vs semantic (the question). stage: iteration 4 vs --iteration of the same runs "
                        "(positive control: a difference that SHOULD transfer across seeds)")
    p.add_argument("--out", default="results/probing/reward_signature")
    a = p.parse_args(argv)
    t0 = time.time()
    root = a.root
    rewards = a.rewards.split(",")
    if a.label == "reward" and len(rewards) != 2:
        raise SystemExit("--label reward needs exactly two --rewards")
    tags = (["initial"] + sorted(os.path.basename(d) for d in glob.glob(f"{root}/seed[0-9]*")) if a.tags == "auto"
            else a.tags.split(","))
    tags = [t for t in tags if os.path.exists(f"{root}/{t}/results.json")]
    base = np.load(f"{root}/{tags[0]}/hidden/base.npy", mmap_mode="r")
    runs, labels, seeds = {}, {}, {}
    for k, t in enumerate(tags):
        its = json.load(open(f"{root}/{t}/results.json"))["iterations"]
        it = max(its) if a.iteration == "max" else int(a.iteration)
        if it not in its:
            raise SystemExit(f"{t} has no iteration {it} (has {its})")
        if a.label == "reward":
            for reward, lab in ((rewards[0], 1), (rewards[1], -1)):
                name = f"{reward}_s{k}"
                runs[name] = np.load(f"{root}/{t}/hidden/{reward}_{it}.npy", mmap_mode="r")
                labels[name], seeds[name] = lab, k
        else:  # positive control: late vs early checkpoint of the same runs
            for reward in rewards:
                for stage_it, lab in ((it, 1), (a.early, -1)):
                    name = f"{reward}_s{k}_it{stage_it}"
                    runs[name] = np.load(f"{root}/{t}/hidden/{reward}_{stage_it}.npy", mmap_mode="r")
                    labels[name], seeds[name] = lab, k
    print(f"runs: {list(runs)} (seed pairs: {len(tags)})", flush=True)

    out = {"tags": tags, "runs": list(runs), "layers": {}}
    for layer in [int(x) for x in a.layers.split(",")]:
        hb = np.asarray(base[:, layer], dtype=np.float32)
        D = {r: np.asarray(m[:, layer], dtype=np.float32) - hb for r, m in runs.items()}
        variants = {"full_update": pca_reduce(D, a.pcs)}
        rec = {}
        for vname, feats in variants.items():
            real = loso_accuracy(feats, labels, seeds, a.alpha)
            # null: flip the labels of any subset of seed pairs (2^S labelings, incl. the real one)
            S = sorted(set(seeds.values()))
            null = []
            for flips in itertools.product([1, -1], repeat=len(S)):
                lab = {r: labels[r] * flips[S.index(seeds[r])] for r in labels}
                if all(f == 1 for f in flips) or all(f == -1 for f in flips):
                    continue  # the real labeling and its complete inversion
                null.append(loso_accuracy(feats, lab, seeds, a.alpha)["mean_state_acc"])
            real["null_mean"] = float(np.mean(null)) if null else None
            real["p_perm"] = float((1 + sum(n >= real["mean_state_acc"] for n in null)) / (1 + len(null))) if null else None
            real["n_null"] = len(null)
            rec[vname] = real
        # constant part: one vector per run; with few runs only a descriptive cosine
        means = {r: d.mean(0) for r, d in D.items()}
        cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))  # noqa: E731
        same = [cos(means[x], means[y]) for x, y in itertools.combinations(means, 2) if labels[x] == labels[y]]
        diff = [cos(means[x], means[y]) for x, y in itertools.combinations(means, 2) if labels[x] != labels[y]]
        rec["mean_shift_cosine"] = {"same_reward": float(np.mean(same)), "different_reward": float(np.mean(diff))}
        out["layers"][layer] = rec
        f = rec["full_update"]
        print(f"layer {layer:2d}: held-out-seed {a.label} accuracy {f['mean_state_acc']:.3f} "
              f"(runs right {f['runs_correct']}/{f['n_runs']}, null {f['null_mean']:.3f}, p {f['p_perm']:.3f})  per seed "
              f"{ {k: round(v['state_acc'], 3) for k, v in f['per_seed'].items()} }  "
              f"mean-shift cos same {rec['mean_shift_cosine']['same_reward']:.2f} vs diff "
              f"{rec['mean_shift_cosine']['different_reward']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print("wrote", os.path.join(a.out, "results.json"))


if __name__ == "__main__":
    main()
