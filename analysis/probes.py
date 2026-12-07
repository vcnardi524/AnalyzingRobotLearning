"""Linear probes and representation similarity, on GPU with torch (CPU works too).

Probes: ridge regression in kernel form, which is exact for n < d. Features are standardised with
the statistics of the non-test rows. Classification uses one-hot ridge targets, predicting the argmax.
The split is BY ENV SEED, so no room layout is in both train and test:
  test  = seeds with seed % 5 == 0          (20%)
  val   = seeds with seed % 5 == 1          (picks the ridge strength)
  train = the rest; the final probe is refit on train + val with the chosen strength
Metrics: R^2 for regression, accuracy for classification, each next to a trivial baseline
(R^2 = 0, i.e. predicting the mean; or the majority class of the training rows).

CKA: linear CKA (Kornblith et al. 2019) between two models' states on the SAME inputs, per layer.
1 = same representation up to rotation and scale; lower = more different.
"""

from __future__ import annotations

import numpy as np

ALPHAS = (1e0, 1e1, 1e2, 1e3, 1e4, 1e5)


def seed_split(seeds: np.ndarray):
    test = seeds % 5 == 0
    val = seeds % 5 == 1
    train = ~(test | val)
    return train, val, test


def _targets(y, kind, classes):
    import torch

    if kind == "regression":
        return torch.tensor(np.asarray(y, dtype=np.float32))[:, None]
    idx = torch.tensor([classes.index(v) for v in y])
    return torch.nn.functional.one_hot(idx, len(classes)).float()


def _score(pred, Y, kind):
    if kind == "regression":
        ss_res = ((pred - Y) ** 2).sum()
        ss_tot = ((Y - Y.mean()) ** 2).sum()
        return float(1 - ss_res / ss_tot)
    return float((pred.argmax(1) == Y.argmax(1)).float().mean())


def probe(X, y, kind, classes, train, val, test, device="cuda", return_rows=False, return_weights=False) -> dict:
    """X: (N, H) array. y: N labels. train/val/test: boolean masks over the N rows.

    return_rows: also return per-test-row results for paired bootstrap tests ("rows": correct 0/1 for
    classification, squared error for regression, plus "y_test" for regression).
    return_weights: also return the final probe in RAW feature space, "w" (H, K) and "b" (K,), so that
    score = X @ w + b (K = 1 for regression, one column per class otherwise; the standardisation is folded in)."""
    import torch

    X = torch.tensor(np.asarray(X, dtype=np.float32), device=device)
    Y = _targets(y, kind, classes).to(device)
    fit_rows = torch.tensor(train | val, device=device)
    mu, sd = X[fit_rows].mean(0), X[fit_rows].std(0).clamp(min=1e-6)
    X = (X - mu) / sd
    tr, va, te = (torch.tensor(m, device=device) for m in (train, val, test))

    def solve(rows, alphas):
        """Kernel ridge on `rows` for several strengths: returns predict(other_rows) per alpha."""
        Xr, Yr = X[rows], Y[rows]
        ym = Yr.mean(0)
        evals, evecs = torch.linalg.eigh(Xr @ Xr.T)
        UtY = evecs.T @ (Yr - ym)
        preds = {}
        for a in alphas:
            W = Xr.T @ (evecs @ (UtY / (evals.clamp(min=0) + a)[:, None]))  # primal weights, standardised space
            preds[a] = (lambda other, W=W: X[other] @ W + ym), W, ym
        return preds

    val_scores = {a: _score(f(va), Y[va], kind) for a, (f, _, _) in solve(tr, ALPHAS).items()}
    best = max(val_scores, key=val_scores.get)
    final, W, ym = solve(tr | va, (best,))[best]
    pred_te = final(te)
    test_score = _score(pred_te, Y[te], kind)
    if kind == "regression":
        baseline = 0.0
    else:
        counts = Y[tr | va].sum(0)
        baseline = float((Y[te].argmax(1) == counts.argmax()).float().mean())
    out = {"test": test_score, "baseline": baseline, "alpha": best, "val": val_scores[best], "n_test": int(te.sum())}
    if return_weights:
        w = W / sd[:, None]
        out["w"] = w.cpu().numpy()
        out["b"] = (ym - mu @ w).cpu().numpy()
    if return_rows:
        if kind == "regression":
            out["rows"] = ((pred_te - Y[te]) ** 2)[:, 0].cpu().numpy()
            out["y_test"] = Y[te][:, 0].cpu().numpy()
        else:
            out["rows"] = (pred_te.argmax(1) == Y[te].argmax(1)).float().cpu().numpy()
    return out


def paired_bootstrap(rows_a, rows_b, groups, kind, y=None, n_boot=2000, seed=0) -> dict:
    """Difference (a - b) of a band-averaged score, with a 95% CI from a CLUSTER bootstrap over env seeds
    (states from the same room are not independent).

    rows_a, rows_b: (n_layers, n_test) per-row results of two models on the SAME test rows.
    Score per layer: accuracy (mean of 0/1) or R^2 (1 - SSE/SST, needs y). Averaged over layers.
    """
    rng = np.random.default_rng(seed)
    rows_a, rows_b = np.asarray(rows_a, dtype=np.float64), np.asarray(rows_b, dtype=np.float64)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in uniq]

    def score(r, idx):
        if kind == "regression":
            yy = y[idx]
            sst = ((yy - yy.mean()) ** 2).sum()
            return float(np.mean(1 - r[:, idx].sum(1) / sst))
        return float(r[:, idx].mean())

    all_idx = np.arange(rows_a.shape[1])
    diff = score(rows_a, all_idx) - score(rows_b, all_idx)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([members[j] for j in rng.integers(0, len(uniq), len(uniq))])
        boots[i] = score(rows_a, idx) - score(rows_b, idx)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": diff, "ci95": [float(lo), float(hi)], "p_le_0": float((boots <= 0).mean()),
            "n_test": int(rows_a.shape[1]), "n_groups": int(len(uniq))}


def linear_cka(A, B, device="cuda") -> float:
    import torch

    A = torch.tensor(np.asarray(A, dtype=np.float32), device=device)
    B = torch.tensor(np.asarray(B, dtype=np.float32), device=device)
    A, B = A - A.mean(0), B - B.mean(0)
    K, L = A @ A.T, B @ B.T
    return float((K * L).sum() / torch.sqrt((K * K).sum() * (L * L).sum()))
