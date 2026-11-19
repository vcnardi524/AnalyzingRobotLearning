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


def probe(X, y, kind, classes, train, val, test, device="cuda") -> dict:
    """X: (N, H) array. y: N labels. train/val/test: boolean masks over the N rows."""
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
            dual = evecs @ (UtY / (evals.clamp(min=0) + a)[:, None])
            preds[a] = lambda other, dual=dual: X[other] @ (Xr.T @ dual) + ym
        return preds

    val_scores = {a: _score(f(va), Y[va], kind) for a, f in solve(tr, ALPHAS).items()}
    best = max(val_scores, key=val_scores.get)
    final = solve(tr | va, (best,))[best]
    test_score = _score(final(te), Y[te], kind)
    if kind == "regression":
        baseline = 0.0
    else:
        counts = Y[tr | va].sum(0)
        baseline = float((Y[te].argmax(1) == counts.argmax()).float().mean())
    return {"test": test_score, "baseline": baseline, "alpha": best, "val": val_scores[best],
            "n_test": int(te.sum())}


def linear_cka(A, B, device="cuda") -> float:
    import torch

    A = torch.tensor(np.asarray(A, dtype=np.float32), device=device)
    B = torch.tensor(np.asarray(B, dtype=np.float32), device=device)
    A, B = A - A.mean(0), B - B.mean(0)
    K, L = A @ A.T, B @ B.T
    return float((K * L).sum() / torch.sqrt((K * K).sum() * (L * L).sum()))
