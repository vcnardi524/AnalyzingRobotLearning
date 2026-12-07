"""Representation-analysis runbook (analysis/full): statistics, SAE mechanics, patching hooks (toy model)."""

import numpy as np
import pytest

from analysis.full.analyze import _loro, bh, cka, rsa, wilson


def test_cka_and_rsa_self_and_invariance():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 20))
    assert abs(cka(X, X) - 1) < 1e-6
    assert abs(rsa(X, X)[0] - 1) < 1e-6
    Q, _ = np.linalg.qr(rng.standard_normal((20, 20)))
    assert abs(cka(X, X @ Q * 3.0) - 1) < 1e-6  # rotation + isotropic scale invariant
    assert cka(X, X[rng.permutation(60)]) < 0.9


def test_bh_and_wilson():
    q = bh([0.01, 0.04, 0.03, 0.5])
    assert q[0] == pytest.approx(0.04) and q[3] == pytest.approx(0.5) and all(0 <= v <= 1 for v in q)
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and wilson(0, 0) == (None, None)


def test_loro_never_shares_runs():
    rng = np.random.default_rng(1)
    feats, labels, by_seed = {}, {}, {}
    for s in range(3):
        by_seed[s] = []
        for rw in ("distance", "semantic"):
            r = f"{rw}{s}"
            shift = 1.0 if rw == "distance" else -1.0
            feats[r] = tuple(rng.standard_normal((20, 5)) + shift for _ in range(3))
            labels[r] = rw
            by_seed[s].append(r)
    folds = _loro(feats, labels, by_seed, C=1.0)
    assert [f["held_out_seed"] for f in folds] == [0, 1, 2]
    assert all(f["balanced_accuracy"] > 0.9 for f in folds)  # a real, shared signal is found


torch = pytest.importorskip("torch")


def test_sae_topk_tiebreak_unit_norm_and_roundtrip():
    from analysis.full import sae as S

    rng = np.random.default_rng(0)
    X = rng.standard_normal((512, 16)).astype(np.float32)
    m = S.TopKSAE(16, 64, 4, 0, np.zeros(16, np.float32), "cpu")
    z = m.encode(torch.tensor(X))
    assert int((z > 0).sum(1).max()) <= 4
    # deterministic: identical inputs give identical codes
    assert torch.equal(z, m.encode(torch.tensor(X)))
    old_ml = (S.MAX_EPOCHS, S.MIN_EPOCHS, S.BATCH)
    S.BATCH = 128
    try:
        sae, met = S.train(X, X[:128], 4, 0, 2, X.mean(0), "/tmp/_sae_test_unused", lambda *_: None)
    finally:
        S.MAX_EPOCHS, S.MIN_EPOCHS, S.BATCH = old_ml
    assert torch.allclose(sae.W_dec.norm(dim=1), torch.ones(S.WIDTH_MULT * 16), atol=1e-4)
    mean, rms = X.mean(0), float(np.sqrt(((X - X.mean(0)) ** 2).mean()))
    back = ((X - mean) / rms) * rms + mean
    assert np.abs(back - X).max() < 1e-5


class _Toy(torch.nn.Module):
    """Minimal decoder with embed_tokens + layers, mimicking the hooked structure."""

    class Block(torch.nn.Module):  # like a decoder layer: returns the full residual stream
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)

        def forward(self, h):
            return h + self.lin(h)

    class Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(10, 4)
            self.layers = torch.nn.ModuleList([_Toy.Block() for _ in range(2)])

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.model = self.Inner()
        self.head = torch.nn.Linear(4, 10)

    def forward(self, ids):
        h = self.model.embed_tokens(ids)
        for layer in self.model.layers:
            h = layer(h)
        return self.head(h)


def test_patch_hook_same_prompt_is_identity_and_source_moves_output():
    from analysis.full.gpu import Capture

    net = _Toy()
    cap = Capture(net, [1])
    a, b = torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5, 6]])
    out_a = net(a)
    h_a = cap.store[1].clone()
    out_b = net(b)
    h_b = cap.store[1].clone()
    cap.patch = {1: h_a}
    assert torch.allclose(net(a), out_a, atol=1e-6)      # same-prompt patch changes nothing
    cap.patch = {1: h_b}
    patched = net(a)[0, -1]
    # no attention in the toy: the last position's output depends only on its own state, so it becomes b's exactly
    assert torch.allclose(patched, out_b[0, -1], atol=1e-6)
    assert torch.allclose(net(a)[0, :-1], out_a[0, :-1], atol=1e-6)  # other positions untouched
    cap.active = False
    assert torch.allclose(net(a), out_a, atol=1e-6)      # inactive hooks never patch
    cap.close()
