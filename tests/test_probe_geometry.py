"""analysis/probe_geometry.py on fake probe runs (real probe states, synthetic hidden states)."""

import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from analysis import probe_data, probe_geometry  # noqa: E402
from analysis.probes import probe, seed_split  # noqa: E402

H, LAYERS = 24, 3
MODELS = ["base", "distance_1", "distance_4", "semantic_1", "semantic_4"]


def _fake_run(root, tag, states, concepts, rng):
    """Hidden states with a planted direction per class of target_dir / front_match, growing with the iteration."""
    d = os.path.join(root, tag)
    os.makedirs(os.path.join(d, "hidden"))
    probe_data.save(states, os.path.join(d, "states.jsonl"))
    dirs = {c: rng.normal(size=(len(concepts[c]["classes"]), H)) for c in ("target_dir", "front_match")}
    for m in MODELS:
        it = probe_geometry.iteration_of(m)
        h = rng.normal(size=(len(states), LAYERS, H))
        for c, D in dirs.items():
            idx = np.array([concepts[c]["classes"].index(s[c]) for s in states])
            h += (1 + 0.3 * it) * D[idx][:, None, :]
        h[:, :, 0] += np.array([s["dist"] for s in states])[:, None] * 0.5
        np.save(os.path.join(d, "hidden", f"{m}.npy"), h.astype(np.float16))


@pytest.fixture(scope="module")
def fake_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("probing")
    states = probe_data.build(range(0, 60), rng_seed=0, answer_example="neutral")
    _, concepts = probe_data.with_all_labels([dict(s) for s in states])
    for k, tag in enumerate(("s0", "s1")):
        _fake_run(str(root), tag, states, concepts, np.random.default_rng(k))
    return str(root)


def test_class_probes_sum_to_zero_and_pairwise_do_not():
    rng = np.random.default_rng(0)
    n = 500
    lab = rng.integers(0, 4, n)
    X = rng.normal(size=(n, 30)) + rng.normal(size=(4, 30))[lab] * 0.3
    y = [str(v) for v in lab]
    train, val, test = seed_split(np.arange(n))
    r = probe(X, y, "classification", ["0", "1", "2", "3"], train, val, test, device="cpu", return_weights=True)
    assert np.linalg.norm(r["w"].sum(1)) < 1e-4 * np.linalg.norm(r["w"])
    out = X @ r["w"] + r["b"]  # outputs are decimals, but add to 1 on every state
    assert np.allclose(out.sum(1), 1, atol=1e-4)
    # raw-space weights reproduce the probe's own predictions
    keep = np.isin(lab, [0, 1])
    p = probe(X[keep], [y[i] for i in np.flatnonzero(keep)], "classification", ["0", "1"], train[keep], val[keep],
              test[keep], device="cpu", return_weights=True)
    p2 = probe(X[np.isin(lab, [2, 3])], [y[i] for i in np.flatnonzero(np.isin(lab, [2, 3]))], "classification",
               ["2", "3"], train[np.isin(lab, [2, 3])], val[np.isin(lab, [2, 3])], test[np.isin(lab, [2, 3])],
               device="cpu", return_weights=True)
    cos = p["w"][:, 0] @ p2["w"][:, 0] / np.linalg.norm(p["w"][:, 0]) / np.linalg.norm(p2["w"][:, 0])
    assert abs(cos) < 0.9


def test_procrustes_undoes_rotation_and_reflection():
    rng = np.random.default_rng(1)
    Y = rng.normal(size=(200, 3))
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    Q[:, 0] *= -1
    R = probe_geometry.procrustes(Y @ Q, Y)
    assert np.allclose(Y @ Q @ R, Y, atol=1e-8)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-8)


def test_axes_of():
    assert probe_geometry.axes_of("dist", {"kind": "regression"}) == ["dist"]
    assert probe_geometry.axes_of("x", {"kind": "classification", "classes": ["a", "b"]}) == ["a|b"]
    assert len(probe_geometry.axes_of("x", {"kind": "classification", "classes": list("abcd")})) == 6
    assert probe_geometry.drawn_axes("target_dir", probe_geometry.axes_of(
        "target_dir", probe_data.CONCEPTS["target_dir"])) == ["ahead|behind", "left|right"]


def test_end_to_end(fake_root, tmp_path):
    out = str(tmp_path / "geo")
    probe_geometry.main(["--root", fake_root, "--tags", "s0,s1", "--out", out,
                         "--concepts", "dist,target_dir,front_match,target_closer", "--points", "100"])
    res = json.load(open(os.path.join(out, "geometry.json")))
    assert res["models"]["s0"] == MODELS
    assert res["auto_layers"][-1] == LAYERS - 1
    base = res["data"]["s0"]["base"]["concepts"]["target_dir"]
    assert np.allclose(base["drift"], 1, atol=1e-4)
    cos = np.array(base["axis_cos"])
    assert cos.shape == (LAYERS, 6, 6) and np.allclose(cos, cos.transpose(0, 2, 1), atol=1e-4)
    assert np.allclose(np.diagonal(cos, axis1=1, axis2=2), 1, atol=1e-4)
    ov = res["data"]["s0"]["distance_4"]["overlap"]["dist~target_dir"]
    assert all(0 <= v <= 1 + 1e-6 for v in ov)
    a = np.load(os.path.join(out, "geometry", "s0", "distance_4.npz"))
    pcs = a["pcs"][1]
    assert np.allclose(pcs @ pcs.T, np.eye(pcs.shape[0]), atol=1e-4)
    assert np.isfinite(a["ax0_target_dir"]).all()
    figs = os.path.join(out, "figures")
    for f in ("axis_angles_target_dir_L02.png", "drift_L02.png", "overlap_L02.png", "overlap_matrix_L02.png",
              "change_target_dir.png", "probe_in_pcs_L02.png"):
        assert os.path.exists(os.path.join(figs, f)), f
    assert os.path.exists(os.path.join(figs, "pca3d", "s1", "semantic", "L02", "target_dir.png"))
    assert os.path.exists(os.path.join(figs, "pca2d", "s0", "distance", "L02", "dist.png"))
    with pytest.raises(SystemExit):  # results are never overwritten
        probe_geometry.main(["--root", fake_root, "--tags", "s0,s1", "--out", out, "--concepts", "dist"])
    out2 = str(tmp_path / "redraw")  # redraw from saved numbers
    probe_geometry.main(["--from", out, "--out", out2, "--layers", "1", "--concepts", "target_dir",
                         "--points", "50"])
    assert os.path.exists(os.path.join(out2, "figures", "pca3d", "s0", "distance", "L01", "target_dir.png"))
