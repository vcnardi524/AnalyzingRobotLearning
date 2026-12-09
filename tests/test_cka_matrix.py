"""analysis/cka_matrix.py on fake probe runs (synthetic hidden states and training logs)."""

import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from analysis import cka_matrix  # noqa: E402
from analysis.probes import linear_cka  # noqa: E402

N, LAYERS, H = 40, 3, 16
ITS = [4, 80]
SUCCESS = {"distance": {0: 0.1, 4: 0.2, 80: 0.86}, "semantic": {0: 0.1, 4: 0.1, 80: 0.78}}


@pytest.fixture(scope="module")
def fake_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("cka")
    rng = np.random.default_rng(0)
    base = rng.normal(size=(N, LAYERS, H))
    states = "".join(json.dumps({"seed": i}) + "\n" for i in range(N))
    for k, tag in enumerate(("s0", "s1")):
        d = root / tag
        (d / "hidden").mkdir(parents=True)
        (d / "states.jsonl").write_text(states)
        runs = {}
        for reward in SUCCESS:
            train = root / f"train_{reward}_{tag}"
            train.mkdir()
            with open(train / "metrics.jsonl", "w") as f:
                for it, s in SUCCESS[reward].items():
                    f.write(json.dumps({"iteration": it, "eval": {"success_rate": s + 0.02 * k}}) + "\n")
            runs[reward] = str(train)
            for it in ITS:
                h = base + (0.2 + it / 40) * rng.normal(size=base.shape)
                np.save(d / "hidden" / f"{reward}_{it}.npy", h.astype(np.float16))
        np.save(d / "hidden" / "base.npy", base.astype(np.float16))
        (d / "results.json").write_text(json.dumps({"runs": runs, "view": "full"}))
    return str(root)


def test_matrix_values_order_and_groups(fake_root, tmp_path):
    out = str(tmp_path / "out")
    cka_matrix.main(["--root", fake_root, "--tags", "s0,s1", "--out", out, "--png-layers", "2"])
    res = json.load(open(os.path.join(out, "cka_matrix.json")))
    models = res["models"]
    assert len(models) == 1 + 2 * 2 * len(ITS) and models[0]["model"] == "base"
    assert abs(models[0]["success"] - 0.11) < 1e-9          # mean of the four runs' iteration-0 evals
    C = np.array(res["cka"])
    assert C.shape == (LAYERS, len(models), len(models))
    assert np.allclose(C, C.transpose(0, 2, 1), atol=1e-4) and np.allclose(np.diagonal(C, axis1=1, axis2=2), 1, atol=1e-4)
    # matches the pairwise implementation used everywhere else
    i = next(k for k, m in enumerate(models) if m["model"] == "semantic_80" and m["tag"] == "s1")
    a = np.load(os.path.join(fake_root, "s0", "hidden", "base.npy"))[:, 1]
    b = np.load(os.path.join(fake_root, "s1", "hidden", "semantic_80.npy"))[:, 1]
    assert abs(C[1, 0, i] - linear_cka(a, b, device="cpu")) < 1e-3
    succ = [m["success"] for m in models]
    order = cka_matrix.order_by_success(models)
    assert [succ[k] for k in order] == sorted(succ)
    # group means: pairs of different models only
    g = json.load(open(os.path.join(out, "groups_thr80.json")))
    hi = [k for k, s in enumerate(succ) if s >= 0.8]
    assert g["n_hi"] == len(hi) == 3                        # distance_80 s0/s1 (0.86, 0.88) + semantic_80 s1 (0.80)
    manual = np.mean([C[2, x, y] for x in hi for y in hi if x < y])
    assert abs(g["hh"]["mean"][2] - manual) < 1e-3
    assert g["hl"]["n_pairs"] == 3 * (len(models) - 3)
    for f in ("cka_matrix.html", "cka_matrix_L02.png", "groups_thr80.png"):
        assert os.path.exists(os.path.join(out, f)), f


def test_html_is_self_contained_and_parses(fake_root, tmp_path):
    out = str(tmp_path / "out")
    cka_matrix.main(["--root", fake_root, "--tags", "s0,s1", "--out", out, "--png-layers", "0"])
    html = open(os.path.join(out, "cka_matrix.html")).read()
    assert "/*__DATA__*/null" not in html and "src=" not in html
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    script = re.search(r"<script>(.*)</script>", html, re.S).group(1)
    js = tmp_path / "page.js"
    js.write_text(script)
    subprocess.run([node, "--check", str(js)], check=True)
    # run the group-mean logic of the page and compare with the Python numbers
    body = script.split("// ---------------------------------------------------------------- matrix")[0]
    body = body.replace("const css =", "const _css =")
    js.write_text("const document={}, getComputedStyle=null;\n" + body +
                  "\nconst g = groupMeans(0.8); console.log(JSON.stringify([g.hh[2], g.ll[2], g.hl[2], g.nhi]));")
    js_out = json.loads(subprocess.run([node, str(js)], check=True, capture_output=True, text=True).stdout)
    g = json.load(open(os.path.join(out, "groups_thr80.json")))
    assert abs(js_out[0] - g["hh"]["mean"][2]) < 1e-3 and abs(js_out[2] - g["hl"]["mean"][2]) < 1e-3
    assert js_out[3] == g["n_hi"]


def test_redraw_from_saved(fake_root, tmp_path):
    out = str(tmp_path / "out")
    cka_matrix.main(["--root", fake_root, "--tags", "s0,s1", "--out", out, "--png-layers", "0"])
    with pytest.raises(SystemExit):
        cka_matrix.main(["--root", fake_root, "--tags", "s0,s1", "--out", out])
    out2 = str(tmp_path / "redraw")
    cka_matrix.main(["--from", out, "--out", out2, "--threshold", "50", "--png-layers", "1"])
    assert os.path.exists(os.path.join(out2, "groups_thr50.json"))


def test_layer_without_variation(fake_root, tmp_path):
    """Layer 0 is constant when every prompt ends in the same token: CKA is undefined there and must not spoil the rest."""
    root = tmp_path / "root"
    shutil.copytree(fake_root, root)
    for tag in ("s0", "s1"):
        for f in (root / tag / "hidden").iterdir():
            h = np.load(f)
            h[:, 0] = 1
            np.save(f, h)
    out = str(tmp_path / "out")
    cka_matrix.main(["--root", str(root), "--tags", "s0,s1", "--out", out, "--png-layers", "2"])
    C = np.array(json.load(open(os.path.join(out, "cka_matrix.json")))["cka"])
    assert np.isnan(C[0]).all() and np.isfinite(C[1:]).all()
    g = json.load(open(os.path.join(out, "groups_thr80.json")))
    assert g["hh"]["mean"][0] is None and g["hh"]["mean"][2] is not None


def test_reward_gap(fake_root, tmp_path):
    from analysis import cka_reward_gap

    out = str(tmp_path / "out")
    cka_matrix.main(["--root", fake_root, "--tags", "s0,s1", "--out", out, "--png-layers", "0"])
    gap_dir = str(tmp_path / "gap")
    cka_reward_gap.main(["--from", out, "--out", gap_dir, "--layers", "1,2"])
    g = json.load(open(os.path.join(gap_dir, "reward_gap.json")))
    assert g["iterations"] == ITS and g["n_splits"] == 3      # 2 vs 2 runs: 3 distinct partitions
    res = json.load(open(os.path.join(out, "cka_matrix.json")))
    C, M = np.array(res["cka"]), res["models"]
    k = {(m["reward"], m["seed"]): i for i, m in enumerate(M) if m["iteration"] == 80}
    same = np.mean([C[2, k[("distance", "s0")], k[("distance", "s1")]], C[2, k[("semantic", "s0")], k[("semantic", "s1")]]])
    cross = np.mean([C[2, k[(a, "s0")], k[(b, "s1")]] for a, b in (("distance", "semantic"), ("semantic", "distance"))] +
                    [C[2, k[("distance", s)], k[("semantic", s)]] for s in ("s0", "s1")])
    assert abs(g["gap"][2][-1] - (same - cross)) < 1e-4
    assert 1 / 3 - 1e-3 <= g["p"][2][-1] <= 1
    assert os.path.exists(os.path.join(gap_dir, "reward_gap.png"))
