"""CPU tests for the representation-analysis code (analysis/)."""

import collections

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from analysis import probe_data  # noqa: E402
from analysis.probes import linear_cka, probe, seed_split  # noqa: E402


@pytest.fixture(scope="module")
def states():
    return probe_data.build(range(0, 25))


def test_probe_states_are_consistent(states):
    from training.rewards import ShapedEnv

    assert len(states) > 150
    for s in states[:60]:
        env = ShapedEnv(probe_data.ENV_ID, "none", full_obs=True)
        env.reset(s["seed"])
        x, y, d = s["agent"]
        probe_data._place(env, x, y, d)
        assert env.ready_distance() == s["dist"]
        assert (s["front_match"] == "target") == (s["dist"] == 0)
        if s["front_match"] == "target":
            assert s["opt_action"] == "PICKUP"
        user = s["messages"][1]["content"]
        assert f"You are at column {x}, row {y}, facing {s['facing']}." in user
        assert user.startswith(f"Mission: {s['mission']}\n\nCurrent state (north is up):\n")


def test_probe_states_balanced_front_match(states):
    c = collections.Counter(s["front_match"] for s in states)
    assert c["target"] >= 0.1 * len(states) and c["wrong_object"] >= 0.1 * len(states)


def test_seed_split_disjoint():
    seeds = np.arange(100).repeat(3)
    tr, va, te = seed_split(seeds)
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any() and (tr | va | te).all()
    assert set(seeds[te]).isdisjoint(set(seeds[tr]))


def test_probe_recovers_planted_signal_and_ignores_noise():
    rng = np.random.default_rng(0)
    n, d = 600, 300
    seeds = np.arange(n) // 3
    X = rng.normal(size=(n, d))
    y_reg = X[:, 0] * 2 + X[:, 1] + 0.1 * rng.normal(size=n)
    classes = ["a", "b", "c"]
    y_cls = [classes[int(np.argmax(X[i, :3]))] for i in range(n)]
    tr, va, te = seed_split(seeds)
    r = probe(X, y_reg, "regression", None, tr, va, te, device="cpu")
    assert r["test"] > 0.9
    c = probe(X[:, :40], y_cls, "classification", classes, tr, va, te, device="cpu")  # argmax of 3 features
    assert c["test"] > 0.75 and c["baseline"] < 0.5
    noise = probe(rng.normal(size=(n, d)), y_reg, "regression", None, tr, va, te, device="cpu")
    assert noise["test"] < 0.1


def test_linear_cka():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(200, 50))
    Q, _ = np.linalg.qr(rng.normal(size=(50, 50)))
    assert linear_cka(A, A, "cpu") == pytest.approx(1.0, abs=1e-5)
    assert linear_cka(A, 3 * A @ Q + 1, "cpu") == pytest.approx(1.0, abs=1e-4)  # invariant to rotation/scale/shift
    assert linear_cka(A, rng.normal(size=(200, 50)), "cpu") < 0.4


def test_extraction_with_adapters_matches_manual_forward(states, tmp_path):
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    from analysis.extract import last_token_states, render, with_adapters

    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("Qwen tokenizer not cached")
    cfg = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
    torch.manual_seed(0)
    base = transformers.Qwen2ForCausalLM(cfg).eval()
    # two adapters with non-zero B so they change the states
    paths = {}
    for name, seed in (("a", 1), ("b", 2)):
        torch.manual_seed(seed)
        m = peft.get_peft_model(transformers.Qwen2ForCausalLM(cfg),
                                peft.LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False))
        m.save_pretrained(tmp_path / name)
        paths[name] = str(tmp_path / name)
    sub = states[:5]
    pm = with_adapters(base, paths)
    with pm.disable_adapter():
        h_base = last_token_states(pm, tok, sub, batch_size=3, device="cpu")
    pm.set_adapter("a")
    h_a = last_token_states(pm, tok, sub, batch_size=3, device="cpu")
    assert h_base.shape == (5, 3, 32)
    # manual, unpadded forward of one state through the base model
    ids = torch.tensor([render(tok, sub[4]["messages"])])
    with torch.no_grad(), pm.disable_adapter():
        ref = pm(input_ids=ids, output_hidden_states=True).hidden_states
    for layer in range(3):
        assert np.allclose(h_base[4, layer], ref[layer][0, -1].numpy(), atol=1e-2)
    assert not np.allclose(h_base[:, 2], h_a[:, 2], atol=1e-3)  # adapter changes the last layer


def test_extra_labels_consistent(states):
    for s in states[:80]:
        e = probe_data.extra_labels(s)
        mission = s["mission"]
        if e["target_type"] is not None:
            assert e["target_color"] is None and e["target_type"] not in mission
        if e["target_color"] is not None:
            assert e["target_color"] not in mission
        if s["front_match"] == "target":
            assert e["target_closer"] == "target"  # facing a target: distance 0 beats any wrong object
        if s["front_match"] == "wrong_object":
            assert e["target_closer"] in ("wrong_object", None)


def test_paired_bootstrap():
    from analysis.probes import paired_bootstrap

    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(60), 5)
    a = (rng.random((10, 300)) < 0.9).astype(float)
    b = (rng.random((10, 300)) < 0.7).astype(float)
    t = paired_bootstrap(a, b, groups, "classification")
    assert 0.15 < t["diff"] < 0.25 and t["ci95"][0] > 0 and t["p_le_0"] == 0
    same = paired_bootstrap(a, a, groups, "classification")
    assert same["diff"] == 0 and same["ci95"] == [0.0, 0.0]
