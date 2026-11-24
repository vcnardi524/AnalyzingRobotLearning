"""Assemble every available analysis result into results/report/REPORT.md (+ figures). CPU, seconds.

    python -m analysis.report

Reads (whatever exists): results/report/{noise,main,strong,branching}.json (analysis.compare),
results/probing/final_reward_sig_*/results.json + final_stage_ctrl_main (analysis.reward_signature),
results/probing/final_perturb_all and results/probing/overnight_perturb (analysis.perturb), and training
metrics in results/grpo/*/metrics.jsonl. Missing pieces are reported as missing, not silently dropped.
"""

from __future__ import annotations

import datetime
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = "results/report"
MET = ("cka", "rsa", "overlap")
MET_NAME = {"cka": "CKA", "rsa": "RSA (state-geometry)", "overlap": "update-subspace overlap"}
DESIGN_TITLE = {"noise": "Noise floor (identical configs rerun)", "main": "Main runs: 5 seeds per reward",
                "strong": "Strong contrast: 4x shaping, 3 seeds per reward",
                "branching": "Branching design: shared warm-up, then reward x sampling"}


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def fmt(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def verdict(rel, ctrl):
    if rel is None or rel.get("reliability") is None:
        return "not computed"
    sig = rel["p_perm"] <= 0.05
    ok_ctrl = ctrl is not None and ctrl.get("reliability") is not None and ctrl["p_perm"] <= 0.05
    if sig:
        return f"**consistent signature** (reliability {rel['reliability']:.2f}, p={rel['p_perm']:.3f})"
    tail = " — the stage control IS detected, so the test has power" if ok_ctrl else ""
    return f"no consistent signature (reliability {rel['reliability']:.2f}, p={rel['p_perm']:.2f}){tail}"


def category_figure(res, design, layer):
    rec = res["layers"][str(layer)]
    cats = sorted(rec["by_category"], key=lambda c: -rec["by_category"][c]["cka"]["mean"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for ax, m in zip(axes, MET):
        means = [rec["by_category"][c][m]["mean"] for c in cats]
        sds = [rec["by_category"][c][m]["sd"] for c in cats]
        ax.barh(range(len(cats)), means, xerr=sds, color="#2a78d6", alpha=0.85)
        ax.set_yticks(range(len(cats)), [f"differ: {c} (n={rec['by_category'][c][m]['n']})" for c in cats], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(MET_NAME[m], fontsize=10)
        ax.grid(alpha=0.3, axis="x")
    fig.suptitle(f"{DESIGN_TITLE[design]}: pair similarity by which factors differ (layer {layer})", fontsize=11)
    fig.tight_layout()
    path = os.path.join(OUT, f"fig_{design}_categories_L{layer}.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return os.path.basename(path)


def reliability_figure(res, design):
    layers = sorted(int(x) for x in res["layers"])
    keys = sorted({k for la in layers for k in res["layers"][str(la)]["reliability"]})
    fig, ax = plt.subplots(figsize=(7, 3.6))
    colors = {"reward": "#2a78d6", "density": "#eb6834", "stage_control": "#8c8b86"}
    for k in keys:
        vals = [res["layers"][str(la)]["reliability"][k].get("reliability") for la in layers]
        nulls = [res["layers"][str(la)]["reliability"][k].get("null_95") for la in layers]
        ax.plot(layers, vals, marker="o", lw=2, color=colors.get(k, "k"), label=k)
        ax.plot(layers, nulls, lw=1, ls=":", color=colors.get(k, "k"))
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("layer")
    ax.set_ylabel("split-half reliability of the signature")
    ax.set_title(f"{DESIGN_TITLE[design]}\n(dotted: 95th percentile of the null)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(OUT, f"fig_{design}_reliability.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return os.path.basename(path)


def evals(pattern):
    out = {}
    for d in sorted(glob.glob(f"results/grpo/{pattern}")):
        m = os.path.join(d, "metrics.jsonl")
        if os.path.exists(m):
            out[os.path.basename(d).replace("pickupdist_7b_", "")] = {
                json.loads(line)["iteration"]: json.loads(line)["eval"]["success_rate"]
                for line in open(m) if line.strip() and "eval" in json.loads(line)}
    return out


def design_section(design, res, L):
    lines = [f"## {DESIGN_TITLE[design]}", ""]
    if res is None:
        return lines + ["*Not available yet (results/report/%s.json missing).*" % design, ""]
    lines.append(f"Runs ({len(res['runs'])}, iteration {res['iteration']}): " +
                 ", ".join(f"`{r['name']}`" for r in res["runs"]) +
                 (f". **Missing:** {', '.join(res['missing'])}" if res.get("missing") else "") + "\n")
    rec = res["layers"].get(str(L)) or res["layers"][max(res["layers"], key=int)]
    ctrl = rec["reliability"].get("stage_control")
    for f, rel in rec["reliability"].items():
        if f != "stage_control":
            lines.append(f"- **{f}** (layer {L}): {verdict(rel, ctrl)}")
    if ctrl:
        lines.append(f"- **positive control: training stage** (layer {L}): reliability {fmt(ctrl.get('reliability'), 2)}, "
                     f"p={fmt(ctrl.get('p_perm'))}")
    lines += ["", f"Pair similarity by which factors differ (layer {L}; mean ± sd):", "",
              "| pairs differing in | n | CKA | RSA | update overlap |", "|---|---|---|---|---|"]
    for c, v in sorted(rec["by_category"].items(), key=lambda kv: -kv[1]["cka"]["mean"]):
        lines.append(f"| {c} | {v['cka']['n']} | " + " | ".join(f"{v[m]['mean']:.3f} ± {v[m]['sd']:.3f}" for m in MET) + " |")
    if rec["tests"]:
        lines += ["", "Same-level vs different-level similarity (permutation within families):", "",
                  "| factor | measure | same level | different level | p |", "|---|---|---|---|---|"]
        for f, tt in rec["tests"].items():
            for m, t in tt.items():
                lines.append(f"| {f} | {MET_NAME[m]} | {fmt(t['same_level'])} | {fmt(t['different_level'])} | {fmt(t['p_perm'], 2)} |")
    if res.get("probe_tests"):
        sig = {k: v for k, v in res["probe_tests"].items() if v["p_perm"] <= 0.05}
        lines += ["", f"Probe-score differences (layers 20/24/28; {len(res['probe_tests'])} tests): " +
                  (", ".join(f"{k} {v['diff'] * 100:+.1f} pts (p={v['p_perm']:.3f})" for k, v in sig.items())
                   if sig else "none significant at p≤0.05.")]
    lines += ["", f"![]({category_figure(res, design, int(L) if str(L) in res['layers'] else max(map(int, res['layers'])))})",
              f"![]({reliability_figure(res, design)})", ""]
    return lines


def main(argv=None):
    import argparse

    global OUT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=OUT, help="where REPORT.md and its figures go")
    p.add_argument("--inputs", default=None, help="comma-separated directories searched for the compare outputs "
                                                   "(<design>.json); default --out")
    a = p.parse_args(argv)
    OUT = a.out
    inputs = (a.inputs or a.out).split(",")
    os.makedirs(OUT, exist_ok=True)
    L = 24
    R = {d: next((r for r in (load(f"{i}/{d}.json") for i in inputs) if r is not None), None)
         for d in ("noise", "main", "strong", "branching")}
    lines = [f"# Representation analysis report", "",
             f"*Auto-generated {datetime.datetime.now():%Y-%m-%d %H:%M} by `python -m analysis.report`. "
             "Question: do the two dense rewards (distance vs semantic), or dense vs sparse reward, leave a consistent "
             "mark on the model's latent representation, beyond run-to-run (seed / sampling) variation?*", "",
             "## Summary", ""]
    for d, res in R.items():
        if res is None:
            lines.append(f"- {DESIGN_TITLE[d]}: *pending*")
            continue
        rec = res["layers"].get(str(L)) or next(iter(res["layers"].values()))
        ctrl = rec["reliability"].get("stage_control")
        parts = [f"{f}: {verdict(rel, ctrl)}" for f, rel in rec["reliability"].items() if f != "stage_control"]
        if d == "noise":
            cats = rec["by_category"]
            rep = cats.get("replicate", {}).get("cka", {}).get("mean")
            seed = cats.get("family", {}).get("cka", {}).get("mean")
            parts = [f"identical-config reruns CKA {fmt(rep)} vs different seeds {fmt(seed)}"]
        lines.append(f"- **{DESIGN_TITLE[d]}** — " + "; ".join(parts))
    rs = load("results/probing/final_reward_sig_main/results.json")
    sc = load("results/probing/final_stage_ctrl_main/results.json")
    if rs and sc:
        lines.append(f"- **Held-out-seed reward classifier (main, layer 24)**: reward accuracy "
                     f"{rs['layers']['24']['full_update']['mean_state_acc']:.2f} (chance 0.5, p={rs['layers']['24']['full_update']['p_perm']:.2f}) "
                     f"vs training-stage control {sc['layers']['24']['full_update']['mean_state_acc']:.2f} "
                     f"(p={sc['layers']['24']['full_update']['p_perm']:.3f})")
    lines.append("")
    for d in ("noise", "main", "strong", "branching"):
        lines += design_section(d, R[d], L)

    lines += ["## Behaviour", "", "Greedy eval success on 50 held-out rooms at selected iterations:", "",
              "| run | it 8 | it 24 | it 32 | it 40 | last |", "|---|---|---|---|---|---|"]
    for name, ev in {**evals("pickupdist_7b_*_seed2_rep"), **evals("pickupdist_7b_warm_*"), **evals("pickupdist_7b_branch_*")}.items():
        last = ev[max(ev)] if ev else None
        lines.append(f"| {name} | " + " | ".join(fmt(ev.get(i), 2) for i in (8, 24, 32, 40)) + f" | {fmt(last, 2)} |")
    for tag in ("final_perturb_all", "overnight_perturb"):
        pr = load(f"results/probing/{tag}/results.json")
        if pr:
            lines += ["", f"Perturbation sensitivity (`{tag}`; representation sensitivity layers 19–28 / action change):", "",
                      "| model | move target | move distractor | recolor distractor | swap mission | optimal-action acc |",
                      "|---|---|---|---|---|---|"]
            for n, m in pr["models"].items():
                cells = [f"{np.mean(m['kinds'][k]['sensitivity'][19:29]):.2f} / {m['kinds'][k]['action_change']:.2f}"
                         for k in ("move_target", "move_distractor", "recolor_distractor", "swap_mission")]
                lines.append(f"| {n} | " + " | ".join(cells) + f" | {m['optimal_accuracy']:.2f} |")
    lines += ["", "## How to read this", "",
              "- **Signature reliability** is the most direct test: for a factor with a consistent effect, the run-averaged "
              "difference field (level A − level B, per state, 3584-d) estimated from disjoint units agrees. "
              "Reliability ~0 = the factor's effect is idiosyncratic to each unit (seed/sampling).",
              "- The **training-stage control** (late − early checkpoint) is a signature we know is consistent: if it is "
              "detected and the reward is not, the test had the power and the reward has no consistent effect.",
              "- **CKA / RSA / overlap** are rotation-invariant similarities between two runs; compare categories: if "
              "'differ: reward' pairs are as similar as 'differ: sampling' or 'replicate' pairs, the reward adds nothing beyond noise.",
              "- p-values are exact or Monte-Carlo permutation tests within families/units; the minimum attainable p depends "
              "on the number of units (e.g. 5 units → 1/31)."]
    path = os.path.join(OUT, "REPORT.md")
    open(path, "w").write("\n".join(lines) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
