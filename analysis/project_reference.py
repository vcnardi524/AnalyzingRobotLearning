"""Builds docs/PROJECT_REFERENCE_DATA.md: every result table of the project, read from the saved result files.

    python -m analysis.project_reference            # needs results/ (styx) and the branch origin/sandra

Nothing here computes a new result. It tabulates saved numbers, pastes the summaries each analysis wrote, and
recomputes the logged success rates from the saved games as a check. The explanation of every table is in
docs/PROJECT_REFERENCE.md.
"""

from __future__ import annotations

import csv
import glob
import io
import json
import math
import os
import re
import subprocess

OUT = "docs/PROJECT_REFERENCE_DATA.md"
TAG = "20261127T185025Z_9736269"
FULL = f"results/representation_analysis_shriaan_{TAG}"
PART3 = "results/representation_analysis_partial_20261201T185738Z_c630cca"
PART5 = "results/representation_analysis_partial5_20261202T163716Z_c630cca"
L: list[str] = []
TOC: list[tuple[str, str]] = []


def load(p):
    with open(p) as f:
        return json.load(f)


def sec(key, title):
    L.append(f'\n<a id="{key.lower()}"></a>\n\n## {key}. {title}\n')
    TOC.append((key, title))


def sub(t):
    L.append(f"\n### {t}\n")


def p(t):
    L.append(t + "\n")


def src(*paths):
    L.append("*Source: " + ", ".join(f"`{x}`" for x in paths) + "*\n")


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def table(head, rows, d=3):
    L.append("| " + " | ".join(head) + " |")
    L.append("|" + "---|" * len(head))
    for r in rows:
        L.append("| " + " | ".join(fmt(x, d).replace("|", "\\|") for x in r) + " |")
    L.append("")


def paste(path, note=None):
    """Paste a summary written by an analysis, with its headings pushed below ours and images dropped."""
    src(path)
    if note:
        p(f"> **Read this first:** {note}")
    for line in open(path).read().splitlines():
        if line.startswith("!["):
            continue
        L.append(re.sub(r"^(#+) ", lambda m: "#" * min(6, len(m.group(1)) + 3) + " ", line))
    L.append("")


def csv_table(text, cols=None, d=3, where=None):
    rows = list(csv.DictReader(io.StringIO(text)))
    cols = cols or list(rows[0])
    out = []
    for r in rows:
        if where and not where(r):
            continue
        o = []
        for c in cols:
            try:
                v = float(r[c])
                o.append(int(v) if v == int(v) and "." not in r[c] else v)
            except ValueError:
                o.append(r[c])
        out.append(o)
    table(cols, out, d)


def sandra(path):
    return subprocess.run(["git", "show", f"origin/sandra:{path}"], capture_output=True, text=True, check=True).stdout


def mean(v):
    v = [x for x in v if x is not None and not math.isnan(x)]
    return sum(v) / len(v) if v else float("nan")


# ------------------------------------------------------------------------------------------------ training
def training_runs():
    dirs = sorted(glob.glob("results/grpo/*/")) + sorted(glob.glob("results/pickupdist_7b_partial*/partial_*/"))
    runs = []
    for d in dirs:
        name = os.path.basename(d.rstrip("/")).replace("pickupdist_7b_", "")
        runs.append(dict(dir=d, name=name, cfg=load(d + "config.json"),
                         m=[json.loads(x) for x in open(d + "metrics.jsonl")]))
    return runs


def group(n):
    if "pilot" in n:
        return "pilot / smoke test"
    if n.startswith("partial"):
        return "partial view"
    if n.startswith("warm"):
        return "warm-up"
    if n.startswith("branch"):
        return "branch"
    if "strong" in n:
        return "strong (4x shaping)"
    if n.endswith("_rep"):
        return "identical rerun"
    return "main (full view)"


def audit(runs):
    sec("D1", "Integrity check: logged success recomputed from the saved games")
    files = eps = bad = flag = 0
    seeds = set()
    for r in runs:
        logged = {x["iteration"]: x["eval"]["success_rate"] for x in r["m"] if x.get("eval")}
        for f in sorted(glob.glob(r["dir"] + "eval/iter_*.jsonl")):
            it = int(re.search(r"iter_(\d+)", f).group(1))
            n = s = 0
            for line in open(f):
                e = json.loads(line)
                last = e["steps"][-1] if e["steps"] else {}
                won = bool(last.get("terminated") and last.get("reward", 0) > 0)  # the environment's own signal
                n, s = n + 1, s + won
                flag += won != bool(e["summary"]["success"])
                seeds.add(e["meta"]["env_seed"])
            files, eps = files + 1, eps + n
            bad += it not in logged or abs(logged[it] - s / n) > 1e-9
    import pandas as pd
    ro = pd.read_parquet("results/games_20261206/rollouts.parquet")
    ga = pd.read_parquet("results/games_20261206/games.parquet")
    table(["check", "result"], [
        ["training runs checked", len(runs)], ["evaluation files / games", f"{files} / {eps}"],
        ["evaluation files whose success rate differs from the logged one", bad],
        ["games whose success flag differs from the environment's final reward", flag],
        ["rooms used for evaluation during training", f"{min(seeds)}–{max(seeds)}"],
        ["rooms used in the 250-room evaluation", f"{ga[ga.set == 'rooms250'].room.min()}–{ga[ga.set == 'rooms250'].room.max()}"],
        ["rooms seen in the replayed training games", f"{ro.room.min()}–{ro.room.max()} ({len(ro):,} games)"],
        ["rooms in both training and evaluation", len(set(ro.room) & set(ga.room))],
        ["room seeds shared between runbook datasets or with training",
         str(load(FULL + "/datasets/validation_summary.json")["seed_clashes"]
             + load(FULL + "/datasets/validation_summary.json")["training_seed_overlap"])]])
    assert bad == flag == 0


def training(runs):
    its = [0, 1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 64, 80]
    sec("D2", "Every training run on styx: settings, success at every checkpoint, training statistics")
    src("results/grpo/*/{config.json,metrics.jsonl}", "results/pickupdist_7b_partial*/*/{config.json,metrics.jsonl}")
    sub("Settings that differ between runs")
    table(["run", "group", "view", "reward", "coef", "seed", "advantage", "invalid outputs", "history", "start", "sampling offset"],
          [[r["name"], group(r["name"]), "full" if r["cfg"]["env"]["obs_format"].startswith("full") else "partial",
            r["cfg"]["grpo"]["shaping"].replace("none", "sparse"), r["cfg"]["grpo"]["shaping_coef"], r["cfg"]["seed"],
            r["cfg"]["grpo"]["advantage_mode"], r["cfg"]["grpo"]["invalid_attempts"],
            r["cfg"]["env"]["history_len"] if r["cfg"]["env"]["history_format"] != "none" else "none",
            (os.path.basename(str(r["cfg"]["grpo"].get("init_from")).split("/checkpoints")[0]).replace("pickupdist_7b_", "")
             if r["cfg"]["grpo"].get("init_from") else "base model"),
            r["cfg"]["grpo"].get("sampling_seed_offset", 0)] for r in runs], 1)
    sub("Greedy success (%) on evaluation rooms")
    p("Rooms 0–49 for every real run (pilots used fewer). A dash means no checkpoint: that run ended, or was not scheduled, there.")
    rows = []
    for r in runs:
        e = {x["iteration"]: x["eval"]["success_rate"] for x in r["m"] if x.get("eval")}
        rows.append([r["name"]] + [f"{100 * e[i]:.0f}" if i in e else "–" for i in its])
    table(["run"] + [str(i) for i in its], rows)
    extra = [f"{r['name']} {100 * x['eval']['success_rate']:.0f} (iteration {x['iteration']})" for r in runs for x in r["m"]
             if x.get("eval") and x["iteration"] not in its]
    p("Evaluations at other iterations (a run that stops early is evaluated once more at the end): " + ", ".join(extra) + ".")
    p("`distance_strong_seed1` shows 0 at iteration 64 because it collapsed at iterations 59-65 (unparseable answers) and then recovered.")
    sub("Training statistics")
    p("*Worst sampled success* is the lowest training success in iterations 2–12 (relative to the run's first iteration), where early collapse "
      "shows. *Iterations without signal*: every group had identical returns, so nothing was trained. *Games* = 64 per iteration.")
    rows = []
    for r in runs:
        t = [x for x in r["m"] if x.get("rollouts")]
        if not t:
            continue
        first = t[0]["iteration"]
        early = [x["rollouts"]["success_rate"] for x in t if first < x["iteration"] <= first + 11]
        ev = [x for x in r["m"] if x.get("eval")][-1]
        rows.append([r["name"], t[-1]["iteration"], sum(x.get("wall_time_s", 0) for x in t) / 3600,
                     t[0]["rollouts"]["success_rate"], min(early) if early else None, t[-1]["rollouts"]["success_rate"],
                     sum(1 for x in t if not x.get("n_samples")), mean([x["rollouts"]["invalid_rate_per_attempt"] for x in t]),
                     ev["eval"]["episode_length"]["mean"], ev["eval"]["invalid_rate_per_attempt"]])
    table(["run", "last iteration", "hours", "first sampled success", "worst sampled success", "last sampled success",
           "iterations without signal", "mean invalid rate", "last eval: episode length", "last eval: invalid rate"], rows, 2)
    sub("Zero-shot baselines (no training)")
    rows = []
    for f in sorted(glob.glob("results/pickupdist_7b_*baseline/*/metrics.json")):
        m, c = load(f), load(f.replace("metrics.json", "config.json"))
        a = m["action_counts"]
        h = c["env"]["history_len"] if c["env"]["history_format"] != "none" else "none"
        rows.append([f.split("/")[1].replace("pickupdist_7b_", ""), f.split("/")[2], c["env"]["obs_format"],
                     "all steps" if h is None else h, m["n_episodes"], m["success_rate"], m["episode_length"]["mean"],
                     f"{m['groups_with_mixed_success']}/{m['n_groups']}" if "groups" in f.split("/")[2] else "–",
                     ", ".join(f"{k} {v}" for k, v in a.items())])
    table(["experiment", "run", "observation", "history", "games", "success", "episode length", "mixed groups", "actions"], rows, 2)


# ------------------------------------------------------------------------------------------------ probing
TAGS = ["initial", "seed1", "seed2", "seed3", "seed4", "strong_seed0", "strong_seed1", "strong_seed2"]


def probing():
    sec("D3", "Linear probes: every concept, model and checkpoint (full view)")
    src("results/probing/<run>/results_v2.json")
    p("Mean over layers 19–28. R² for `dist`, accuracy for the others. The `strong_seed1` row `distance_64` is a collapsed checkpoint (0% success), so don't read anything into it. 491 test states from 50 rooms (`opt_action` 392, `target_closer` 460, "
      "`target_type` 207 from 21 rooms, `target_color` 168 from 17 rooms). `initial` is training seed 0.")
    data = {t: load(f"results/probing/{t}/results_v2.json") for t in TAGS}
    concepts = list(data["initial"]["concepts"])
    rows = []
    for t, d in data.items():
        for m, pr in d["probes"].items():
            if m == "base" and t != "initial":
                continue
            rows.append(["any" if m == "base" else t, m] + [mean([pr[c][i]["test"] for i in d["band"]]) for c in concepts])
    b = data["initial"]["probes"]["base"]
    rows.insert(0, ["–", "guessing"] + [b[c][24]["baseline"] for c in concepts])
    table(["run", "model_iteration"] + concepts, rows)
    sub("Distance minus semantic, same training seed, every shared checkpoint")
    p("95% cluster-bootstrap intervals over test rooms. They cover noise from the choice of test rooms for this one pair of models, **not** "
      "variation between training runs. Bold = the interval excludes 0. No correction for multiple tests.")
    rows = []
    for t, d in data.items():
        for c in concepts:
            row = [t, c]
            for k, v in d["tests"].items():
                m = re.fullmatch(re.escape(c) + r"\|distance_(\d+)-semantic_(\d+)", k)
                if m:
                    lo, hi = v["ci95"]
                    s = f"it {m[1]}: {v['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                    row.append(f"**{s}**" if lo > 0 or hi < 0 else s)
            rows.append(row + ["–"] * (6 - len(row)))
    table(["run", "concept", "1st checkpoint", "2nd", "3rd", "4th"], rows)
    sub("Trained minus base, last probed checkpoint")
    rows = []
    for t, d in data.items():
        for c in concepts:
            row = [t, c]
            for rew in ("distance", "semantic"):
                ks = [(int(m[1]), v) for k, v in d["tests"].items()
                      if (m := re.fullmatch(re.escape(c) + rf"\|{rew}_(\d+)-base", k))]
                it, v = max(ks, key=lambda x: x[0])
                lo, hi = v["ci95"]
                s = f"it {it}: {v['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                row.append(f"**{s}**" if lo > 0 or hi < 0 else s)
            rows.append(row)
    table(["run", "concept", "distance − base", "semantic − base"], rows)
    sub("Base model: every concept at every layer")
    table(["layer"] + concepts, [[i] + [b[c][i]["test"] for c in concepts] for i in range(29)])

    sec("D4", "CKA by layer (full view)")
    src("results/probing/<run>/results.json", "results/probing/seed_compare.json")
    p("Linear CKA on the 2,445 probe states, iteration 32. Layer 0 is undefined: every prompt ends in the same token.")
    cols = []
    for t in TAGS:
        c = load(f"results/probing/{t}/results.json")["cka"]
        g = lambda a, b: c.get(f"{a}|{b}") or c.get(f"{b}|{a}")
        cols.append((t, g("base", "distance_32"), g("base", "semantic_32"), g("distance_32", "semantic_32")))
    head = ["layer"] + [f"{t} {k}" for t, *_ in cols for k in ("B–D", "B–S", "D–S")]
    p("B–D: base vs distance. B–S: base vs semantic. D–S: distance vs semantic of the same seed.")
    table(head, [[i] + [x[i] if x else None for _, *xs in cols for x in xs] for i in range(1, 29)], 2)
    sub("Seed 0 vs seed 1, last checkpoints, mean over layers 18–28")
    s = load("results/probing/seed_compare.json")
    table(["pair", "kind", "CKA"], [[k.replace("|", " vs "), s["kind"][k], mean(v[18:29])] for k, v in s["cka"].items()])

    sec("D5", "The RL update: size, shared directions, reward test (full view)")
    for f, t in (("final_subspace_main", "main, 10 runs, iteration 32"), ("final_subspace_strong", "4x shaping, 6 runs, iteration 32")):
        d = load(f"results/probing/{f}/results.json")
        sub(t)
        src(f"results/probing/{f}/results.json")
        p("*constant part* = share of the update that is the same for every state. *overlap* = mean overlap of two runs' top-16 update directions "
          f"(chance {d['chance_overlap']:.4f}), within and between rewards, with the run-level permutation p. *explained by other runs* = variance of a "
          "held-out run's update captured by a 16-dimensional subspace learned from the other runs; *own* = by its own top 16.")
        table(["layer", "update size", "constant part", "overlap same reward", "overlap other reward", "p", "explained by other runs", "own", "random"],
              [[k, mean(list(v["size"].values())), mean(list(v["shift"].values())), v["group_test"]["within"], v["group_test"]["between"],
                v["group_test"]["p_perm"], mean(list(v["shared_loo"].values())), mean(list(v["own_topk"].values())),
                mean(list(v["random"].values()))] for k, v in d["layers"].items()])

    sec("D6", "Held-out-seed classifiers (full view)")
    p("A linear classifier learns from some seeds and is tested on the one left out. Chance is 0.5. The `3seeds` rows are earlier runs of the same test "
      "with 3 seeds per reward; the 5-seed rows replace them.")
    rows = []
    for f, t in (("final_reward_sig_main", "reward, main, 5 seeds"), ("final_stage_ctrl_main", "training stage (4 vs 32), main, 5 seeds"),
                 ("final_reward_sig_strong", "reward, 4x shaping, 3 seeds"), ("reward_signature_3seeds_it32", "reward, 3 seeds, iteration 32 (earlier)"),
                 ("reward_signature_3seeds_itmax", "reward, 3 seeds, last iteration (earlier)"), ("stage_control_3seeds", "training stage, 3 seeds (earlier)")):
        for k, v in load(f"results/probing/{f}/results.json")["layers"].items():
            u = v["full_update"]
            rows.append([t, k, u["mean_state_acc"], f"{u['runs_correct']}/{u['n_runs']}", u["null_mean"], u["p_perm"]])
    src("results/probing/{final_reward_sig_*,final_stage_ctrl_main,reward_signature_3seeds_*,stage_control_3seeds}/results.json")
    table(["test", "layer", "accuracy", "runs right", "mean of shuffled labels", "p"], rows)

    sec("D7", "Reward vs seed vs sampling: the factorial report, and the edit-sensitivity tables")
    paste("results/report/REPORT.md", "the *noise floor* section includes `semantic_seed2_rep`, a run that collapsed to 0% success, so its similarity numbers are not a "
          "valid noise floor. In the second sensitivity table, `branch_f0_semantic_r1_40` shows action change 0.00 and accuracy 0.00 because its first answer is "
          "almost always malformed; those action numbers are an artifact.")


# ------------------------------------------------------------------------------------------------ runbook
def runbook():
    sec("D8", "Representation-analysis runbook, full view: final report")
    paste(f"results/representation_analysis_shriaan_report_{TAG}/report_final/REPORT.md")
    sec("D9", "Runbook, full view: further tables")
    sub("Excess cross-reward dissimilarity, every iteration, family, copy and layer")
    src(FULL + "/analysis_similarity/excess_dissimilarity.csv")
    csv_table(open(FULL + "/analysis_similarity/excess_dissimilarity.csv").read(), d=4)
    sub("Success by reward and iteration (4 branches each, 250 rooms)")
    csv_table(open(FULL + "/analysis_behavior/reward_by_stage.csv").read(),
              ["reward", "iteration", "runs", "mean_success", "min", "max"])
    sub("Behavior details of all 75 checkpoints (250 rooms, greedy)")
    src(FULL + "/analysis_behavior/checkpoint_table.csv")
    csv_table(open(FULL + "/analysis_behavior/checkpoint_table.csv").read(),
              ["checkpoint_id", "success_rate", "mean_return", "mean_steps_success", "wrong_pickup_rate", "timeout_rate",
               "parse_fail_per_step", "episodes_with_parse_fail"])
    sub("Concept probes: macro-F1 of every model, layer and label")
    f = f"results/representation_analysis_shriaan_retry3_{TAG}/analysis_probes_retry2/metrics.csv"
    src(f)
    rows = list(csv.DictReader(open(f)))
    labels = sorted({r["label"] for r in rows})
    by = {(r["checkpoint"], int(r["layer"]), r["label"]): float(r["macro_f1"]) for r in rows}
    keys = sorted({(c, l) for c, l, _ in by})
    table(["model", "layer"] + labels, [[c, l] + [by.get((c, l, x)) for x in labels] for c, l in keys])
    sub("First-action accuracy under three prompt wordings (300 states)")
    csv_table(open(FULL + "/analysis_wording/action_consistency.csv").read())
    sub("Local-neighbourhood similarity (CKNNA)")
    src(FULL + "/analysis_cknna/summary.csv")
    csv_table(open(FULL + "/analysis_cknna/summary.csv").read())
    sub("Shift-or-same tests, 10 independent runs")
    paste(FULL + "/analysis_reward_axis/summary.md")
    sub("Transfer of probes and readouts between models")
    paste(FULL + "/analysis_transfer/summary.md")
    sub("Sparse autoencoder quality (both attempts failed their gate)")
    rows = []
    for t, f in (("runbook SAE", FULL + "/analysis_sae/quality.json"),
                 ("with AuxK", f"results/representation_analysis_shriaan_sae_auxk_{TAG}/analysis_sae_auxk/quality.json")):
        q = load(f)
        for s, v in list(q["seeds"].items()) + [("held-out family f1", q["f1_final_test_quality"])]:
            rows.append([t, s, v["explained_variance"], v["median_cosine"], v["dead_rate"], v["max_feature_freq"],
                         "selected" if s == str(q["selected_seed"]) else ""])
    table(["SAE", "seed / data", "explained variance", "median cosine", "dead features", "max feature frequency", ""], rows)
    p("Feature replication from family f0 to f1: 9/100 (runbook SAE) and 11/100 (AuxK) by the main rule; 0/100 in both sampling copies for both.")

    sec("D10", "Partial view, 5 distance vs 5 semantic runs")
    paste(PART5 + "/report/REPORT.md", "three labels in this auto-generated report are out of date. The text \"3 distance + 3 semantic\" / \"3 seeds\" is a leftover: these "
          "are 5 vs 5 runs. The classifier's p = 0.47 came from a permutation bug; the corrected value is 0.24 (next table). The one-line answer at the top predates the "
          "reward-axis tests below. The bootstrap interval of the CKA excess covers rooms only, not training runs. The check \"invisible edits: expected 0\" did not give exactly 0: for the untrained model the average is about 0.002, but the "
          "largest model-and-edit average is 0.143, as large as a visible recoloring. Batch-dependent rounding is the likely cause (we did not trace it), so ignore differences that small.")
    sub("Corrected classifier")
    paste(PART5 + "/analysis_classifier_fix/summary.md")
    sub("Shift-or-same tests and the visibility axis")
    paste(PART5 + "/analysis_reward_axis/summary.md")
    sub("Transfer of probes and readouts between models")
    paste(PART5 + "/analysis_transfer/summary.md")
    sec("D11", "Partial view, first analysis with 3 vs 3 runs (replaced by D10)")
    paste(PART3 + "/report/REPORT.md", "kept for completeness. It suggested an effect, which is why we trained two more seeds per reward. Use D10.")


def followups():
    sec("D12", "Over training: every checkpoint from iteration 1 to 80, both views")
    paste("results/representation_timecourse_20261203/analysis/summary.md",
          "gap = same-reward CKA minus cross-reward CKA at layer 24. NN = share of runs whose nearest neighbour has the same reward (chance 4/9). drift = CKA to the base "
          "model. D / S = distance / semantic. In the full view, the rows from iteration 48 on have fewer semantic runs because some stopped early.")
    sec("D13", "Robustness of the partial-view effect, whole-episode behavior, weight space")
    paste("results/representation_conclusive_20261204/summary.md")
    paste("results/representation_conclusive_20261204/ew/summary.md")
    sec("D14", "Mechanism checks")
    paste("results/representation_why_20261204/summary_amplify_levels.md")
    paste("results/representation_why_20261204/summary_signal.md", "the 16 p-values are not corrected for multiple tests.")
    sec("D15", "Interventions: steering and stitching")
    paste("results/representation_analysis_steer_20261203/steer_partial_analyze/summary.md")
    for v in ("partial", "full"):
        d = f"results/representation_analysis_stitch_20261203b/stitch_{v}"
        sub(f"Stitching, {v} view")
        paste(d + "_analyze/summary.md", "this test has no power. The \"transfer\" rates mostly count pairs whose answers already agreed before the swap; see the table after it.")
        cnt: dict = {}
        for line in open(d + "/swaps.jsonl"):
            r = json.loads(line)
            if not r["clean_already_source"]:
                c = cnt.setdefault((r["condition"], r["layer"]), [0, 0])
                c[0] += r["transfer"]
                c[1] += 1
        p("Only swaps where the model's answer did *not* already match the donor's:")
        table(["condition", "layer", "swaps", "answer became the donor's", "rate"],
              [[k[0], k[1], v[1], v[0], v[0] / v[1]] for k, v in sorted(cnt.items())], 4)


def behavior():
    sec("D16", "Replayed games, hint removal, known-vs-used")
    paste("results/games_20261206/findings.md", "\"failures ended by malformed output\" is the mean over runs (66%). Pooling all failed games gives 70%, the number quoted in the "
          "README and report. The spread over runs is large (0–100%).")
    import pandas as pd
    g = pd.read_parquet("results/games_20261206/games.parquet")
    g = g[g.set == "rooms250"]
    sub("Per model: success in open and blocked rooms, optimality, how failures end (250 rooms)")
    p("*solved optimally*: share of won games that used the fewest possible actions. Blocked rooms here are every solvable blocked room, not only those matched by distance.")
    rows = []
    for (v, run, it), x in g.groupby(["view", "run", "iteration"]):
        s, f, ok = x[x.success], x[~x.success], x[x.optimal.notna()]
        rows.append([v, run, int(it), x.success.mean(), ok[~ok.blocked].success.mean(), ok[ok.blocked].success.mean(), int(ok.blocked.sum()),
                     (s.steps == s.optimal).mean(), (f.reason == "invalid_termination").mean() if len(f) else None, x.first_optimal.mean()])
    table(["view", "run", "iteration", "success", "open rooms", "blocked rooms", "n blocked", "solved optimally", "failures ended by invalid output",
           "first action optimal"], rows, 2)
    paste("results/hint_ablation_20261206/hints_full/findings.md")
    paste("results/know_vs_do_20261206/summary.md")


def geometry():
    sec("D17", "Probe geometry: all tests")
    p("*drift* = cosine of a trained model's probe direction with the untrained model's. *overlap* = squared overlap of two concepts' probe subspaces. *angles* = cosine "
      "between two axes of one concept. p = exact run-level permutation, two-sided; corrected p = max-statistic correction within each family and layer. *split-half cos* = probes "
      "refitted on two disjoint halves of the rooms; below 1 even for an unchanged model, so the noise-corrected column divides it out.")
    for d, t in (("probe_geometry_7b_fine/main", "full view, iteration 32, 5 vs 5"), ("probe_geometry_7b/strong", "full view, 4x shaping, iteration 32, 3 vs 3"),
                 ("probe_geometry_7b_fine/partial", "partial view, iteration 80, 5 vs 5")):
        T = load(f"results/{d}/tests.json")
        for lay, v in T["layers"].items():
            sub(f"{t}: layer {lay}")
            src(f"results/{d}/tests.json")
            last = T["iteration"]
            rows = []
            for c, tr in v["transfer"].items():
                b = [x for x in tr if x["it"] == 0][0]
                e = [x for x in tr if x["it"] == last]
                fl = v["floor"].get(c, {})
                rows.append([c, b["baseline"], b["own_probe"], mean([x["base_probe"] for x in e]), mean([x["own_probe"] for x in e])]
                            + [fl.get(k) if not isinstance(fl.get(k), (list, dict)) else None for k in FLOOR]
                            + [v["same_place"].get(c, {}).get(k) for k in PLACE])
            table(["concept", "guessing", "untrained", "old probe on trained models", "refitted probe"]
                  + [NAMES[k] for k in FLOOR + PLACE], rows)
            for fam in ("drift", "overlap", "angles"):
                r = v["reward"][fam]
                L.append(f"<details><summary>{fam}: {len(r)} reward comparisons, smallest p = {min(x['p'] for x in r):.3f}, "
                         f"smallest corrected p = {min(x['p_fwer'] for x in r):.3f}</summary>\n")
                table(["comparison", "distance", "semantic", "difference", "p", "corrected p"],
                      [[x["metric"], x["distance"], x["semantic"], x["diff"], x["p"], x["p_fwer"]] for x in r])
                L.append("</details>\n")

    sec("D18", "All-pairs CKA matrix: group means at every layer (89 full-view models)")
    g = load("results/cka_matrix_7b_v2/full/groups_thr80.json")
    src("results/cka_matrix_7b_v2/full/groups_thr80.json")
    p(f"{g['n_hi']} models at or above 80% success, {g['n_lo']} below. Pairs: {g['hh']['n_pairs']} / {g['ll']['n_pairs']} / {g['hl']['n_pairs']}. Mean (SD).")
    c = lambda k, i: "–" if g[k]["mean"][i] is None else f"{g[k]['mean'][i]:.3f} ({g[k]['sd'][i]:.3f})"
    table(["layer", "both ≥ 80%", "both < 80%", "one of each"], [[i, c("hh", i), c("ll", i), c("hl", i)] for i in range(29)])


def tabular():
    sec("D19", "Tabular Q-learning study (Sandra)")
    p("From branch `sandra`, commit `1387776`. These are that branch's published summaries; its raw training logs are in Sandra's local archive, so we have not recomputed them.")
    for f, t in (("aggregate_learning", "Learning: every condition and checkpoint (means over 10 rooms x 10 seeds)"),
                 ("matched_vs_sparse", "Matched differences from sparse reward"), ("coefficient_learning", "Semantic coefficient study"),
                 ("paired_coefficient_differences", "Paired differences across each breakpoint")):
        x = sandra(f"artifacts/learning/{f}.csv")
        rows = list(csv.DictReader(io.StringIO(x)))
        L.append(f"<details><summary>{t} ({len(rows)} rows)</summary>\n")
        src(f"origin/sandra:artifacts/learning/{f}.csv")
        csv_table(x)
        L.append("</details>\n")
    L.append("<details><summary>Exact optimum of every room, discount and reward</summary>\n")
    src("origin/sandra:artifacts/exact_optima/conditions.csv")
    csv_table(sandra("artifacts/exact_optima/conditions.csv"))
    L.append("</details>\n")


def followups2():
    sec("D21", "Training signal, conflict rooms, residual geometry, shared failures")
    sub("Both rewards scored on the same training games")
    paste("results/reward_signal_20261207/summary.md", "cosine 1 = the two rewards would push the model the same way on these games. This compares signals on fixed games; "
          "it does not predict what another reward would have trained. The two views use different advantage rules, so don't compare their cosines directly.")
    sub("Rooms where the rewards want different solutions")
    paste("results/reward_conflict_20261207/summary.md")
    sub("Reward gap after accounting for task variables")
    paste("results/residual_geometry_20261207/summary.md", "the visibility effect was found on these same runs, so the corrected p-values here do not make it a confirmed result.")
    sub("Shared failures and loops")
    paste("results/shared_failures_20261207/summary.md")
    sub("Signal agreement over training, and where it comes from")
    paste("results/reward_signal_parts_20261207/summary.md", "20 independent runs only, so the overall cosines differ slightly from the 42-run table above. A dash or nan means one reward gives "
          "no signal there: with shaping only, all winning games earn the same total distance shaping.")
    sub("Prompts whose hint contradicts the coordinates")
    paste("results/hint_conflict/conflict/summary.md")
    sub("Gradients of both rewards on the same games")
    paste("results/gradient_alignment_v2/gradients/summary.md", "raw gradients on sampled games up to checkpoint 32, not the full training step. The all-lost rows rest on 21 (full) and 11 (partial) batches.")


def jobs():
    sec("D20", "Every job submitted through the launcher on styx")
    src("experiments/runs.tsv")
    p("`uncommitted` = files with uncommitted changes when the job was submitted. Each results directory has its own `git.txt`. The first probing jobs (Nov 19–23) used an older "
      "launcher that did not write to this list.")
    rows = list(csv.DictReader(open("experiments/runs.tsv"), delimiter="\t"))
    L.append(f"<details><summary>{len(rows)} entries</summary>\n")
    k = list(rows[0])
    table(["submitted (UTC)", "job", "experiment", "run", "commit", "uncommitted"], [[r[x] for x in k[:6]] for r in rows])
    L.append("</details>\n")


NAMES = {"base_vs_base": "split-half cos, untrained", "trained_vs_itself": "split-half cos, trained",
         "base_vs_trained": "split-half cos, untrained to trained", "corrected": "**noise-corrected cos to untrained**",
         "corrected_distance": "... distance runs", "corrected_semantic": "... semantic runs",
         "same_reward": "cos between same-reward runs", "cross_reward": "cos between cross-reward runs",
         "to_base": "raw cos to untrained", "p_same_gt_cross": "p (same > cross)"}
FLOOR: list[str] = []
PLACE: list[str] = []


def main():
    t = load("results/probe_geometry_7b_fine/main/tests.json")["layers"]["24"]
    FLOOR[:] = [k for k, v in t["floor"]["dist"].items() if isinstance(v, (int, float))]
    PLACE[:] = [k for k, v in t["same_place"]["dist"].items() if isinstance(v, (int, float))]
    runs = training_runs()
    audit(runs)
    training(runs)
    probing()
    runbook()
    followups()
    behavior()
    geometry()
    tabular()
    jobs()
    followups2()
    head = ["# Project reference: data appendix", "",
            "Every result table of the project, for looking numbers up. Start with [PROJECT_REFERENCE.md](PROJECT_REFERENCE.md), which explains what each one means and which to trust.", "",
            "**Generated** by `python -m analysis.project_reference` from the saved result files. Don't edit it by hand. Paths are relative to the repo; `results/` is on styx, not in git.", "",
            "## Contents", ""] + [f"- [{k}. {x}](#{k.lower()})" for k, x in TOC]
    with open(OUT, "w") as f:
        f.write("\n".join(head + L) + "\n")
    print(OUT, os.path.getsize(OUT) // 1024, "KB", len(TOC), "sections")


if __name__ == "__main__":
    main()
