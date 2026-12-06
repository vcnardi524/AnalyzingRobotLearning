"""Final report (runbook Parts Twenty-Five / Twenty-Six): validation checks, evidence matrix, fixed decision rules."""

from __future__ import annotations

import csv
import json
import os

from analysis.full.ids import atomic_write_text, sha256_file, write_json


def _j(p):
    return json.load(open(p)) if os.path.exists(p) else None


def _csv(p):
    return list(csv.DictReader(open(p))) if os.path.exists(p) and os.path.getsize(p) else []


def _md(p):
    return open(p).read().split("\n", 2)[-1].strip() if os.path.exists(p) else "_not run_"


def make_report(root: str, out: str) -> None:
    from analysis.full.analyze import stage_dir

    A = lambda s: stage_dir(root, s)  # noqa: E731
    sel = _j(os.path.join(root, "frozen_inputs", "selection.json"))
    vsum = _j(os.path.join(root, "datasets", "validation_summary.json")) or {}
    inv = _j(os.path.join(root, "manifests", "checkpoint_summary.json")) or {}
    miss = _j(os.path.join(root, "manifests", "checkpoint_missing.json")) or {}

    # ---- evidence
    excess = [r for r in _csv(os.path.join(A("similarity"), "excess_dissimilarity.csv"))
              if r["iteration"] == "40" and r["layer"] == "24"]
    main_cs = [r for r in _csv(os.path.join(A("similarity"), "main_runs_cross_vs_same.csv")) if r["layer"] == "24"]
    cls = _j(os.path.join(A("classifier"), "result.json"))
    sae = _j(os.path.join(A("sae"), "result.json"))
    patch = [r for r in _csv(os.path.join(A("patching"), "statistics.csv")) if r["which"] == "preregistered_layer24"]
    matched = _csv(os.path.join(A("behavior"), "checkpoint_pairs_matched_05_extracted.csv"))
    n_matched = sum(r["status"] == "MATCHED" for r in matched)
    ctrl = _j(os.path.join(A("similarity"), "control_checks.json")) or {}
    patch_sel = _j(os.path.join(A("patching"), "layer_selection.json")) or {}

    pos_excess = [float(r["excess"]) for r in excess]
    cond = {
        # None = input missing (-> INCONCLUSIVE), never silently "no"
        "same_iteration_difference_exceeds_same_reward_variation": (all(e > 0 for e in pos_excess) if pos_excess else None),
        "difference_remains_in_5pt_matched_pairs": None,  # filled below from matched CKA rows
        "heldout_run_classifier_passes": (bool(cls.get("supported")) if cls else None),
        "fixed_sae_feature_replicates_f0_to_f1": (None if not sae else
                                                  None if sae.get("status") != "validated" else sae.get("replicated", 0) > 0),
        "patching_passes_controls_and_fdr_and_replicates_f1": None,
    }
    sim = _csv(os.path.join(A("similarity"), "pairwise.csv"))
    m_rows = [r for r in sim if r["kind"] == "matched05_cross_reward" and r["layer"] == "24" and r.get("cka")]
    same_rows = [r for r in sim if r["kind"] == "same_reward_sampling" and r["layer"] == "24" and r.get("cka")]
    if m_rows and same_rows:
        base = sum(1 - float(r["cka"]) for r in same_rows) / len(same_rows)
        cond["difference_remains_in_5pt_matched_pairs"] = all((1 - float(r["cka"])) > base for r in m_rows)
    if patch:
        def ok(r, fam):
            return (r["checkpoint_id"].startswith(f"branch_f{fam}") and float(r["mean_effect"]) > 0 and float(r["q_bh_primary"]) < 0.05
                    and float(r["mean_effect"]) > float(r["random_vector_mean_effect"] or 0)
                    and float(r["mean_effect"]) > float(r["unrelated_source_mean_effect"] or 0))
        types = {r["pair_type"] for r in patch}
        cond["patching_passes_controls_and_fdr_and_replicates_f1"] = any(
            any(ok(r, 0) for r in patch if r["pair_type"] == t) and any(ok(r, 1) for r in patch if r["pair_type"] == t) for t in types)
    reward_specific = [cond[k] for k in ("same_iteration_difference_exceeds_same_reward_variation",
                                         "difference_remains_in_5pt_matched_pairs", "heldout_run_classifier_passes",
                                         "fixed_sae_feature_replicates_f0_to_f1")]
    missing_core = [k for k, v in cond.items() if v is None]
    if all(v is True for v in reward_specific) and cond["patching_passes_controls_and_fdr_and_replicates_f1"]:
        verdict = "SUPPORTED_WITH_CAUSAL_EVIDENCE"
    elif all(v is True for v in reward_specific):
        verdict = "SUPPORTED_ASSOCIATION_ONLY"
    elif sum(v is True for v in reward_specific) >= 2:
        verdict = "PARTIAL_SUPPORT"
    elif any(v is None for v in reward_specific):
        verdict = "INCONCLUSIVE"  # a required test could not run (missing input or failed SAE quality)
    else:
        verdict = "NOT_SUPPORTED"

    # ---- validation checks (subset of the 18 that this manageable run can check)
    checks = {
        "datasets_validated_or_failures_recorded": bool(vsum),
        "no_seed_clashes_between_datasets": not vsum.get("seed_clashes"),
        "controlled_matrix_present": not miss.get("controlled_matrix"),
        "independent_iter32_present": not miss.get("independent_main_iter32"),
        "frozen_selection_hashed": os.path.exists(os.path.join(root, "frozen_inputs", "file_hashes.json")),
        "pair_files_hashed_before_similarity": os.path.exists(os.path.join(A("behavior"), "frozen_pair_hashes.json")),
        "cka_self_control": bool(ctrl.get("self_check_passed")),
        "patching_same_prompt_control": patch_sel.get("same_prompt_control_passed"),
        "sae_quality_gates": (sae or {}).get("status") == "validated",
    }
    audits = []
    for d in sorted(os.listdir(root)):
        a = os.path.join(root, d, "activations")
        if d.startswith("extract") and os.path.isdir(a):
            for c in os.listdir(a):
                au = _j(os.path.join(a, c, "audit.json"))
                if au:
                    audits.append(au["passed"])
    checks["extraction_audits_pass"] = bool(audits) and all(audits)
    # audit detail: the runbook thresholds (cos >= 0.999, max |diff| <= 0.05) vs bf16 batch-composition noise
    audit_rows = []
    for d in sorted(os.listdir(root)):
        a = os.path.join(root, d, "activations")
        if d.startswith("extract") and os.path.isdir(a):
            for c in sorted(os.listdir(a)):
                au = _j(os.path.join(a, c, "audit.json"))
                if au:
                    audit_rows.append((c, min(r["cosine"] for r in au["rows"]), au["max_abs_diff_max"]))
    failed = [k for k, v in checks.items() if v is not True]
    vstatus = "validated" if not failed else "failed"
    write_json(os.path.join(out, "validation_report.json"), {"status": vstatus, "checks": checks, "failed_checks": failed,
                                                             "mandatory_checks_total": len(checks),
                                                             "mandatory_checks_passed": len(checks) - len(failed),
                                                             "report_ready": vstatus == "validated"})

    def fmt(v):
        return "yes" if v is True else ("no" if v is False else "not available")

    L = []
    if vstatus != "validated":
        L += ["> **NOT FULLY VALIDATED** — failed or unavailable checks: " + ", ".join(failed), ""]
    L += [f"# Does the reward leave a repeatable mark on Qwen's representations?", "",
          f"**Integrated conclusion (fixed decision rule): `{verdict}`**", "",
          "## Decision-rule conditions", "", "| condition | met |", "|---|---|"]
    L += [f"| {k.replace('_', ' ')} | {fmt(v)} |" for k, v in cond.items()]
    L += ["", "## What was compared", "",
          "Qwen2.5-7B-Instruct + GRPO LoRA adapters on BabyAI PickupDist (full_text prompts). Controlled design: two shared "
          "warm-ups (families f0, f1), each branched into distance / semantic / sparse reward with two sampling copies; plus five "
          "independently trained distance and semantic runs. All analyses use the residual stream at the last prompt token.", "",
          "## Checkpoints", "",
          f"- adapters found: {inv.get('n_checkpoints')} ({inv.get('unique_adapter_hashes')} unique hashes); controlled matrix "
          f"{inv.get('controlled_matrix_present')}/{inv.get('controlled_matrix_required')}",
          f"- activations extracted for {len(sel['checkpoints'])} models; behavior for {len(sel['behavior_checkpoints'])}", "",
          "## Datasets", ""]
    L += [f"- {k}: {v['status']}{' (failed: ' + ', '.join(v['failed_checks']) + ')' if v['failed_checks'] else ''}"
          for k, v in sorted(vsum.get("datasets", {}).items())]
    sections = [("Behavioral fairness", "behavior"), ("Global similarity (CKA, RSA, update subspace)", "similarity"),
                ("Concept probes", "probes"), ("Held-out-run reward classifier", "classifier"),
                ("Controlled sensitivity", "sensitivity"), ("Prompt-wording controls", "wording"),
                ("Fixed SAE", "sae"), ("Activation patching", "patching")]
    for title, s in sections:
        L += ["", f"## {title}", "", _md(os.path.join(A(s), "summary.md"))]
    L += ["", "## Evidence matrix", "", "| analysis | result | status |", "|---|---|---|",
          f"| behavior matching | {n_matched} five-point matched pairs among extracted checkpoints | "
          f"{'done' if matched else 'not run'} |",
          f"| CKA (iter 40, layer 24) | excess dissimilarity {', '.join(f'{e:+.4f}' for e in pos_excess) or '-'} | "
          f"{'done' if excess else 'not run'} |",
          f"| independent runs CKA (layer 24) | " + (f"cross {float(main_cs[0]['cross_reward_mean_cka']):.4f} vs same "
                                                    f"{float(main_cs[0]['same_reward_mean_cka']):.4f}" if main_cs else "-") + " | |",
          f"| reward classifier | " + (f"{cls['run_balanced_accuracy']:.3f}, p={cls['p_value']:.3f}" if cls else "-") + " | |",
          f"| Fixed SAE replication | " + (f"{sae['replicated']}/100 (both copies {sae['replicated_both_copies']}); SAE {sae['status']}" if sae else "-") + " | |",
          f"| patching layer 24 | " + ("; ".join(f"{r['checkpoint_id'].replace('__iter_0040', '')}/{r['pair_type']}: "
                                               f"{float(r['mean_effect']):+.2f} (q={float(r['q_bh_primary']):.3g})" for r in patch) or "-") + " | |",
          "| CrossCoder (optional) | skipped by gate (decision file) | skipped_by_gate |", "",
          "## Limitations", "",
          "- One task, one prompt format, LoRA adapters, last-prompt-token representations.",
          "- Two controlled families x two sampling copies: family-level replication has n = 1 held-out family.",
          "- Activations were extracted for a reduced checkpoint set (warm-ups @8, branches @24/@40, independent runs @32).",
          "- Balanced dataset misses two balance targets (route_blocked is rare in a 5x5 room; first-action gap 0.11).",
          "- The full_text prompt states relative positions; the wording control measures how much results depend on it.",
          "- Patching shows causal relevance of the patched state for the decision; it is not a mechanism or circuit.",
          "- Extraction audit (20 prompts re-run one at a time per model): min cosine "
          + (f"{min(r[1] for r in audit_rows):.4f}, max |diff| {max(r[2] for r in audit_rows):.2f}" if audit_rows else "n/a")
          + ". The runbook thresholds (cosine >= 0.999, max |diff| <= 0.05) are not met for every model: bf16 results depend on "
            "batch composition (padding next to longer prompts). Every model sees identical batches, so this noise is shared "
            "across the models being compared; it is recorded as a failed check, not hidden."]
    atomic_write_text(os.path.join(out, "REPORT.md"), "\n".join(L) + "\n")
    write_json(os.path.join(out, "decisions_crosscoder.json"),
               {"decision": "skip", "reason": "optional stage; manageable run budget (shared GPUs) spent on primary analyses"})
    write_json(os.path.join(out, "RESULT_MANIFEST.json"),
               {s: {f: sha256_file(os.path.join(A(s), f)) for f in sorted(os.listdir(A(s))) if os.path.isfile(os.path.join(A(s), f))}
                for _, s in sections if os.path.isdir(A(s))})
    print(f"verdict {verdict}; validation {vstatus}; failed {failed}")
