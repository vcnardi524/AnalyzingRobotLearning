"""Dataset validation (runbook Part Five "Rebuild validation" / "Split integrity" and Part Six outputs)."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from multiprocessing import Pool

from analysis.full import state as S
from analysis.full.datasets import WORKERS, wording_violations
from analysis.full.ids import read_jsonl, sha256_file, write_json, atomic_write_text

EXPECTED = {"reproduction": 2445, "behavior": 250, "balanced": 2400, "controlled": 3000, "wording": 900,
            "fixed_sae": 10000, "patching": 400}
STATE_DATASETS = ("balanced", "controlled", "wording", "fixed_sae", "patching")


def _verify(rec):
    return rec["prompt_id"], S.verify_record(rec)


def validate_dataset(name: str, d: str) -> dict:
    fn = "states.jsonl"
    rows = read_jsonl(os.path.join(d, fn))
    rep = {"dataset": name, "rows": len(rows), "expected_rows": EXPECTED[name], "checks": {}}
    c = rep["checks"]
    c["row_count"] = len(rows) == EXPECTED[name]
    man = json.load(open(os.path.join(d, "manifest.json")))
    c["manifest_hash"] = man.get("sha256") == sha256_file(os.path.join(d, fn))
    if name in STATE_DATASETS:
        with Pool(WORKERS) as p:
            res = p.map(_verify, rows, chunksize=50)
        bad = [(pid, e) for pid, e in res if e]
        rep["rebuild_mismatches"] = bad[:50]
        rep["n_rebuild_mismatches"] = len(bad)
        c["rebuild_relabel_rerender"] = not bad
        ids = Counter(r["prompt_id"] for r in rows)
        c["unique_prompt_ids"] = all(v == 1 for v in ids.values())
        fam_split = defaultdict(set)
        for r in rows:
            fam_split[r["family_id"]].add(r["split"])
        c["family_in_one_split"] = all(len(v) == 1 for v in fam_split.values())
        texts = Counter(r["prompt_text_sha256"] for r in rows)
        c["no_duplicate_prompt_text"] = all(v == 1 for v in texts.values())
    if name == "wording":
        trip = defaultdict(list)
        for r in rows:
            trip[r["environment_seed"]].append(r)
        ok = True
        for rs in trip.values():
            ok &= len(rs) == 3 and len({S.state_hash(r) for r in rs}) == 1 and len({r["mission"] for r in rs}) == 1
            ok &= len({json.dumps(r["labels"], sort_keys=True) for r in rs}) == 1
            ok &= len({r["prompt_text_sha256"] for r in rs}) == 3
            ok &= not any(wording_violations(r) for r in rs if r["variant"] == "coordinates_only")
        c["wording_triples"] = ok
    if name == "controlled":
        inv = read_jsonl(os.path.join(d, "edit_invariants.jsonl"))
        c["edit_invariants"] = len(inv) == 2500 and all(i["validation_status"] == "passed" for i in inv)
    if name == "patching":
        pairs = read_jsonl(os.path.join(d, "pairs.jsonl"))
        cnt = Counter((p["pair_type"], p["split"]) for p in pairs)
        c["pair_counts"] = all(cnt[(t, s)] == n for t in ("mission_swap", "roadblock")
                               for s, n in (("discovery", 60), ("validation", 20), ("final_test", 20)))
        c["pair_actions_differ"] = all(p["correct_action_a"] != p["correct_action_b"] for p in pairs)
    if name == "reproduction":
        comp = json.load(open(os.path.join(d, "comparison_to_repository.json")))
        c["matches_repository"] = comp["comparison_status"] in ("byte_exact", "semantic_exact")
    if name == "balanced":
        bal = json.load(open(os.path.join(d, "balance_report.json")))
        c["balance_within_tolerance"] = bal["overall"]["all_passed"]
    rep["status"] = "validated" if all(c.values()) else "failed"
    rep["failed_checks"] = [k for k, v in c.items() if not v]
    write_json(os.path.join(d, "validation_report.json"), rep)
    files = sorted(f for f in os.listdir(d) if f != "sha256sums.txt" and os.path.isfile(os.path.join(d, f)))
    atomic_write_text(os.path.join(d, "sha256sums.txt"),
                      "".join(f"{sha256_file(os.path.join(d, f))}  {f}\n" for f in files))
    _readme(name, d, man, rep)
    return rep


def _readme(name, d, man, rep):
    lines = [f"# Dataset `{name}`", "",
             "Built by `python -m analysis.full build-datasets` (branch `shriaan`, source commit 9736269).", "",
             f"- seed range: {man.get('seed_range', [0, 249])}",
             f"- rows: {rep['rows']} (expected {rep['expected_rows']})",
             f"- split counts: {man.get('split_counts', {})}",
             f"- rejections: {man.get('rejections', 0)} (see rejection_log.jsonl)",
             f"- validation status: **{rep['status']}**; failed checks: {rep['failed_checks'] or 'none'}", ""]
    if man.get("deviations"):
        lines += ["## Deviations from the runbook text", ""] + [f"- **{k}**: {v}" for k, v in man["deviations"].items()]
    atomic_write_text(os.path.join(d, "README.md"), "\n".join(lines) + "\n")


def split_registry(root: str) -> dict:
    """Every environment seed belongs to exactly one dataset (behavior/state datasets; reproduction uses 0-249)."""
    reg, clashes = {}, []
    for name in ("behavior",) + STATE_DATASETS:
        p = os.path.join(root, name, "states.jsonl")
        if not os.path.exists(p):
            continue
        for r in read_jsonl(p):
            s = r["environment_seed"]
            prev = reg.get(s)
            if prev and prev["dataset"] != name:
                clashes.append(s)
            reg[s] = {"dataset": name, "split": r["split"]}
    for s in range(0, 250):
        if s in reg:
            clashes.append(s)
        reg[s] = {"dataset": "reproduction", "split": "reproduction"}
    out = {"seeds": {str(k): v for k, v in sorted(reg.items())}, "clashes": clashes,
           "training_seed_overlap": [s for s in reg if s >= 100_000]}
    write_json(os.path.join(root, "split_registry.json"), out)
    return out
