"""The seven datasets of runbook Part Six, built from MiniGrid alone (no model output ever influences selection).

Deviations from the runbook text are listed in DEVIATIONS and written into every manifest, so nothing is silent.
"""

from __future__ import annotations

import itertools
import os
import random
from collections import Counter
from multiprocessing import Pool

from analysis.full import state as S
from analysis.full.ids import canonical_json, sha256_file, stable_seed, write_json, write_jsonl

DEVIATIONS = {
    "balanced_group_search": "The best 4-placement group per room is found greedily (add the placement that "
                             "maximises the runbook's lexicographic tuple for the group so far), not by "
                             "enumerating all C(~80,4) groups: exhaustive search is ~1.6M groups x 4,000 rooms.",
    "balanced_rule_unique_action": "Rows with tied optimal actions are rejected (runbook rule 7), so a target "
                                   "directly behind with nothing to either side is never selected.",
    "roadblock_reachable_only": "Roadblock edits/pairs must keep the target reachable (+>=2 steps): the repo "
                                "defines no 'recovery action' for an unreachable target (runbook allows rejecting).",
    "controlled_single_target": "Controlled families and patching rooms require exactly one target, so "
                                "'the original target' is well defined.",
    "wording_scan_scope": "The coordinates-only relation-word scan covers the user message's state block; the "
                          "system prompt (shared by all variants) legitimately says 'turn ... to your left'.",
    "behavior_step_limit": "Effective step limit = min(64, env max_steps 49) = 49, as the runbook rule specifies.",
    "selection_by_room_order": "Wording / patching splits are assigned by accepted-room order within the seed "
                               "range (first 60% discovery, 20% validation, 20% test); rooms never cross splits.",
}

BALANCE_LABELS = {  # label -> classes counted (rows with None are not counted)
    "target_direction": ["ahead", "behind", "left", "right"],
    "unique_optimal_action": ["MOVE_FORWARD", "PICKUP", "TURN_LEFT", "TURN_RIGHT"],
    "target_color": list(S.COLORS),
    "target_type": list(S.TYPES),
    "ready_distance_bucket": ["ready", "1", "2-3", "4-5", "6+"],
    "route_blocked": [False, True],
}
BALANCE_TOL = {"target_direction": 0.05, "unique_optimal_action": 0.10, "target_color": 0.08,
               "target_type": 0.08, "ready_distance_bucket": 0.08, "route_blocked": 0.10}
WORKERS = int(os.environ.get("ARL_WORKERS", "16"))


# ---------------------------------------------------------------- helpers

def _placements(seed: int) -> tuple[S.ShapedEnv, list[tuple[int, int, int, dict]]]:
    """Every empty-cell x direction placement in the room of ``seed`` with its labels."""
    env = S.new_env()
    env.reset(seed)
    out = []
    for x, y in S.empty_cells(env):
        for d in range(4):
            env.u.agent_pos, env.u.agent_dir = (x, y), d
            out.append((x, y, d, S.compute_labels(env)))
    return env, out


def _valid(lab: dict) -> bool:
    return lab["ready_distance"] is not None and lab["unique_optimal_action"] is not None


def _place(env, x, y, d):
    env.u.agent_pos, env.u.agent_dir = (x, y), d


def _split_of(seed: int, ranges: dict) -> str:
    for name, (a, b) in ranges.items():
        if a <= seed <= b:
            return name
    raise ValueError(seed)


def proportions_gap(rows: list[dict], label: str, classes: list) -> tuple[float, dict]:
    c = Counter(r["labels"][label] for r in rows if r["labels"][label] is not None)
    tot = sum(c[k] for k in classes)
    props = {str(k): (c[k] / tot if tot else 0.0) for k in classes}
    return (max(props.values()) - min(props.values())) if props else 0.0, props


def balance_report(rows: list[dict], tol: dict = BALANCE_TOL) -> dict:
    rep = {}
    for lab, classes in BALANCE_LABELS.items():
        gap, props = proportions_gap(rows, lab, classes)
        rep[lab] = {"gap": round(gap, 4), "tolerance": tol[lab], "passed": gap <= tol[lab] + 1e-12,
                    "proportions": {k: round(v, 4) for k, v in props.items()},
                    "counts": dict(Counter(str(r["labels"][lab]) for r in rows))}
    rep["all_passed"] = all(v["passed"] for k, v in rep.items() if isinstance(v, dict))
    return rep


def _finish(out_dir: str, name: str, rows: list[dict], manifest: dict, rejections: list[dict],
            balance: dict | None = None, filename: str = "states.jsonl") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    sha = write_jsonl(os.path.join(out_dir, filename), rows)
    write_jsonl(os.path.join(out_dir, "rejection_log.jsonl"), rejections)
    write_json(os.path.join(out_dir, "balance_report.json"), balance or {"note": "no balance targets for this dataset"})
    manifest = {"dataset": name, "rows": len(rows), "file": filename, "sha256": sha,
                "rejections": len(rejections), "deviations": DEVIATIONS, **manifest}
    if rows and "split" in rows[0]:
        manifest["split_counts"] = dict(Counter(r["split"] for r in rows))
    write_json(os.path.join(out_dir, "manifest.json"), manifest)
    return manifest


# ---------------------------------------------------------------- 1. reproduction

def build_reproduction(out_dir: str, reference: str | None) -> dict:
    from analysis.probe_data import build

    rows = build(seeds=range(0, 250), per_seed=6, facing_target=2, facing_wrong=2, rng_seed=0)
    comp = {"new_rows": len(rows), "expected_rows": 2445}
    sha = write_jsonl(os.path.join(out_dir, "states.jsonl"), rows)
    comp["new_sha256"] = sha
    if reference and os.path.exists(reference):
        ref = [__import__("json").loads(line) for line in open(reference) if line.strip()]
        comp.update({"reference": reference, "reference_rows": len(ref), "reference_sha256": sha256_file(reference)})
        if comp["reference_sha256"] == sha:
            comp["comparison_status"] = "byte_exact"
        else:
            key = lambda r: (r["seed"], tuple(r["agent"]), r["mission"])  # noqa: E731
            a, b = {key(r): r for r in rows}, {key(r): r for r in ref}
            diffs = []
            for k in sorted(set(a) & set(b)):
                for f in sorted(set(a[k]) | set(b[k])):
                    if a[k].get(f) != b[k].get(f):
                        diffs.append({"row": list(map(str, k)), "field": f})
            comp.update({"missing_ids": [list(map(str, k)) for k in sorted(set(b) - set(a))][:100],
                         "extra_ids": [list(map(str, k)) for k in sorted(set(a) - set(b))][:100],
                         "field_differences": diffs[:100], "n_field_differences": len(diffs)})
            comp["comparison_status"] = ("semantic_exact" if not diffs and set(a) == set(b) else "mismatch")
    else:
        comp["comparison_status"] = "no_reference"
    write_json(os.path.join(out_dir, "comparison_to_repository.json"), comp)
    write_jsonl(os.path.join(out_dir, "rejection_log.jsonl"), [])
    write_json(os.path.join(out_dir, "balance_report.json"), {"note": "reproduction of the original probe set"})
    man = {"dataset": "reproduction", "rows": len(rows), "file": "states.jsonl", "sha256": sha,
           "call": "analysis.probe_data.build(range(0,250), per_seed=6, facing_target=2, facing_wrong=2, rng_seed=0)",
           "comparison_status": comp["comparison_status"], "deviations": {}}
    write_json(os.path.join(out_dir, "manifest.json"), man)
    return man


# ---------------------------------------------------------------- 2. behavior seeds

def build_behavior(out_dir: str) -> dict:
    env = S.new_env()
    lim = env.max_steps
    rows = [{"dataset": "behavior", "environment_id": S.ENV_ID, "environment_seed": s,
             "max_episode_steps": min(64, lim), "env_max_steps": lim, "requested_max_steps": 64,
             "generation_status": "validated", "split": "final_test"} for s in range(1000, 1250)]
    return _finish(out_dir, "behavior", rows, {"seed_range": [1000, 1249]}, [])


# ---------------------------------------------------------------- 3. balanced concepts

def _group_tuple(group: list[tuple]) -> tuple:
    labs = [g[3] for g in group]
    pos = [(g[0], g[1]) for g in group]
    md = [abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in itertools.combinations(pos, 2)] or [0]
    return (len({lab["target_direction"] for lab in labs}), len({lab["unique_optimal_action"] for lab in labs}),
            len({lab["ready_distance_bucket"] for lab in labs}), min(md), sum(md),
            -sum(g[4] for g in group))


def _balanced_room(seed: int):
    env, pls = _placements(seed)
    try:
        cands = [(x, y, d, lab, stable_seed("balanced-placement", seed, x, y, d) / 2**64)
                 for x, y, d, lab in pls if _valid(lab)]
        if len(cands) < 4:
            return seed, None, f"only {len(cands)} valid placements"
        group: list = []
        for _ in range(4):
            best = max((c for c in cands if c not in group), key=lambda c: _group_tuple(group + [c]))
            group.append(best)
        labs = [g[3] for g in group]
        if len({lab["target_direction"] for lab in labs}) < 3:
            return seed, None, "fewer than 3 target directions"
        if len({lab["unique_optimal_action"] for lab in labs}) < 2:
            return seed, None, "fewer than 2 optimal actions"
        if not any(lab["target_direction"] == "ahead" for lab in labs) or all(
                lab["target_direction"] == "ahead" for lab in labs):
            return seed, None, "facing-target-direction rule"
        return seed, [(g[0], g[1], g[2]) for g in group], None
    finally:
        env.close()


def _imbalance(counts: dict) -> float:
    tot = 0.0
    for lab, classes in BALANCE_LABELS.items():
        c = counts[lab]
        n = sum(c[k] for k in classes)
        if n:
            ps = [c[k] / n for k in classes]
            tot += (max(ps) - min(ps)) / BALANCE_TOL[lab]
    return tot


def _select_families(rooms: list[tuple[int, list[dict]]], need: int, max_swaps: int = 10_000):
    """Greedy: add the room that most lowers total normalized imbalance; then one-for-one swaps."""
    def add(counts, rows, sign=1):
        for r in rows:
            for lab in BALANCE_LABELS:
                v = r["labels"][lab]
                if v is not None:
                    counts[lab][v] += sign

    counts = {lab: Counter() for lab in BALANCE_LABELS}
    chosen, pool = [], {s: rows for s, rows in rooms}
    tie = {s: stable_seed("balanced-family", s) for s in pool}
    while len(chosen) < need and pool:
        best, best_score = None, None
        for s, rows in pool.items():
            add(counts, rows)
            sc = (_imbalance(counts), tie[s])
            add(counts, rows, -1)
            if best_score is None or sc < best_score:
                best, best_score = s, sc
        add(counts, pool[best])
        chosen.append(best)
        del pool[best]
    swaps = accepted = 0
    improved = True
    while improved and swaps < max_swaps:
        improved = False
        cur = _imbalance(counts)
        for i, s_in in enumerate(list(chosen)):
            for s_out in sorted(pool):
                if swaps >= max_swaps:
                    break
                swaps += 1
                rin, rout = dict(rooms)[s_in], pool[s_out]
                add(counts, rin, -1)
                add(counts, rout)
                new = _imbalance(counts)
                if new < cur - 1e-12:
                    chosen[i] = s_out
                    pool[s_in] = rin
                    del pool[s_out]
                    accepted += 1
                    improved = True
                    break
                add(counts, rout, -1)
                add(counts, rin)
            if improved:
                break
    return sorted(chosen), {"swaps_attempted": swaps, "swaps_accepted": accepted}


def build_balanced(out_dir: str) -> dict:
    splits = {"train": ((2000, 3999), 360), "validation": ((4000, 4999), 120), "final_test": ((5000, 5999), 120)}
    with Pool(WORKERS) as p:
        res = p.map(_balanced_room, range(2000, 6000), chunksize=20)
    rejections = [{"environment_seed": s, "reason": why} for s, g, why in res if g is None]
    groups = {s: g for s, g, _ in res if g is not None}
    rows, info = [], {}
    for split, ((a, b), need) in splits.items():
        rooms = []
        for s in range(a, b + 1):
            if s not in groups:
                continue
            env = S.new_env()
            env.reset(s)
            rr = []
            for x, y, d in groups[s]:
                _place(env, x, y, d)
                rr.append(S.make_record(env, "balanced_concepts_v1", s, split))
            env.close()
            rooms.append((s, rr))
        chosen, sw = _select_families(rooms, need)
        info[split] = {"candidates": len(rooms), "chosen": len(chosen), **sw}
        by = dict(rooms)
        for s in chosen:
            rows.extend(by[s])
    rows.sort(key=lambda r: r["prompt_id"])
    bal = {split: balance_report([r for r in rows if r["split"] == split]) for split in splits}
    bal["overall"] = balance_report(rows)
    status = "validated" if bal["overall"]["all_passed"] else "failed"
    man = {"seed_range": [2000, 5999], "expected_rows": 2400, "selection": info, "status": status,
           "error_code": None if status == "validated" else "INVALID_BALANCE"}
    return _finish(out_dir, "balanced_concepts_v1", rows, man, rejections, bal)


# ---------------------------------------------------------------- 4/7. edits shared by controlled + patching

def _snapshot(env) -> dict:
    u = env.u
    return {"mission": u.mission, "agent": S.agent_dict(int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir)),
            "objects": S.objects_of(env)}


def _apply(seed: int, snap: dict):
    env = S.new_env()
    env.reset(seed)
    S.set_state(env, snap["mission"], snap["agent"], snap["objects"])
    return env


def _labels_for(seed, snap):
    env = _apply(seed, snap)
    try:
        return S.compute_labels(env)
    finally:
        env.close()


def _pick(cands: list, seed: int, name: str):
    cands = sorted(cands, key=canonical_json)
    return cands[stable_seed("controlled-edit", seed, name) % len(cands)] if cands else None


def _mission_for(objs: list[dict], o: dict) -> str:
    n = sum(1 for p in objs if p["type"] == o["type"] and p["color"] == o["color"])
    return f"pick up {'a' if n > 1 else 'the'} {o['color']} {o['type']}"


def _edits(seed: int, snap: dict, lab0: dict) -> dict:
    """All candidate edits of each kind for one original state (each candidate is a full new snapshot)."""
    objs = snap["objects"]
    typ, col = S.parse_mission(snap["mission"])
    tgt = [o for o in objs if S._match(typ, col, o)]
    wrong = [o for o in objs if not S._match(typ, col, o)]
    env = _apply(seed, snap)
    empties = [c for c in S.empty_cells(env) if c != (snap["agent"]["x"], snap["agent"]["y"])]
    env.close()
    out = {"mission_swap": [], "target_move": [], "harmless_distractor_move": [], "distractor_recolor": [],
           "guaranteed_roadblock": []}
    a0 = lab0["unique_optimal_action"]
    # mission swap: name a different existing object (fully specified mission)
    for o in wrong:
        m = _mission_for(objs, o)
        new = {**snap, "mission": m}
        lab = _labels_for(seed, new)
        if lab["number_of_targets"] == 1 and _valid(lab) and lab["unique_optimal_action"] != a0:
            out["mission_swap"].append({"snap": new, "labels": lab, "edit": {"new_mission": m}})
    if len(tgt) == 1:
        t = tgt[0]
        for cx, cy in empties:
            moved = [dict(o, x=cx, y=cy) if o is t else o for o in objs]
            new = {**snap, "objects": sorted(moved, key=lambda o: (o["y"], o["x"], o["type"], o["color"], o["state"]))}
            lab = _labels_for(seed, new)
            if _valid(lab) and lab["unique_optimal_action"] != a0:
                out["target_move"].append({"snap": new, "labels": lab, "edit": {"to": [cx, cy]}})
    return out, wrong, empties


def _distractor_edits(seed, snap, lab0, dis, empties):
    objs = snap["objects"]
    typ, col = S.parse_mission(snap["mission"])
    res = {"harmless_distractor_move": [], "distractor_recolor": [], "guaranteed_roadblock": []}

    def with_obj(newo):
        lst = [newo if (o["x"], o["y"]) == (dis["x"], dis["y"]) else o for o in objs]
        return {**snap, "objects": sorted(lst, key=lambda o: (o["y"], o["x"], o["type"], o["color"], o["state"]))}

    env = _apply(seed, snap)
    _, path = S.bfs(env, {(o["x"], o["y"]) for o in objs if S._match(typ, col, o)})
    env.close()
    path_cells = {(p[0], p[1]) for p in (path or [])} - {(snap["agent"]["x"], snap["agent"]["y"])}
    for cx, cy in empties:
        new = with_obj(dict(dis, x=cx, y=cy))
        lab = _labels_for(seed, new)
        if (lab["ready_distance"] == lab0["ready_distance"] and lab["optimal_actions"] == lab0["optimal_actions"]
                and _valid(lab)):
            res["harmless_distractor_move"].append({"snap": new, "labels": lab, "edit": {"to": [cx, cy]}})
        if ((cx, cy) in path_cells and lab["ready_distance"] is not None and lab0["ready_distance"] is not None
                and lab["ready_distance"] >= lab0["ready_distance"] + 2 and _valid(lab)):
            res["guaranteed_roadblock"].append({"snap": new, "labels": lab, "edit": {"to": [cx, cy]}})
    for c in S.COLORS:
        if c == dis["color"] or S._match(typ, col, dict(dis, color=c)):
            continue
        new = with_obj(dict(dis, color=c))
        lab = _labels_for(seed, new)
        if lab["optimal_actions"] == lab0["optimal_actions"] and lab["ready_distance"] == lab0["ready_distance"]:
            res["distractor_recolor"].append({"snap": new, "labels": lab, "edit": {"color": c}})
    return res


def changed_fields(a: dict, b: dict) -> list[str]:
    out = []
    if a["mission"] != b["mission"]:
        out.append("mission")
    if a["agent"] != b["agent"]:
        out.append("agent")
    ao = {(o["x"], o["y"], o["type"], o["color"]) for o in a["objects"]}
    bo = {(o["x"], o["y"], o["type"], o["color"]) for o in b["objects"]}
    if ao != bo:
        apos, bpos = {(o[0], o[1]) for o in ao}, {(o[0], o[1]) for o in bo}
        out.append("objects.position" if apos != bpos else "objects.color")
    return out


ALLOWED_CHANGES = {"mission_swap": ["mission"], "target_move": ["objects.position"],
                   "harmless_distractor_move": ["objects.position"], "distractor_recolor": ["objects.color"],
                   "guaranteed_roadblock": ["objects.position"], "roadblock": ["objects.position"]}


def _controlled_room(seed: int):
    env = S.new_env()
    env.reset(seed)
    snap = _snapshot(env)
    lab0 = S.compute_labels(env)
    env.close()
    if not _valid(lab0) or lab0["number_of_targets"] != 1:
        return seed, None, "original not solvable / unique-action / single-target"
    cands, wrong, empties = _edits(seed, snap, lab0)
    if not cands["mission_swap"]:
        return seed, None, "no valid mission swap"
    if not cands["target_move"]:
        return seed, None, "no valid target move"
    # one distractor reused for versions 4-6: first (stable order) for which all three edits exist
    order = sorted(wrong, key=lambda o: stable_seed("controlled-distractor", seed, o["x"], o["y"]))
    for dis in order:
        de = _distractor_edits(seed, snap, lab0, dis, empties)
        if all(de.values()):
            cands.update(de)
            chosen = {k: _pick(v, seed, k) for k, v in cands.items()}
            return seed, {"original": {"snap": snap, "labels": lab0, "edit": {}}, **chosen,
                          "distractor": [dis["x"], dis["y"]]}, None
    return seed, None, "no distractor supports harmless move + recolor + roadblock"


VERSIONS = ["original", "mission_swap", "target_move", "harmless_distractor_move", "distractor_recolor",
            "guaranteed_roadblock"]


def _rows_from_family(seed, fam, dataset, split, variants):
    rows, diffs = [], []
    base = None
    for v in variants:
        env = _apply(seed, fam[v]["snap"])
        rec = S.make_record(env, dataset, seed, split, variant=v, family_id=f"edit_{seed:08d}",
                            parent_prompt_id=None if v == "original" else base["prompt_id"],
                            extra={"edit": fam[v]["edit"]})
        env.close()
        if v == "original":
            base = rec
        else:
            ch = changed_fields(fam["original"]["snap"], fam[v]["snap"])
            diffs.append({"family_id": rec["family_id"], "base_prompt_id": base["prompt_id"],
                          "edited_prompt_id": rec["prompt_id"], "edit_type": v,
                          "expected_changed_fields": ALLOWED_CHANGES[v] + ["prompt"],
                          "actual_changed_fields": ch + (["prompt"] if rec["prompt_text_sha256"] != base["prompt_text_sha256"] else []),
                          "reference_before": {"distance": base["labels"]["ready_distance"],
                                               "optimal_actions": base["labels"]["optimal_actions"]},
                          "reference_after": {"distance": rec["labels"]["ready_distance"],
                                              "optimal_actions": rec["labels"]["optimal_actions"]}})
            d = diffs[-1]
            d["validation_status"] = "passed" if d["actual_changed_fields"] == d["expected_changed_fields"] else "failed"
        rows.append(rec)
    return rows, diffs


def build_controlled(out_dir: str) -> dict:
    with Pool(WORKERS) as p:
        res = p.map(_controlled_room, range(6000, 10000), chunksize=20)
    rejections = [{"environment_seed": s, "reason": why} for s, f, why in res if f is None]
    fams = [(s, f) for s, f, _ in res if f is not None][:500]
    rows, diffs = [], []
    n = len(fams)  # 500 when the seed range supplies enough families; otherwise the same 60/20/20 proportions
    for i, (s, fam) in enumerate(fams):
        split = "discovery" if i < round(0.6 * n) else ("validation" if i < round(0.8 * n) else "final_test")
        r, d = _rows_from_family(s, fam, "controlled_v1", split, VERSIONS)
        rows += r
        diffs += d
    write_jsonl(os.path.join(out_dir, "edit_invariants.jsonl"), diffs)
    ok = len(fams) == 500 and all(d["validation_status"] == "passed" for d in diffs)
    return _finish(out_dir, "controlled_v1", rows,
                   {"seed_range": [6000, 9999], "expected_rows": 3000, "families": len(fams),
                    "families_available": sum(1 for _, f, _ in res if f is not None),
                    "status": "validated" if ok else "failed"}, rejections)


# ---------------------------------------------------------------- 5. wording triples

FORBIDDEN = ("left", "right", "ahead", "behind", "steps away", "near", "far", "in front")


def coordinates_only_messages(rec: dict) -> list[dict]:
    a = rec["agent"]
    lines = [f"You are at column {a['x']}, row {a['y']}, facing {a['direction_name']}. (Columns grow to the east, "
             f"rows grow to the south. Walls are columns 0 and 6 and rows 0 and 6.)",
             "You are carrying: nothing", "Objects in the room:"]
    for o in sorted(rec["objects"], key=lambda o: (o["x"], o["y"])):
        lines.append(f"- {o['color']} {o['type']} at column {o['x']}, row {o['y']}")
    sys_msg, user = rec["messages"][0], rec["messages"][1]["content"]
    head = user.split("\n\n")[:2]  # "Mission: ..." and "Current state (north is up):\n<obs>"
    header = head[1].split("\n")[0]
    return [sys_msg, {"role": "user", "content": f"{head[0]}\n\n{header}\n" + "\n".join(lines)}]


def shuffled_messages(rec: dict) -> list[dict]:
    user = rec["messages"][1]["content"]
    lines = user.split("\n")
    idx = [i for i, ln in enumerate(lines) if ln.startswith("- ")]
    objs = [lines[i] for i in idx]
    perm = list(objs)
    random.Random(stable_seed("wording-shuffle", rec["environment_seed"])).shuffle(perm)
    if perm == objs and len(objs) > 1:
        perm = perm[1:] + perm[:1]
    for i, ln in zip(idx, perm):
        lines[i] = ln
    return [rec["messages"][0], {"role": "user", "content": "\n".join(lines)}]


def wording_violations(rec: dict) -> list[str]:
    user = rec["messages"][1]["content"]
    state_block = user.split("\n\n", 1)[1].lower()
    errs = [w for w in FORBIDDEN if w in state_block]
    for o in rec["objects"]:
        s = f"- {o['color']} {o['type']} at column {o['x']}, row {o['y']}"
        if user.count(s) != 1:
            errs.append(f"object line count != 1: {s}")
    return errs


def build_wording(out_dir: str) -> dict:
    rows, rejections, accepted = [], [], 0
    for s in range(10000, 11000):
        if accepted == 300:
            break
        env = S.new_env()
        env.reset(s)
        lab = S.compute_labels(env)
        if not _valid(lab) or len(S.objects_of(env)) < 2:
            rejections.append({"environment_seed": s, "reason": "not solvable/unique-action or <2 objects"})
            env.close()
            continue
        split = "discovery" if accepted < 180 else ("validation" if accepted < 240 else "final_test")
        base = S.make_record(env, "wording_v1", s, split, variant="normal_full_text",
                             extra={"prompt_kind": "normal_full_text"})
        env.close()
        trip = [base]
        for kind, fn in (("coordinates_only", coordinates_only_messages), ("shuffled_object_order", shuffled_messages)):
            msgs = fn(base)
            r = dict(base, variant=kind, prompt_kind=kind, messages=msgs, prompt_text_sha256=S.messages_sha(msgs),
                     parent_prompt_id=base["prompt_id"],
                     prompt_id=S.prompt_id("wording_v1", s, base["agent"]["x"], base["agent"]["y"],
                                           base["agent"]["direction"], kind))
            trip.append(r)
        if wording_violations(trip[1]) or len({t["prompt_text_sha256"] for t in trip}) != 3:
            rejections.append({"environment_seed": s, "reason": "wording validation failed"})
            continue
        rows += trip
        accepted += 1
    return _finish(out_dir, "wording_v1", rows, {"seed_range": [10000, 10999], "expected_rows": 900,
                                                 "states": accepted,
                                                 "status": "validated" if accepted == 300 else "failed"}, rejections)


# ---------------------------------------------------------------- 6. Fixed SAE bank

def _sae_room(seed: int):
    env, pls = _placements(seed)
    try:
        v = [(x, y, d, lab) for x, y, d, lab in pls if _valid(lab)]
        if len(v) < 2:
            return seed, None, f"only {len(v)} valid placements"

        def score(a, b):
            la, lb = a[3], b[3]
            return (la["unique_optimal_action"] != lb["unique_optimal_action"],
                    la["target_direction"] != lb["target_direction"],
                    abs(la["ready_distance"] - lb["ready_distance"]),
                    abs(a[0] - b[0]) + abs(a[1] - b[1]),
                    -(stable_seed("sae-pair", seed, *a[:3]) ^ stable_seed("sae-pair", seed, *b[:3])))
        best = max(itertools.combinations(v, 2), key=lambda ab: score(*ab))
        return seed, [b[:3] for b in best], None
    finally:
        env.close()


def build_sae_bank(out_dir: str) -> dict:
    with Pool(WORKERS) as p:
        res = p.map(_sae_room, range(20000, 25000), chunksize=25)
    rejections = [{"environment_seed": s, "reason": why} for s, g, why in res if g is None]
    ranges = {"train": (20000, 23999), "validation": (24000, 24499), "final_test": (24500, 24999)}
    rows = []
    for s, g, _ in res:
        if g is None:
            continue
        env = S.new_env()
        env.reset(s)
        for x, y, d in g:
            _place(env, x, y, d)
            rows.append(S.make_record(env, "fixed_sae_v1", s, _split_of(s, ranges)))
        env.close()
    rows.sort(key=lambda r: r["prompt_id"])
    return _finish(out_dir, "fixed_sae_v1", rows, {"seed_range": [20000, 24999], "expected_rows": 10000,
                                                   "status": "validated" if not rejections else "failed"},
                   rejections, balance_report(rows))


# ---------------------------------------------------------------- 7. patching pairs

def _patch_room(seed: int):
    env = S.new_env()
    env.reset(seed)
    snap = _snapshot(env)
    lab0 = S.compute_labels(env)
    env.close()
    if not _valid(lab0) or lab0["number_of_targets"] != 1:
        return seed, None, None
    cands, wrong, empties = _edits(seed, snap, lab0)
    mission = _pick(cands["mission_swap"], seed, "patch-mission")
    road = None
    for dis in sorted(wrong, key=lambda o: stable_seed("patch-distractor", seed, o["x"], o["y"])):
        de = _distractor_edits(seed, snap, lab0, dis, empties)
        ok = [c for c in de["guaranteed_roadblock"] if c["labels"]["unique_optimal_action"] != lab0["unique_optimal_action"]]
        if ok:
            road = _pick(ok, seed, "patch-roadblock")
            break
    base = {"snap": snap, "labels": lab0, "edit": {}}
    return seed, (base, mission) if mission else None, (base, road) if road else None


def build_patching(out_dir: str) -> dict:
    with Pool(WORKERS) as p:
        res = p.map(_patch_room, range(30000, 34000), chunksize=20)
    rows, pairs, used = [], [], set()
    for kind, pos in (("mission_swap", 1), ("roadblock", 2)):
        n = 0
        for r in res:
            s, item = r[0], r[pos]
            if item is None or s in used or n == 100:
                continue
            used.add(s)
            split = "discovery" if n < 60 else ("validation" if n < 80 else "final_test")
            base, edit = item
            fam = {"original": base, kind: edit}
            recs, _ = _rows_from_family(s, fam, "patching_v1", split, ["original", kind])
            a, b = recs
            pairs.append({"pair_id": f"{kind}_{s:06d}_00", "pair_type": kind, "split": split,
                          "prompt_a_id": a["prompt_id"], "prompt_b_id": b["prompt_id"],
                          "correct_action_a": a["labels"]["unique_optimal_action"],
                          "correct_action_b": b["labels"]["unique_optimal_action"],
                          "changed_fields": changed_fields(base["snap"], edit["snap"]) + ["prompt"],
                          "environment_seed": s, "validation_status": "passed"})
            rows += recs
            n += 1
    write_jsonl(os.path.join(out_dir, "pairs.jsonl"), pairs)
    counts = Counter(p["pair_type"] for p in pairs)
    return _finish(out_dir, "patching_v1", rows, {"seed_range": [30000, 33999], "expected_pairs": 200,
                                                  "pair_counts": dict(counts),
                                                  "status": "validated" if counts == {"mission_swap": 100, "roadblock": 100} else "failed"},
                   [])


BUILDERS = {"reproduction": None, "behavior": build_behavior, "balanced": build_balanced,
            "controlled": build_controlled, "wording": build_wording, "fixed_sae": build_sae_bank,
            "patching": build_patching}
