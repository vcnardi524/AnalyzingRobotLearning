"""What each prompt hint is used FOR: replay the hint-ablation games -> findings.json / findings.md

python -m analysis.full.hint_findings --run results/hint_ablation_<date>/hints_full
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from analysis.full.game_findings import ci, perm
from analysis.full.ids import write_json


def one(path):
    import analysis.full.state as S

    m, v = os.path.basename(path).replace(".jsonl.gz", "").rsplit("__", 1)
    out = []
    for line in gzip.open(path, "rt"):
        e = json.loads(line)
        env = S.new_env()
        env.reset(e["meta"]["env_seed"])
        opt = S.compute_labels(env)["optimal_actions"]
        faced, at_target, picked, pushes = False, 0, 0, 0
        for s in e["steps"]:
            f = env._front_obj()
            here = f is not None and env.match(f) == "full"
            faced |= here
            at_target += here
            picked += here and s["action_name"] == "PICKUP"
            pushes += here and s["action_name"] == "MOVE_FORWARD"
            if s["action_id"] is not None:
                env.step(s["action_id"])
        env.close()
        out.append({"model": m, "variant": v, "room": e["meta"]["env_seed"], "success": bool(e["summary"]["success"]),
                    "first_optimal": e["steps"][0]["action_name"] in opt, "reached_target": faced, "steps_facing_target": at_target,
                    "pickup_when_facing": picked, "forward_when_facing": pushes})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.full.hint_findings")
    p.add_argument("--run", required=True)
    a = p.parse_args(argv)
    with Pool(22) as pool:
        d = pd.DataFrame([r for rs in pool.map(one, sorted(glob.glob(os.path.join(a.run, "games", "*.jsonl.gz")))) for r in rs])
    L = ["| prompt | model | first action optimal | reaches the target | when facing the target: PICKUP / MOVE_FORWARD | success |", "|---|---|---|---|---|---|"]
    res = {}
    for v in ("normal", "no_offsets", "no_front", "coords_only"):
        for who, x in (("untrained", d[(d.variant == v) & (d.model == "base")]), ("after RL", d[(d.variant == v) & (d.model != "base")])):
            g = x.groupby("model")
            q = {k: ci(g[k].mean().values) for k in ("first_optimal", "reached_target", "success")}
            n = x.steps_facing_target.sum()
            q["pickup_when_facing"], q["forward_when_facing"], q["steps_facing_target"] = (float(x.pickup_when_facing.sum() / max(n, 1)),
                                                                                          float(x.forward_when_facing.sum() / max(n, 1)), int(n))
            first = x[x.reached_target]
            q["success_given_reached"] = float(first.success.mean()) if len(first) else None
            if who == "after RL":
                q["distance_minus_semantic_success"], q["p"] = perm(g.success.mean().to_dict())
            res[f"{v}|{who}"] = q
            L.append(f"| {v} | {who} | {q['first_optimal'][0]:.2f} | {q['reached_target'][0]:.2f} | {q['pickup_when_facing']:.2f} / {q['forward_when_facing']:.2f} "
                     f"(n={n}) | {q['success'][0]:.3f} |")
    write_json(os.path.join(a.run, "findings.json"), res)
    open(os.path.join(a.run, "findings.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
