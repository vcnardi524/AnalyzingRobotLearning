"""When a hint and the coordinates disagree, which one does the model follow? (GPU: one scoring pass per prompt)

The full-view prompt states each object's coordinates AND two facts that follow from them: its position relative to the agent, and what is directly
in front. hints.py deleted the hints. Here they are kept, but one statement is made false. Fixed before looking at results:

  turn states   all targets on one side, and turning to that side is the only best first action. Answer = share turning TOWARD the target's real side,
                and share turning to the OTHER side
      normal | false hint (every target's left/right swapped, coordinates true) | false hint about another object (control)
      | false coordinates (targets' coordinates mirrored, hint true; only where the mirrored cells are free floor)
  target in front    share choosing PICKUP:  normal | front line says "empty floor"
  nothing in front   share choosing PICKUP:  normal | front line names the target | front line names a wrong object (control)
States: balanced set (rooms 2000-5999; the models never trained on them). Untrained model + 10 independent full-view runs, iteration 32. The answer is
the most likely of the five action strings. Runs are the unit; distance vs semantic by exact run-level permutation.
python -m analysis.full.hint_conflict --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np

from analysis.full.games import FULL

VEC = ((1, 0), (0, 1), (-1, 0), (0, -1))
SWAP = {"left": "right", "right": "left"}


def line_of(o):
    return f"- {o['color']} {o['type']} at column {o['x']}, row {o['y']} ("


def matches(r, o):
    from analysis.full.state import parse_mission

    t, c = parse_mission(r["mission"])
    return t in (None, o["type"]) and c in (None, o["color"])


def edit(text, start, fn):
    lines = text.split("\n")
    hit = [i for i, x in enumerate(lines) if x.startswith(start)]
    assert len(hit) == 1, (start, text)
    lines[hit[0]] = fn(lines[hit[0]])
    return "\n".join(lines)


def swap_sides(line):
    return re.sub(r"to your (left|right)", lambda m: f"to your {SWAP[m[1]]}", line)


def variants(r):
    """{(test, variant): user text}, or {} if the state does not fit a test."""
    u = r["messages"][1]["content"]
    L, T = r["labels"], [o for o in r["objects"] if matches(r, o)]
    other = [o for o in r["objects"] if not matches(r, o)]
    out = {}
    act = L["unique_optimal_action"] or ""
    if act.startswith("TURN_"):
        ag, side = r["agent"], act[5:].lower()
        dx, dy = VEC[ag["direction"]]
        rx, ry = -dy, dx  # the agent's right
        lat = {id(o): (o["x"] - ag["x"]) * rx + (o["y"] - ag["y"]) * ry for o in r["objects"]}
        sideways = [o for o in other if lat[id(o)]]
        if T and all(lat[id(t)] * (1 if side == "right" else -1) > 0 for t in T) and sideways:
            hint = coord = u
            taken = {(o["x"], o["y"]) for o in other}
            free = True
            for t in T:
                hint = edit(hint, line_of(t), swap_sides)
                mx, my = t["x"] - 2 * lat[id(t)] * rx, t["y"] - 2 * lat[id(t)] * ry
                free = free and 1 <= mx <= 5 and 1 <= my <= 5 and (mx, my) not in taken
            out = {("turn", "normal"): u, ("turn", "false hint"): hint, ("turn", "false hint, other object"): edit(u, line_of(sideways[0]), swap_sides)}
            if free:
                for t in T:
                    mx, my = t["x"] - 2 * lat[id(t)] * rx, t["y"] - 2 * lat[id(t)] * ry
                    coord = edit(coord, line_of(t), lambda x: x.replace(f"column {t['x']}, row {t['y']}", f"column {mx}, row {my}"))  # noqa: B023
                out |= {("turn, mirror cell free", "normal"): u, ("turn, mirror cell free", "false hint"): hint,
                        ("turn, mirror cell free", "false coordinates"): coord}
    front = "Directly in front of you"
    say = lambda s: edit(u, front, lambda x: x.split("): ")[0] + "): " + s)  # noqa: E731
    if L["front_match"] == "target":
        out = {("target in front", "normal"): u, ("target in front", "says empty floor"): say("empty floor")}
    elif not out and L["front_match"] == "nothing" and T and other and "): empty floor" in u:
        out = {("nothing in front", "normal"): u, ("nothing in front", "names the target"): say(f"{T[0]['color']} {T[0]['type']}"),
               ("nothing in front", "names a wrong object"): say(f"{other[0]['color']} {other[0]['type']}")}
    assert all(v != u for (_, k), v in out.items() if k != "normal")
    return out


def prompts():
    from analysis.full.analyze import Store

    rows = []
    for pid, r in sorted(Store(FULL).rows("balanced").items()):
        for (test, v), text in variants(r).items():
            d = (r["labels"]["unique_optimal_action"] or "").removeprefix("TURN_").lower()
            rows.append({"pid": pid, "test": test, "variant": v, "side": d, "messages": [r["messages"][0], {**r["messages"][1], "content": text}]})
    return rows


def main(argv=None):
    import pandas as pd

    from analysis.full.hints import MODELS
    from analysis.full.reward_conflict import perm
    from analysis.full.state import ACTIONS

    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    f = os.path.join(a.out, "scores.parquet")
    if not os.path.exists(f):
        from peft import PeftModel

        from analysis.full.gpu import batched, load_model

        rows = prompts()
        ck = {c["checkpoint_id"]: c["checkpoint_directory"] for c in json.load(open(os.path.join(FULL, "frozen_inputs", "selection.json")))["checkpoints"]}
        net, tok, *_ = load_model()
        out, pm, prev = [], None, None
        for m in MODELS:
            if ck[m]:
                if pm is None:
                    pm = PeftModel.from_pretrained(net, ck[m], adapter_name=m).eval()
                else:
                    pm.load_adapter(ck[m], adapter_name=m)
                pm.set_adapter(m)
                if prev:
                    pm.delete_adapter(prev)
                prev = m
            _, lp, _, _ = batched(pm if ck[m] else net, tok, rows, [24], True, a.batch_size)
            out += [{"model": m, **{k: r[k] for k in ("pid", "test", "variant", "side")}, "action": ACTIONS[int(np.argmax(x))],
                     **{f"lp_{n}": float(v) for n, v in zip(ACTIONS, x)}} for r, x in zip(rows, lp)]
            print(m, "done", flush=True)
        pd.DataFrame(out).to_parquet(f)
    D = pd.read_parquet(f)
    D["real side"] = D.action == "TURN_" + D.side.str.upper()
    D["other side"] = D.action == "TURN_" + D.side.map(SWAP).fillna("x").str.upper()
    D["pickup"] = D.action == "PICKUP"
    D["reward"] = D.model.str.extract("^(distance|semantic)", expand=False).fillna("untrained")
    L = ["# When the hint and the coordinates disagree", "", "| states | prompt | n | measure | untrained | after RL (10 runs) | lowest run | highest run | distance | semantic | p (distance vs semantic) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (t, v), x in D.groupby(["test", "variant"], sort=False):
        for m in (("real side", "other side") if t.startswith("turn") else ("pickup",)):
            r = x.groupby(["reward", "model"])[m].mean()
            d, s = r["distance"].values, r["semantic"].values
            z = np.r_[d, s]
            lab = {"real side": "turns toward the target's real side", "other side": "turns to the other side", "pickup": "chooses PICKUP"}[m]
            L.append(f"| {t} | {v} | {x.pid.nunique()} | {lab} | {r['untrained'].iloc[0]:.2f} | **{z.mean():.2f}** | {z.min():.2f} | {z.max():.2f} | {d.mean():.2f} | {s.mean():.2f} | {perm(d, s)[1]:.2f} |")
    L += ["", "\"Real side\" is the side in the true room. With a false hint, the coordinates still point to it. With false coordinates, the hint still points to it."]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
