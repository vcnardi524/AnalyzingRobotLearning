"""Extract last-prompt-token hidden states for an arbitrary list of checkpoints (GPU).

    python -m analysis.extract_all --manifest m.json --out results/probing/<tag>

manifest: {"<model name>": "<adapter checkpoint dir>", ...}. Missing checkpoints are skipped with a
warning (the overnight pipeline writes manifests before the runs exist). The probe states are the SAME
as every other probing dir (copied from results/probing/initial/states.jsonl), so all hidden states are
comparable; base.npy is linked from there too.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import numpy as np

from analysis import probe_data

REF = "results/probing/initial"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--batch-size", type=int, default=16)
    a = p.parse_args(argv)
    t0 = time.time()
    os.makedirs(os.path.join(a.out, "hidden"), exist_ok=True)
    shutil.copy(os.path.join(REF, "states.jsonl"), os.path.join(a.out, "states.jsonl"))
    base_link = os.path.join(a.out, "hidden", "base.npy")
    if not os.path.exists(base_link):
        os.symlink(os.path.abspath(os.path.join(REF, "hidden", "base.npy")), base_link)
    manifest = json.load(open(a.manifest))
    present = {n: d for n, d in manifest.items() if os.path.exists(os.path.join(d, "adapter_model.safetensors"))}
    for n in sorted(set(manifest) - set(present)):
        print(f"WARNING: skipping {n}: no adapter at {manifest[n]}", flush=True)
    todo = {n: d for n, d in present.items() if not os.path.exists(os.path.join(a.out, "hidden", f"{n}.npy"))}
    states = probe_data.load(os.path.join(a.out, "states.jsonl"))
    print(f"{len(states)} states; extracting {len(todo)} models ({len(present) - len(todo)} already done)", flush=True)
    if todo:
        from analysis.extract import last_token_states, load_base, with_adapters

        model, tok, _ = load_base(a.model)
        pm = with_adapters(model, todo)
        for n in todo:
            pm.set_adapter(n)
            np.save(os.path.join(a.out, "hidden", f"{n}.npy"), last_token_states(pm, tok, states, a.batch_size))
            print(f"extracted {n} ({time.time() - t0:.0f}s)", flush=True)
    json.dump({"manifest": manifest, "extracted": sorted(present)}, open(os.path.join(a.out, "extract.json"), "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
