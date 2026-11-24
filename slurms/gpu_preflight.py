"""Inside a Slurm job, before loading any model: check that we got exactly the GPU we asked for, and
that it is empty. Exits non-zero (the job stops) otherwise.

    python slurms/gpu_preflight.py --gpus 1 --min-gb 69

Checks:
  * CUDA_VISIBLE_DEVICES is set (Slurm assigned us a device; we never touch unassigned GPUs)
  * torch sees exactly --gpus CUDA devices
  * each has at least --min-gb of memory (we did not land on a smaller slice than requested)
  * almost all of each is free (nothing else, e.g. a leftover process, is already using it)
"""

import argparse
import os
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--min-gb", type=float, default=0)
    p.add_argument("--min-free-frac", type=float, default=0.9)
    a = p.parse_args()

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not cvd:
        sys.exit("preflight: CUDA_VISIBLE_DEVICES is not set; refusing to run outside a Slurm GPU allocation")
    import torch

    n = torch.cuda.device_count()
    if n != a.gpus:
        sys.exit(f"preflight: expected exactly {a.gpus} visible CUDA device(s), got {n} (CUDA_VISIBLE_DEVICES={cvd})")
    gb = 1024 ** 3
    for i in range(n):
        free, total = torch.cuda.mem_get_info(i)
        name = torch.cuda.get_device_name(i)
        print(f"preflight: device {i}: {name}, {total / gb:.1f} GB total, {free / gb:.1f} GB free, "
              f"CUDA_VISIBLE_DEVICES={cvd}, capability {torch.cuda.get_device_capability(i)}")
        if total / gb < a.min_gb:
            sys.exit(f"preflight: device {i} has {total / gb:.1f} GB, expected >= {a.min_gb} GB")
        if free / total < a.min_free_frac:
            sys.exit(f"preflight: only {free / total:.0%} of device {i} is free; something else is using it")
    print("preflight: ok")


if __name__ == "__main__":
    main()
