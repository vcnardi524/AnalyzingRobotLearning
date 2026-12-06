"""Optionally overlap the independent coefficient stage with primary training."""
import argparse
from pathlib import Path

from .full_learning import OUTPUT, atomic_json, build_jobs, execute


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    _,extras,_ = build_jobs()
    timings = execute(extras,args.output,args.workers)
    atomic_json(args.output/"overlapped_coefficients_timing.json",dict(
        workers=args.workers,mode="overlap with primary stage",**timings))
