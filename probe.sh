#!/usr/bin/env bash
# Representation probing of the GRPO checkpoints (analysis/run.py) as ONE Slurm job on ONE typed GPU.
#
#   ./probe.sh <tag> [--iterations 4,12,32,80] [--seeds 0-249] [--gpu h200-3g.71gb] [--time 1:30:00] [--dry-run]
#
# Output: results/probing/<tag>/ (never overwritten). Same safety checks as train.sh: typed GPU,
# no --mem, finite --time, sbatch --test-only first, model must be cached, GPU preflight in the job,
# thread pools capped, node-local caches, offline.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

iterations=4,12,32,80; seeds=0-249; gpu=h200-3g.71gb; time=1:30:00; dry=0; tag=""
while [ $# -gt 0 ]; do
    case "$1" in
        --iterations) iterations="$2"; shift 2 ;;
        --seeds)      seeds="$2"; shift 2 ;;
        --gpu)        gpu="$2"; shift 2 ;;
        --time)       time="$2"; shift 2 ;;
        --dry-run)    dry=1; shift ;;
        -h|--help)    sed -n '2,8p' "$0" | sed 's/^# \?//'; exit 0 ;;
        -*)           echo "unknown flag $1" >&2; exit 1 ;;
        *)            tag="$1"; shift ;;
    esac
done
[ -n "$tag" ] || { echo "usage: ./probe.sh <tag> [options]" >&2; exit 1; }
out=results/probing/$tag
[ -e "$out" ] && [ "$dry" -eq 0 ] && { echo "$out exists; pick a new tag (results are never overwritten)" >&2; exit 1; }
min_gb=$(python3 -c "import re,sys; m=re.search(r'(\d+)gb', sys.argv[1]); print(int(int(m.group(1))*0.9) if m else 125)" "$gpu")
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct', local_files_only=True)" >/dev/null 2>&1 \
    || { echo "Qwen/Qwen2.5-7B-Instruct is not cached" >&2; exit 1; }
for run in distance semantic; do
    for it in ${iterations//,/ }; do
        f=results/grpo/pickupdist_7b_$run/checkpoints/iter_$(printf %04d "$it")/adapter_model.safetensors
        [ -f "$f" ] || { echo "missing checkpoint $f" >&2; exit 1; }
    done
done
res=(--partition=styx --gres="gpu:$gpu:1" --cpus-per-task=8 --time="$time")
check=$(sbatch --test-only "${res[@]}" --wrap=true 2>&1) || { echo "sbatch --test-only rejected ${res[*]}: $check" >&2; exit 1; }
args="--out $(pwd)/$out --iterations $iterations --seeds $seeds"
echo "probing -> $out | iterations $iterations | seeds $seeds | ${res[*]}"
echo "slurm test: $check"
[ "$dry" -eq 1 ] && { echo "(dry run: nothing submitted)"; exit 0; }
mkdir -p "$out"
{ echo "submitted $(date -Is)"; echo "git: $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | grep -c . || true)"; } > "$out/git.txt"
export PROBE_ARGS="$args" MIN_GPU_GB="$min_gb"
job=$(sbatch --parsable --job-name="probe:$tag" "${res[@]}" --output="$out/slurm-%j.out" --export=ALL slurms/_probe.slurm)
echo "$job  probe:$tag  -> $out/slurm-$job.out"
