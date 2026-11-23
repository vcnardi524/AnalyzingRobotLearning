#!/usr/bin/env bash
# Representation probing of the GRPO checkpoints (analysis/run.py) as ONE Slurm job on ONE typed GPU.
#
#   ./probe.sh <tag> [--iterations 4,12,32,80] [--seeds 0-249] [--run-suffix _seed1] [--gpu h200-3g.71gb] [--time 1:30:00] [--dry-run]
#   ./probe.sh <tag> --run-suffix _seed2 --iterations auto --after <jobid>   queue behind training (checkpoints
#                                                             are then checked inside the job, not at submit time)
#   ./probe.sh --reprobe results/probing/<tag> [--name v2]   re-probe saved hidden states (analysis/reprobe.py:
#                                                             harder concepts + bootstrap tests; small GPU, no model)
#
# Output: results/probing/<tag>/ (never overwritten). Same safety checks as train.sh: typed GPU,
# no --mem, finite --time, sbatch --test-only first, model must be cached, GPU preflight in the job,
# thread pools capped, node-local caches, offline.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

iterations=4,12,32,80; seeds=0-249; gpu=""; time=1:30:00; dry=0; tag=""; reprobe=""; name=v2; suffix=""; after=""
while [ $# -gt 0 ]; do
    case "$1" in
        --iterations) iterations="$2"; shift 2 ;;
        --seeds)      seeds="$2"; shift 2 ;;
        --gpu)        gpu="$2"; shift 2 ;;
        --time)       time="$2"; shift 2 ;;
        --dry-run)    dry=1; shift ;;
        --reprobe)    reprobe="${2%/}"; shift 2 ;;
        --name)       name="$2"; shift 2 ;;
        --run-suffix) suffix="$2"; shift 2 ;;
        --after)      after="$2"; shift 2 ;;
        -h|--help)    sed -n '2,8p' "$0" | sed 's/^# \?//'; exit 0 ;;
        -*)           echo "unknown flag $1" >&2; exit 1 ;;
        *)            tag="$1"; shift ;;
    esac
done
if [ -n "$reprobe" ]; then
    [ -f "$reprobe/states.jsonl" ] && [ -d "$reprobe/hidden" ] || { echo "$reprobe has no states.jsonl + hidden/" >&2; exit 1; }
    [ -e "$reprobe/results_$name.json" ] && { echo "$reprobe/results_$name.json exists; use --name" >&2; exit 1; }
    gpu=${gpu:-h200-1g.35gb}; time=1:00:00; out=$reprobe; tag="reprobe_$(basename "$reprobe")_$name"
    module=analysis.reprobe; args="--dir $(cd "$reprobe" && pwd) --name $name"
else
    [ -n "$tag" ] || { echo "usage: ./probe.sh <tag> [options]" >&2; exit 1; }
    gpu=${gpu:-h200-3g.71gb}; out=results/probing/$tag; module=analysis.run
    [ -e "$out" ] && [ "$dry" -eq 0 ] && { echo "$out exists; pick a new tag (results are never overwritten)" >&2; exit 1; }
fi
min_gb=$(python3 -c "import re,sys; m=re.search(r'(\d+)gb', sys.argv[1]); print(int(int(m.group(1))*0.9) if m else 125)" "$gpu")
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct', local_files_only=True)" >/dev/null 2>&1 \
    || { echo "Qwen/Qwen2.5-7B-Instruct is not cached" >&2; exit 1; }
[ -n "$reprobe" ] || [ -n "$after" ] || [ "$iterations" = auto ] || for run in distance semantic; do
    for it in ${iterations//,/ }; do
        f=results/grpo/pickupdist_7b_$run$suffix/checkpoints/iter_$(printf %04d "$it")/adapter_model.safetensors
        [ -f "$f" ] || { echo "missing checkpoint $f" >&2; exit 1; }
    done
done
res=(--partition=styx --gres="gpu:$gpu:1" --cpus-per-task=8 --time="$time")
check=$(sbatch --test-only "${res[@]}" --wrap=true 2>&1) || { echo "sbatch --test-only rejected ${res[*]}: $check" >&2; exit 1; }
[ -n "$reprobe" ] || args="--out $(pwd)/$out --iterations $iterations --seeds $seeds${suffix:+ --run-suffix $suffix} --with-reprobe"
echo "$module $args | ${res[*]}"
echo "slurm test: $check"
[ "$dry" -eq 1 ] && { echo "(dry run: nothing submitted)"; exit 0; }
mkdir -p "$out"
{ echo "submitted $(date -Is) ($module $args)"; echo "git: $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | grep -c . || true)"; } >> "$out/git.txt"
export PROBE_ARGS="$args" PROBE_MODULE="$module" MIN_GPU_GB="$min_gb"
dep=(); [ -n "$after" ] && dep=(--dependency="afterany:$after")
job=$(sbatch --parsable --job-name="probe:$tag" "${res[@]}" "${dep[@]}" --output="$out/slurm-%j.out" --export=ALL slurms/_probe.slurm)
echo "$job  probe:$tag  -> $out/slurm-$job.out"
