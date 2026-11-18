#!/usr/bin/env bash
# Launch GRPO training (configs/grpo/<name>.json) as ONE Slurm job on ONE typed GPU.
#
#   ./train.sh <name>                          submit -> results/grpo/<name>/
#   ./train.sh <name> --tag v2                 -> results/grpo/<name>_v2/ (results are never overwritten)
#   ./train.sh <name> --after 12345            start when job 12345 has ENDED (any outcome): runs back to back
#   ./train.sh <name> --dry-run                validate + show the sbatch command; submit nothing
#   ./train.sh --resume results/grpo/<name>    continue a run that stopped (time budget, crash)
#   ./train.sh --list                          list GRPO configs
#
# Safety checks before anything is submitted:
#   * config validated (unknown keys / wrong types / unsafe Slurm settings are errors)
#   * typed GPU required, exactly 1 GPU, no --mem (styx), finite --time
#   * sbatch --test-only must accept the exact request (nothing is queued if it does not)
#   * model weights must already be in the local HF cache (jobs run offline)
#   * the results directory must not exist (except for --resume)
# Inside the job: gpu_preflight.py checks we got exactly one empty GPU of the requested size, and
# thread pools are capped to the requested CPUs.
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONF_DIR=configs/grpo
RESULTS_ROOT=${RESULTS_ROOT:-results/grpo}
TEMPLATE=slurms/_train.slurm
RUN_LOG=configs/runs.tsv
VENV_PATH=${VENV_PATH:-.venv}
TRACKED=(environments policy evaluation runner training configs slurms train.sh run.sh requirements.txt)

usage() { sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \?//'; exit 1; }

dry_run=0; after=""; tag=""; resume=""; args=()
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) dry_run=1; shift ;;
        --after)   after="$2"; shift 2 ;;
        --tag)     tag="$2"; shift 2 ;;
        --resume)  resume="${2%/}"; shift 2 ;;
        --list)    for f in "$CONF_DIR"/*.json; do printf '  %-28s %s\n' "$(basename "$f" .json)" \
                       "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("description","")[:90])' "$f")"; done; exit 0 ;;
        -h|--help) usage ;;
        -*)        echo "unknown flag: $1" >&2; usage ;;
        *)         args+=("$1"); shift ;;
    esac
done

if [ -n "$resume" ]; then
    [ ${#args[@]} -eq 0 ] || usage
    [ -f "$resume/config_file.json" ] || { echo "$resume is not a training run directory" >&2; exit 1; }
    [ -f "$resume/DONE" ] && { echo "$resume already finished" >&2; exit 1; }
    conf=$resume/config_file.json
    run_dir=$resume
    name=$(basename "$resume")
else
    [ ${#args[@]} -eq 1 ] || usage
    name=${args[0]}${tag:+_$tag}
    conf=$CONF_DIR/${args[0]}.json
    [ -f "$conf" ] || { echo "no GRPO config $conf" >&2; exit 1; }
    run_dir=$RESULTS_ROOT/$name
    if [ -e "$run_dir" ] && [ "$dry_run" -eq 0 ]; then
        echo "$run_dir already exists; use --tag for a new run or --resume to continue it" >&2; exit 1
    fi
fi

# 1. validate the config and the Slurm request (exits with the list of problems)
eval "$(python3 -I slurms/resolve_train.py "$conf")"
res=(--partition="$PARTITION" --gres="gpu:$GPU_TYPE:1" --cpus-per-task="$CPUS" --time="$TIME")

# 2. weights must be cached: the job runs with HF_HUB_OFFLINE=1
if ! "$VENV_PATH/bin/python" -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_files_only=True)" "$MODEL" > /dev/null 2>&1; then
    echo "$MODEL is not in the local HF cache; download it first (see README)" >&2; exit 1
fi

# 3. Slurm must accept exactly this request (validated, not queued)
check=$(sbatch --test-only "${res[@]}" --wrap=true 2>&1) || {
    echo "sbatch --test-only rejected ${res[*]}:" >&2; echo "$check" >&2; exit 1; }

if [ -n "$resume" ]; then
    train_args="--resume $(cd "$run_dir" && pwd) --time-budget-h $TIME_BUDGET_H"
else
    train_args="--config $conf --run-dir $(pwd)/$run_dir --time-budget-h $TIME_BUDGET_H"
fi
job_name="grpo:$name"
sb=(--parsable --job-name="$job_name" "${res[@]}" --output="$run_dir/slurm-%j.out" --export=ALL)
[ -n "$after" ] && sb+=(--dependency="afterany:$after")

echo "experiment: $name -- $DESCRIPTION"
echo "  model $MODEL | shaping $SHAPING | $ITERATIONS iterations | stops resumably after ${TIME_BUDGET_H} h"
echo "  slurm test: $check"
echo "  sbatch ${sb[*]} $TEMPLATE"
echo "  job runs: python -m training.train $train_args"
[ "$dry_run" -eq 1 ] && { echo "(dry run: nothing submitted)"; exit 0; }

mkdir -p "$run_dir"
git_sha=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
git_dirty=$(git status --porcelain -- "${TRACKED[@]}" 2>/dev/null | grep -c . || true)
{
    echo "submitted: $(date -Is) from $(hostname)${resume:+ (resume)}"
    echo "AnalyzingRobotLearning: $git_sha, uncommitted files in ${TRACKED[*]}: $git_dirty"
    git status --porcelain -- "${TRACKED[@]}" 2>/dev/null | sed 's/^/  /'
} >> "$run_dir/git.txt"

export RUN_DIR="$(cd "$run_dir" && pwd)" TRAIN_ARGS="$train_args" VENV_PATH MIN_GPU_GB
job_id=$(sbatch "${sb[@]}" "$TEMPLATE")
[ -f "$RUN_LOG" ] || printf 'when\tjob_id\texperiment\trun\tgit_sha\tuncommitted_files\tresults\n' > "$RUN_LOG"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$job_id" "grpo" "$name" "$git_sha" "$git_dirty" "$run_dir" >> "$RUN_LOG"
echo "$job_id  $job_name  -> $run_dir/slurm-$job_id.out"
