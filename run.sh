#!/usr/bin/env bash
# One entry point for every experiment: evaluation, GRPO training and probing. Each experiment is
# experiments/<name>.json, or experiments/<folder>/<name>.json (e.g. experiments/tests/ for smoke
# tests, pilots and checks; found by name alone, its results go to results/<folder>/<name>/), and its "task"
# names the package that runs it (evaluation/, training/, analysis/). Same layout as
# rust-ML-runtime/vllm_playground.
#
#   ./run.sh <name>                      submit every run of experiments/<name>.json
#   ./run.sh <name> --only distance      submit just the named run(s) (repeatable)
#   ./run.sh <name> --tag v2             write to results/<name>_v2/ (results are never overwritten)
#   ./run.sh --dry-run <name>            validate, print the jobs, their runs and sbatch flags, and stop
#   ./run.sh --local <name> --only X     run inline on this node (no Slurm)
#   ./run.sh --after 12345 <name>        start only if job 12345 succeeds (afterok)
#   ./run.sh --after-any 12345 <name>    start when job 12345 ends, whatever the outcome (afterany)
#   ./run.sh <name> --only X --resume    training only: continue a run that stopped (time budget, crash)
#   ./run.sh --list                      list experiments
#
# Jobs: evaluation runs that share a model become ONE Slurm job (the model is loaded once and the runs
# execute in order); training and analysis runs get one job each. Every job runs
# `python -m runner.run --spec <spec.json>` through slurms/_job.slurm.
#
# Clusters: slurm.cluster in the experiment ("pod" or "styx", rules in runner/config.py) must match the
# cluster this runs on (detected from the hostname; override with CLUSTER=pod|styx).
#
# Results: results/[<folder>/]<name>[_<tag>]/<run>/ (run_info.json, git.txt, env.txt + the task's own files;
# error.txt if a run failed). Per job: results/[<folder>/]<name>[_<tag>]/_jobs/<job>_<time>/ (spec.json, env.txt,
# slurm log). Every run is appended to experiments/runs.tsv with its job id and the git commit.
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR=${EXP_DIR:-experiments}      # overridable so tests can use temporary dirs
RESULTS_ROOT=${RESULTS_ROOT:-results}
TEMPLATE=slurms/_job.slurm
RUN_LOG=$EXP_DIR/runs.tsv
RESOLVE=(python3 -I slurms/resolve.py)
TRACKED=(environments policy evaluation training analysis runner experiments slurms run.sh requirements.txt)

usage() { sed -n '2,28p' "${BASH_SOURCE[0]}" | sed 's/^# \?//'; exit 1; }

detect_cluster() {
    case "$(hostname -f 2>/dev/null || hostname)" in
        pod*) echo pod ;;
        styx*) echo styx ;;
        *) if sinfo -h -o %P 2>/dev/null | tr -d '*' | grep -qx styx; then echo styx; else echo unknown; fi ;;
    esac
}

list_experiments() {
    echo "Experiments in $EXP_DIR/:"
    local f n=0
    for f in "$EXP_DIR"/*.json "$EXP_DIR"/*/*.json; do
        [ -e "$f" ] || continue
        n=$((n + 1))
        f_rel=${f#"$EXP_DIR"/}
        printf '  %-32s %-11s %s\n' "${f_rel%.json}" "$("${RESOLVE[@]}" "$f" --task 2>/dev/null || echo INVALID)" \
            "$("${RESOLVE[@]}" "$f" --describe 2>&1 | head -1 | cut -c1-80)"
    done
    [ "$n" -gt 0 ] || echo "  (none yet)"
}

local_run=0; dry_run=0; resume=0; after=""; after_kind=afterok; tag=""; only=()
args=()
while [ $# -gt 0 ]; do  # flags may come before or after the experiment name
    case "$1" in
        --local)     local_run=1; shift ;;
        --dry-run)   dry_run=1; shift ;;
        --resume)    resume=1; shift ;;
        --after)     after="$2"; after_kind=afterok; shift 2 ;;
        --after-any) after="$2"; after_kind=afterany; shift 2 ;;
        --tag)       tag="$2"; shift 2 ;;
        --only)      only+=("$2"); shift 2 ;;
        --list)      list_experiments; exit 0 ;;
        -h|--help)   usage ;;
        -*)          echo "unknown flag: $1" >&2; usage ;;
        *)           args+=("$1"); shift ;;
    esac
done
[ ${#args[@]} -eq 1 ] || usage
name=${args[0]%.json}
conf=$EXP_DIR/$name.json
if [ ! -f "$conf" ]; then  # not at the top level: look one folder down (experiments/tests/<name>.json, ...)
    matches=()
    for f in "$EXP_DIR"/*/"$(basename "$name")".json; do [ -e "$f" ] && matches+=("$f"); done
    if [ ${#matches[@]} -eq 1 ]; then
        conf=${matches[0]}
    elif [ ${#matches[@]} -gt 1 ]; then
        echo "Experiment '$name' is ambiguous: ${matches[*]}; give the folder (e.g. tests/$name)" >&2; exit 1
    else
        echo "No experiment '$name' ($conf not found)" >&2; list_experiments >&2; exit 1
    fi
fi
exp=${conf#"$EXP_DIR"/}; exp=${exp%.json}  # tests/smoke for experiments/tests/smoke.json: results/tests/smoke/
name=$(basename "$exp")                    # bare name for Slurm job names

task=$("${RESOLVE[@]}" "$conf" --task)  # also validates the whole experiment
n_jobs=$("${RESOLVE[@]}" "$conf" --jobs)
mapfile -t names < <("${RESOLVE[@]}" "$conf" --names)
for o in ${only[@]+"${only[@]}"}; do
    printf '%s\n' "${names[@]}" | grep -qx "$o" || { echo "$conf has no run '$o' (runs: ${names[*]})" >&2; exit 1; }
done
if [ "$resume" -eq 1 ] && [ "$task" != training ]; then
    echo "--resume is for training runs only ($conf is a $task experiment)" >&2; exit 1
fi
here=${CLUSTER:-$(detect_cluster)}

out_name=$exp${tag:+_$tag}
results=$RESULTS_ROOT/$out_name
selected() { [ ${#only[@]} -eq 0 ] && return 0; printf '%s\n' "${only[@]}" | grep -qx "$1"; }

if [ "$dry_run" -eq 0 ]; then  # check everything before submitting anything
    for r in "${names[@]}"; do
        selected "$r" || continue
        if [ "$resume" -eq 1 ]; then
            [ -d "$results/$r" ] || { echo "$results/$r does not exist; nothing to resume" >&2; exit 1; }
            [ -f "$results/$r/DONE" ] && { echo "$results/$r already finished" >&2; exit 1; }
        else
            [ -e "$results/$r" ] && { echo "$results/$r already exists; use --tag to write a new copy (results are never overwritten)" >&2; exit 1; }
        fi
    done
    if [ -f "$results/experiment.json" ] && ! cmp -s "$conf" "$results/experiment.json"; then
        echo "$conf changed since runs were submitted to $results/; use --tag for the new version" >&2; exit 1
    fi
fi

git_sha=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
git_dirty=$(git status --porcelain -- "${TRACKED[@]}" 2>/dev/null | grep -c . || true)
stamp=$(date +%Y%m%d-%H%M%S)

record_run() {  # job id, run name, results dir
    [ -f "$RUN_LOG" ] || printf 'when\tjob_id\texperiment\trun\tgit_sha\tuncommitted_files\tresults\n' > "$RUN_LOG"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" "$exp" "$2" "$git_sha" "$git_dirty" "$3" >> "$RUN_LOG"
}

for j in $(seq 0 $((n_jobs - 1))); do
    # TASK JOB_KEY RUN_NAMES BACKEND VENV_PATH MODEL CLUSTER PARTITION GPUS GPU_TYPE MIN_GPU_GB CPUS MEM TIME
    eval "$("${RESOLVE[@]}" "$conf" --job "$j")"
    sel=()
    for r in $RUN_NAMES; do selected "$r" && sel+=("$r"); done
    [ ${#sel[@]} -eq 0 ] && continue
    job_name="${name}${tag:+_$tag}:${JOB_KEY}"
    # resources: typed GPU (e.g. gpu:h200-3g.71gb:1 on styx) and --mem only when the experiment sets one
    res=(--partition="$PARTITION" --cpus-per-task="$CPUS" --time="$TIME")
    [ "$GPUS" -gt 0 ] && res+=(--gres="gpu:${GPU_TYPE:+$GPU_TYPE:}$GPUS")
    [ -n "$MEM" ] && res+=(--mem="$MEM")

    if [ "$dry_run" -eq 1 ]; then
        echo "== job $JOB_KEY ($TASK, $CLUSTER${MODEL:+, $MODEL}): ${#sel[@]} run(s) in order: ${sel[*]}"
        "${RESOLVE[@]}" "$conf" --show-job "$j" "${sel[*]}" | sed 's/^/  /'
        [ "$CLUSTER" != "$here" ] && echo "  NOTE: this job is for $CLUSTER; this machine is $here"
        [ "$local_run" -eq 0 ] && echo "  sbatch:  --job-name=$job_name ${res[*]}${after:+ --dependency=$after_kind:$after}"
        continue
    fi

    # the right cluster: a styx experiment must not be submitted on pod (or the other way round)
    if [ "$CLUSTER" != "$here" ]; then
        echo "job $JOB_KEY is for cluster $CLUSTER, but this machine is $here (set slurm.cluster, or CLUSTER=... to override detection)" >&2
        exit 1
    fi
    # model weights must already be cached: jobs run with HF_HUB_OFFLINE=1
    if [ -n "$MODEL" ] && ! "$VENV_PATH/bin/python" -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_files_only=True)" "$MODEL" > /dev/null 2>&1; then
        echo "$MODEL is not in the local HF cache; download it first (see README)" >&2; exit 1
    fi
    if [ "$local_run" -eq 0 ]; then
        # Ask Slurm to validate the request WITHOUT submitting (bad partition, unknown GPU type, --mem
        # the node cannot satisfy, ...), before anything is written. Nothing is queued if it fails.
        check=$(sbatch --test-only "${res[@]}" --wrap=true 2>&1) || {
            echo "sbatch --test-only rejected ${res[*]}:" >&2; echo "$check" >&2; exit 1; }
    fi

    resume_flag=(); [ "$resume" -eq 1 ] && resume_flag=(--resume)
    spec_json=$("${RESOLVE[@]}" "$conf" --job-spec "$j" "$results" "${sel[*]}" ${resume_flag[@]+"${resume_flag[@]}"})
    job_dir=$results/_jobs/${JOB_KEY}_$stamp
    mkdir -p "$job_dir"
    cp "$conf" "$results/experiment.json"
    printf '%s\n' "$spec_json" > "$job_dir/spec.json"
    run_dirs=()
    for r in "${sel[@]}"; do
        mkdir -p "$results/$r"
        run_dirs+=("$(cd "$results/$r" && pwd)")
        {
            echo "submitted: $(date -Is) from $(hostname) as part of job $JOB_KEY (${sel[*]})${resume_flag[*]:+ (resume)}"
            echo "AnalyzingRobotLearning: $git_sha, uncommitted files in ${TRACKED[*]}: $git_dirty"
            git status --porcelain -- "${TRACKED[@]}" 2>/dev/null | sed 's/^/  /'
        } >> "$results/$r/git.txt"  # recorded at submit time, on the login node (GPU nodes may have no git)
    done

    export JOB_DIR="$(cd "$job_dir" && pwd)" RUN_DIRS="${run_dirs[*]}" VENV_PATH GPUS MIN_GPU_GB

    if [ "$local_run" -eq 1 ]; then
        for r in "${sel[@]}"; do record_run local "$r" "$results/$r"; done
        echo "== job $JOB_KEY: running inline (${sel[*]})"
        bash "$TEMPLATE" 2>&1 | tee "$job_dir/local.out" || true
        continue
    fi

    sb=(--parsable --job-name="$job_name" "${res[@]}" --output="$job_dir/slurm-%j.out" --export=ALL)
    [ -n "$after" ] && sb+=(--dependency="$after_kind:$after")
    job_id=$(sbatch "${sb[@]}" "$TEMPLATE")
    for r in "${sel[@]}"; do record_run "$job_id" "$r" "$results/$r"; done
    echo "$job_id  $job_name  (${sel[*]})  -> $job_dir/slurm-$job_id.out"
done
