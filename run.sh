#!/usr/bin/env bash
# One entry point for every experiment. Each experiment is configs/<name>.json. Runs that share a
# model become ONE Slurm job (one GPU): the model is loaded once and those runs (CoT on/off, K,
# temperature, seeds, ...) execute one after another. Different models are separate jobs, submitted
# in parallel.
#
#   ./run.sh <name>                      submit every run of configs/<name>.json
#   ./run.sh <name> --only act_greedy    submit just the named run(s) (repeatable)
#   ./run.sh <name> --tag v2             write to results/<name>_v2/ (results are never overwritten)
#   ./run.sh --dry-run <name>            print the jobs, their runs and commands, and stop
#   ./run.sh --local <name> --only X     run inline on this node (needs a GPU unless backend is hf-cpu/random)
#   ./run.sh --after 12345 <name>        start only if job 12345 succeeds
#   ./run.sh --list                      list experiments
#
# Results: results/<name>[_<tag>]/<run>/ (config.json, episodes.jsonl, metrics.json, env.txt,
# git.txt; error.txt if the run failed). Per job: results/<name>[_<tag>]/_jobs/<job>_<time>/
# (spec.json, env.txt, slurm log). Every run is appended to configs/runs.tsv with its job id and
# the git commit. See the README for the config format.
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR=${EXP_DIR:-configs}          # overridable so tests can use temporary dirs
RESULTS_ROOT=${RESULTS_ROOT:-results}
TEMPLATE=slurms/_job.slurm
RUN_LOG=$EXP_DIR/runs.tsv
RESOLVE=(python3 -I slurms/resolve.py)
TRACKED=(environments policy evaluation runner configs slurms run.sh requirements.txt)

usage() { sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \?//'; exit 1; }

list_experiments() {
    echo "Experiments in $EXP_DIR/:"
    for f in "$EXP_DIR"/*.json; do
        [ -e "$f" ] || { echo "  (none yet)"; return; }
        printf '  %-22s %s\n' "$(basename "$f" .json)" "$("${RESOLVE[@]}" "$f" --describe 2>&1 | head -1 | cut -c1-90)"
    done
}

local_run=0; dry_run=0; after=""; tag=""; only=()
args=()
while [ $# -gt 0 ]; do  # flags may come before or after the experiment name
    case "$1" in
        --local)   local_run=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        --after)   after="$2"; shift 2 ;;
        --tag)     tag="$2"; shift 2 ;;
        --only)    only+=("$2"); shift 2 ;;
        --list)    list_experiments; exit 0 ;;
        -h|--help) usage ;;
        -*)        echo "unknown flag: $1" >&2; usage ;;
        *)         args+=("$1"); shift ;;
    esac
done
[ ${#args[@]} -eq 1 ] || usage
name=${args[0]}
conf=$EXP_DIR/$name.json
[ -f "$conf" ] || { echo "No experiment '$name' ($conf not found)" >&2; list_experiments >&2; exit 1; }

n_jobs=$("${RESOLVE[@]}" "$conf" --jobs)  # also validates the whole config
mapfile -t names < <("${RESOLVE[@]}" "$conf" --names)
for o in ${only[@]+"${only[@]}"}; do
    printf '%s\n' "${names[@]}" | grep -qx "$o" || { echo "$conf has no run '$o' (runs: ${names[*]})" >&2; exit 1; }
done

out_name=$name${tag:+_$tag}
results=$RESULTS_ROOT/$out_name
selected() { [ ${#only[@]} -eq 0 ] && return 0; printf '%s\n' "${only[@]}" | grep -qx "$1"; }

if [ "$dry_run" -eq 0 ]; then  # check everything before submitting anything
    for r in "${names[@]}"; do
        selected "$r" || continue
        [ -e "$results/$r" ] && { echo "$results/$r already exists; use --tag to write a new copy (results are never overwritten)" >&2; exit 1; }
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
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" "$name" "$2" "$git_sha" "$git_dirty" "$3" >> "$RUN_LOG"
}

for j in $(seq 0 $((n_jobs - 1))); do
    # JOB_KEY RUN_NAMES BACKEND MODEL VENV_PATH PARTITION GPUS GPU_TYPE CPUS MEM TIME
    eval "$("${RESOLVE[@]}" "$conf" --job "$j")"
    sel=()
    for r in $RUN_NAMES; do selected "$r" && sel+=("$r"); done
    [ ${#sel[@]} -eq 0 ] && continue
    job_name="${out_name}:${JOB_KEY}"
    # resources: typed GPU (e.g. gpu:h200-3g.71gb:1 on styx) and --mem only when the config sets one
    res=(--partition="$PARTITION" --cpus-per-task="$CPUS" --time="$TIME")
    [ "$GPUS" -gt 0 ] && res+=(--gres="gpu:${GPU_TYPE:+$GPU_TYPE:}$GPUS")
    [ -n "$MEM" ] && res+=(--mem="$MEM")
    if [ "$dry_run" -eq 0 ] && [ "$local_run" -eq 0 ]; then
        # Ask Slurm to validate the request WITHOUT submitting (bad partition, unknown GPU type, --mem
        # the node cannot satisfy, ...), before anything is written. Nothing is queued if it fails.
        check=$(sbatch --test-only "${res[@]}" --wrap=true 2>&1) || {
            echo "sbatch --test-only rejected ${res[*]}:" >&2; echo "$check" >&2; exit 1; }
    fi
    spec_json=$("${RESOLVE[@]}" "$conf" --job-spec "$j" "$results" "${sel[*]}")

    if [ "$dry_run" -eq 1 ]; then
        echo "== job $JOB_KEY ($BACKEND, $MODEL): ${#sel[@]} run(s) in order: ${sel[*]}"
        "${RESOLVE[@]}" "$conf" --show-job "$j" "${sel[*]}" | sed 's/^/  /'
        [ "$local_run" -eq 0 ] && echo "  sbatch:  --job-name=$job_name ${res[*]}${after:+ --dependency=afterok:$after}"
        continue
    fi

    job_dir=$results/_jobs/${JOB_KEY}_$stamp
    mkdir -p "$job_dir"
    cp "$conf" "$results/experiment.json"
    printf '%s\n' "$spec_json" > "$job_dir/spec.json"
    run_dirs=()
    for r in "${sel[@]}"; do
        mkdir -p "$results/$r"
        run_dirs+=("$(cd "$results/$r" && pwd)")
        {
            echo "submitted: $(date -Is) from $(hostname) as part of job $JOB_KEY (${sel[*]})"
            echo "AnalyzingRobotLearning: $git_sha, uncommitted files in ${TRACKED[*]}: $git_dirty"
            git status --porcelain -- "${TRACKED[@]}" 2>/dev/null | sed 's/^/  /'
        } > "$results/$r/git.txt"  # recorded at submit time, on the login node
    done

    export JOB_DIR="$(cd "$job_dir" && pwd)" RUN_DIRS="${run_dirs[*]}" VENV_PATH

    if [ "$local_run" -eq 1 ]; then
        for r in "${sel[@]}"; do record_run local "$r" "$results/$r"; done
        echo "== job $JOB_KEY: running inline (${sel[*]})"
        bash "$TEMPLATE" 2>&1 | tee "$job_dir/local.out" || true
        continue
    fi

    sb=(--parsable --job-name="$job_name" "${res[@]}" --output="$job_dir/slurm-%j.out" --export=ALL)
    [ -n "$after" ] && sb+=(--dependency="afterok:$after")
    job_id=$(sbatch "${sb[@]}" "$TEMPLATE")
    for r in "${sel[@]}"; do record_run "$job_id" "$r" "$results/$r"; done
    echo "$job_id  $job_name  (${sel[*]})  -> $job_dir/slurm-$job_id.out"
done
