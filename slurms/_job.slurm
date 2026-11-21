#!/bin/bash -l
#SBATCH -N 1 -n 1
# The one job template, for every task. Records the node/GPU/software environment, checks the GPU,
# then runs the job's spec through the one run file: python -m runner.run --spec $JOB_DIR/spec.json.
# Each run writes into its own results/<experiment>/<run>/ directory.
#
# Everything that varies per job -- partition, GPUs, time, memory, job name, log path, and the runs
# themselves -- comes from run.sh: resources as sbatch flags, the rest as exported environment
# variables (JOB_DIR, RUN_DIRS, VENV_PATH, GPUS, MIN_GPU_GB). Cluster differences (pod vs styx) are
# decided in runner/config.py and run.sh, not here. Do not sbatch this file directly; use ./run.sh.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
: "${JOB_DIR:?run via ./run.sh}" "${RUN_DIRS:?}" "${VENV_PATH:?}" "${GPUS:?}" "${MIN_GPU_GB:?}"
mkdir -p "$JOB_DIR"

export HF_HUB_OFFLINE=1          # weights are already in ~/.cache/huggingface; GPU nodes may have no internet
# Per-job, node-local compile caches. The defaults (~/.triton, ~/.cache/vllm, inductor) live on the
# shared home dir (BeeGFS), and parallel jobs compiling the same kernel race on them -- on the same node
# or not (seen as a FileNotFoundError for a .json in ~/.triton/cache during CUDA-graph capture). Costs
# a few seconds of recompilation per job.
JOB_TMP="${TMPDIR:-/tmp}/${USER}-arl-${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP"
trap 'rm -rf "$JOB_TMP"' EXIT
export TRITON_CACHE_DIR="$JOB_TMP/triton" TORCHINDUCTOR_CACHE_DIR="$JOB_TMP/inductor" VLLM_CACHE_ROOT="$JOB_TMP/vllm" \
       MPLCONFIGDIR="$JOB_TMP/mpl"
export PYTHONWARNINGS="ignore::UserWarning:gymnasium.envs.registration"
# Keep thread pools to the CPUs we asked Slurm for (styx does not constrain cores, so this is what
# keeps us from taking CPU time from other users' jobs on the shared node).
NTHREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS="$NTHREADS" MKL_NUM_THREADS="$NTHREADS" OPENBLAS_NUM_THREADS="$NTHREADS" \
       TOKENIZERS_PARALLELISM=false
source "$VENV_PATH/bin/activate"

{
  echo "job: ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  if command -v nvidia-smi > /dev/null; then
    # Informational only (|| true): on a MIG slice CUDA_VISIBLE_DEVICES is a MIG UUID that nvidia-smi -i
    # may not accept, and that must not abort the job under set -e.
    nvidia-smi -L || true
    nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=name,pci.bus_id,memory.total,memory.used,driver_version --format=csv || true
    echo "processes already on our GPU (should be none):"
    nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
  else
    echo "no nvidia-smi (CPU node)"
  fi
  echo "venv: $VENV_PATH"
  python -c "
from importlib.metadata import version
def v(p):
    try: return version(p)
    except Exception: return None
print(' | '.join(f'{p} {v(p)}' for p in ('vllm', 'torch', 'transformers', 'peft', 'minigrid')))"
  echo "cpus: $(nproc), node load: $(cut -d' ' -f1-3 /proc/loadavg)"
} > "$JOB_DIR/env.txt" 2>&1
cat "$JOB_DIR/env.txt"
for d in $RUN_DIRS; do cp "$JOB_DIR/env.txt" "$d/env.txt"; done

# Inside a Slurm GPU allocation: stop unless we got exactly the requested number of empty GPUs of the requested size.
if [ -n "${SLURM_JOB_ID:-}" ] && [ "$GPUS" -gt 0 ]; then
  python slurms/gpu_preflight.py --gpus "$GPUS" --min-gb "$MIN_GPU_GB"
fi

CMD=(python -m runner.run --spec "$JOB_DIR/spec.json")
echo "+ ${CMD[*]}"
status=0
"${CMD[@]}" || status=$?   # the task's exit code (see its __main__.py); runner/run.py records it in run_info.json
echo "done after $SECONDS s (exit code $status)"
exit "$status"
