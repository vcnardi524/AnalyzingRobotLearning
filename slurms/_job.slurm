#!/bin/bash -l
#SBATCH -N 1 -n 1
# The one job template. Records the node/GPU/software environment, then runs every run of one job
# in order on a single model engine: python -m runner.run --job-spec
# $JOB_DIR/spec.json. Each run writes into its own results/<experiment>/<run>/ directory.
#
# Everything that varies per job -- partition, GPUs, time, memory, job name, log path, and the
# runs themselves -- comes from run.sh: resources as sbatch flags, the rest as exported environment
# variables (JOB_DIR, RUN_DIRS, VENV_PATH). Do not sbatch this file directly; use ./run.sh <experiment>.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
: "${JOB_DIR:?run via ./run.sh}" "${RUN_DIRS:?}" "${VENV_PATH:?}"
mkdir -p "$JOB_DIR"

export HF_HUB_OFFLINE=1          # weights are already in ~/.cache/huggingface; GPU nodes may have no internet
# Per-job, node-local compile caches. The defaults (~/.triton, ~/.cache/vllm, inductor) live on the
# shared home dir, and parallel jobs compiling the same kernel race on them (seen as a
# FileNotFoundError for a .json in ~/.triton/cache during CUDA-graph capture). Costs a few seconds
# of recompilation per job.
JOB_TMP="${TMPDIR:-/tmp}/${USER}-llm-minigrid-${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP"
trap 'rm -rf "$JOB_TMP"' EXIT
export TRITON_CACHE_DIR="$JOB_TMP/triton" TORCHINDUCTOR_CACHE_DIR="$JOB_TMP/inductor" VLLM_CACHE_ROOT="$JOB_TMP/vllm"
export PYTHONWARNINGS="ignore::UserWarning:gymnasium.envs.registration"
# styx does not constrain cores (ConstrainCores=no): keep thread pools to what we asked Slurm for,
# so we never take CPU time from other users' jobs on the shared node.
NTHREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS="$NTHREADS" MKL_NUM_THREADS="$NTHREADS" OPENBLAS_NUM_THREADS="$NTHREADS" \
       TOKENIZERS_PARALLELISM=false
source "$VENV_PATH/bin/activate"

{
  echo "job: ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  if command -v nvidia-smi > /dev/null; then
    # nvidia-smi sees every GPU on the node; only the assigned one matters
    # Informational only (|| true): on a MIG slice CUDA_VISIBLE_DEVICES is a MIG UUID that nvidia-smi -i
    # may not accept, and that must not abort the job under set -e.
    nvidia-smi -L || true
    nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=name,pci.bus_id,memory.total,memory.used,driver_version --format=csv || true
  else
    echo "no nvidia-smi (CPU node)"
  fi
  echo "venv: $VENV_PATH"
  python -c "import vllm, torch, transformers, minigrid; print('vllm', vllm.__version__, '| torch', torch.__version__, '| torch cuda', torch.version.cuda, '| transformers', transformers.__version__, '| minigrid', minigrid.__version__)"
  echo "cpus: $(nproc), node load: $(cut -d' ' -f1-3 /proc/loadavg)"
} > "$JOB_DIR/env.txt" 2>&1
cat "$JOB_DIR/env.txt"
for d in $RUN_DIRS; do cp "$JOB_DIR/env.txt" "$d/env.txt"; done

CMD=(python -m runner.run --job-spec "$JOB_DIR/spec.json")
echo "+ ${CMD[*]}"
status=0
"${CMD[@]}" || status=$?   # exit code = number of failed runs; the others still completed
echo "done after $SECONDS s (failed runs: $status)"
exit "$status"
