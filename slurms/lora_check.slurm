#!/bin/bash -l
#SBATCH -N 1 -n 1
# Job wrapper for slurms/lora_check.py (see its docstring for the sbatch line). Same environment as
# slurms/_job.slurm: offline HF, per-job node-local compile caches (shared ones race), thread caps.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HUB_OFFLINE=1
JOB_TMP="${TMPDIR:-/tmp}/${USER}-arl-${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP"
trap 'rm -rf "$JOB_TMP"' EXIT
export TRITON_CACHE_DIR="$JOB_TMP/triton" TORCHINDUCTOR_CACHE_DIR="$JOB_TMP/inductor" VLLM_CACHE_ROOT="$JOB_TMP/vllm"
export PYTHONWARNINGS="ignore::UserWarning:gymnasium.envs.registration"
NTHREADS="${SLURM_CPUS_PER_TASK:-6}"
export OMP_NUM_THREADS="$NTHREADS" MKL_NUM_THREADS="$NTHREADS" OPENBLAS_NUM_THREADS="$NTHREADS" TOKENIZERS_PARALLELISM=false
source .venv/bin/activate
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
nvidia-smi -L || true
python slurms/gpu_preflight.py --gpus 1
python slurms/lora_check.py "$@"
