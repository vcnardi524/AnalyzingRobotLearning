#!/bin/bash -l
#SBATCH -N 1 -n 1
# Probing job template. Use ./probe.sh, which validates and passes PROBE_ARGS and MIN_GPU_GB.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
: "${PROBE_ARGS:?run via ./probe.sh}" "${MIN_GPU_GB:?}"
export HF_HUB_OFFLINE=1
JOB_TMP="${TMPDIR:-/tmp}/${USER}-probe-${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP"
trap 'rm -rf "$JOB_TMP"' EXIT
export TRITON_CACHE_DIR="$JOB_TMP/triton" TORCHINDUCTOR_CACHE_DIR="$JOB_TMP/inductor" MPLCONFIGDIR="$JOB_TMP/mpl"
export PYTHONWARNINGS="ignore::UserWarning:gymnasium.envs.registration"
NTHREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS="$NTHREADS" MKL_NUM_THREADS="$NTHREADS" OPENBLAS_NUM_THREADS="$NTHREADS" TOKENIZERS_PARALLELISM=false
source .venv/bin/activate
python slurms/gpu_preflight.py --min-gb "$MIN_GPU_GB"
echo "+ python -m ${PROBE_MODULE:-analysis.run} $PROBE_ARGS"
python -m "${PROBE_MODULE:-analysis.run}" $PROBE_ARGS
