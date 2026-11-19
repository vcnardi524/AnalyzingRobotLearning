#!/bin/bash -l
#SBATCH -N 1 -n 1
# GRPO training job template. Do not sbatch this directly: use ./train.sh, which validates the
# config, checks the request with sbatch --test-only, and passes everything below as env variables
# (RUN_DIR, TRAIN_ARGS, VENV_PATH, MIN_GPU_GB).
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
: "${RUN_DIR:?run via ./train.sh}" "${TRAIN_ARGS:?}" "${VENV_PATH:?}" "${MIN_GPU_GB:?}"

export HF_HUB_OFFLINE=1          # the model was downloaded before submitting; never fetch inside a job
# Node-local, per-job compile caches (shared ones race between jobs); removed when the job ends.
JOB_TMP="${TMPDIR:-/tmp}/${USER}-grpo-${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP"
trap 'rm -rf "$JOB_TMP"' EXIT
export TRITON_CACHE_DIR="$JOB_TMP/triton" TORCHINDUCTOR_CACHE_DIR="$JOB_TMP/inductor" VLLM_CACHE_ROOT="$JOB_TMP/vllm"
export PYTHONWARNINGS="ignore::UserWarning:gymnasium.envs.registration"
# styx does not constrain cores: keep every thread pool within the CPUs we requested.
NTHREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS="$NTHREADS" MKL_NUM_THREADS="$NTHREADS" OPENBLAS_NUM_THREADS="$NTHREADS" \
       TOKENIZERS_PARALLELISM=false
source "$VENV_PATH/bin/activate"

{
  echo "job: ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  nvidia-smi -L || true
  python -c "import vllm, torch, transformers, peft, minigrid; print('vllm', vllm.__version__, '| torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| minigrid', minigrid.__version__)"
} > "$RUN_DIR/env_${SLURM_JOB_ID:-local}.txt" 2>&1
cat "$RUN_DIR/env_${SLURM_JOB_ID:-local}.txt"

python slurms/gpu_preflight.py --min-gb "$MIN_GPU_GB"   # stops the job if the GPU is not what we asked for

CMD=(python -m training.train $TRAIN_ARGS)
echo "+ ${CMD[*]}"
status=0
"${CMD[@]}" || status=$?
case $status in
  0) echo "training finished after $SECONDS s" ;;
  3) echo "stopped on the time budget after $SECONDS s; continue with: ./train.sh --resume $RUN_DIR" ;;
  4) echo "stopped: no learning signal for several iterations (saturated or collapsed; see metrics.jsonl) after $SECONDS s" ;;
  *) echo "training FAILED (exit $status) after $SECONDS s; state up to the last finished iteration is in $RUN_DIR/checkpoints/latest" ;;
esac
exit "$status"
