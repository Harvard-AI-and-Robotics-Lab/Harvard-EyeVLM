#!/bin/bash
# Slurm: train one LLaMA-Factory config on the H200 partition, chaining 12 h segments until it finishes.
#
#   sbatch --gpus=4 vlm_captioning/llamafactory/slurm_train_h200.sbatch <config.yaml>
#
# The config must be generated for the same GPU count (make_configs.py --gpus N) so the effective batch
# is what it says. Each segment first queues its own successor (afterany); a successor that finds
# TRAIN_COMPLETE exits at once, otherwise run_train.sh resumes from the last checkpoint in output_dir.
#SBATCH --job-name=lf_train
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/logs/slurm/%x.%j.out
set -euo pipefail

CONFIG="$(readlink -f "${1:?usage: sbatch --gpus=N slurm_train_h200.sbatch <config.yaml>}")"
HERE=/path/to/Harvard-FM-VLM/vlm_captioning/llamafactory
ENV_BIN=$HOME/.conda/envs/fundus_lf/bin
NGPU=$(nvidia-smi -L | wc -l)

OUT=$("$ENV_BIN/python" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")
if [ -f "$OUT/TRAIN_COMPLETE" ]; then echo "already complete: $OUT"; exit 0; fi
# Continue the chain only after a segment hit the time limit (or was cancelled); a crash (OOM, bad
# config) must not be retried forever.
if [ -n "${PREV_JOB:-}" ]; then
  PREV_STATE=$(sacct -j "$PREV_JOB" -X -n -o State | head -1 | tr -d ' ')
  case "$PREV_STATE" in
    TIMEOUT|CANCELLED*|PREEMPTED|NODE_FAIL) echo "previous segment $PREV_JOB: $PREV_STATE -> resuming" ;;
    *) echo "previous segment $PREV_JOB ended $PREV_STATE without TRAIN_COMPLETE; stopping the chain" >&2; exit 1 ;;
  esac
fi

read -r PER ACC < <("$ENV_BIN/python" -c "import yaml,sys; c=yaml.safe_load(open(sys.argv[1])); print(c['per_device_train_batch_size'], c['gradient_accumulation_steps'])" "$CONFIG")
echo "job $SLURM_JOB_ID on $(hostname): $NGPU GPU(s), per-device $PER x accum $ACC -> effective batch $((PER * ACC * NGPU))"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

if [ "${NO_CHAIN:-0}" != 1 ]; then
  NEXT=$(sbatch --parsable --dependency=afterany:"$SLURM_JOB_ID" --gpus="$NGPU" --job-name="$SLURM_JOB_NAME" \
    --export=ALL,PREV_JOB="$SLURM_JOB_ID" "$HERE/slurm_train_h200.sbatch" "$CONFIG")
  echo "queued successor $NEXT (exits at once if this segment finishes the run)"
fi

module load CUDA/12.9.0                  # sets CUDA_HOME: accelerate imports deepspeed, which needs it
export MAX_GPUS=8 BUSY_MIB=1000000      # Slurm already gives us the GPUs exclusively
export GPUS=$(seq -s, 0 $((NGPU - 1)))
export HF_HUB_CACHE=/path/to/hf_cache HF_HUB_OFFLINE=1
export LOG_DIR=/path/to/logs
export ENV_BIN
cd /path/to/Harvard-FM-VLM
bash "$HERE/run_train.sh" "$CONFIG"
