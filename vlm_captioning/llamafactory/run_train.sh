#!/usr/bin/env bash
# Train one LLaMA-Factory config on at most 4 GPUs (shared box — never more).
#
#   GPUS=0,1,2,3 bash vlm_captioning/llamafactory/run_train.sh vlm_captioning/llamafactory/configs/<run_tag>/<model>__<cond>.yaml
#   GPUS=4   bash ... <config>          # single GPU
#
# Resume: re-run the same command; LLaMA-Factory resumes from the last checkpoint in output_dir.
# A finished run leaves TRAIN_COMPLETE in output_dir and is skipped.
set -euo pipefail

CONFIG="${1:?usage: GPUS=0,1 bash run_train.sh <config.yaml>}"
GPUS="${GPUS:?set GPUS, e.g. GPUS=0,1 (max 2)}"
ENV_BIN="${ENV_BIN:-$HOME/.conda/envs/fundus_lf/bin}"
MAX_GPUS="${MAX_GPUS:-4}"  # GPUs per run
BUSY_MIB="${BUSY_MIB:-8000}"  # a GPU using more than this is taken (idle notebooks elsewhere hold a few GB)

IFS=',' read -ra GPU_LIST <<< "$GPUS"
if [ "${#GPU_LIST[@]}" -gt "$MAX_GPUS" ]; then
  echo "refusing to use ${#GPU_LIST[@]} GPUs (max $MAX_GPUS on the shared box)" >&2; exit 1
fi
for g in "${GPU_LIST[@]}"; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")
  if [ "$used" -gt "$BUSY_MIB" ]; then
    echo "GPU $g already has ${used} MiB in use — pick a free one (nvidia-smi)" >&2; exit 1
  fi
done

OUT=$("$ENV_BIN/python" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")
if [ -f "$OUT/TRAIN_COMPLETE" ]; then echo "already complete: $OUT"; exit 0; fi
mkdir -p "$OUT"
cp "$CONFIG" "$OUT/config.yaml"
# Logs go under $HOME (easy to open), mirroring the run's path below runs/.
LOG_DIR="${LOG_DIR:-$HOME/fundus_logs}/${OUT#*/runs/}"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/train_$(date +%Y%m%d_%H%M%S).log"

export PATH="$ENV_BIN:$PATH"  # llamafactory-cli spawns torchrun for multi-GPU
export CUDA_VISIBLE_DEVICES="$GPUS"
# Model weights live on the data disk, not in $HOME.
export HF_HUB_CACHE="${HF_HUB_CACHE:-/path/to/hf_cache}"
export PYTHONUNBUFFERED=1
if [ "${#GPU_LIST[@]}" -gt 1 ]; then export FORCE_TORCHRUN=1; fi

echo "config: $CONFIG"
echo "gpus:   $GPUS"
echo "output: $OUT"
echo "log:    $LOG"
"$ENV_BIN/llamafactory-cli" train "$CONFIG" 2>&1 | tee "$LOG"
touch "$OUT/TRAIN_COMPLETE"
