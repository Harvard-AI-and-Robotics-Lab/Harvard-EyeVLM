#!/usr/bin/env bash
#
# Stage A driver: generate one LLM target caption per kept fundus image, in
# parallel across all visible GPUs (one data-parallel shard per GPU, each
# pinned via CUDA_VISIBLE_DEVICES). Captions are generated ONCE for the whole
# dataset and reused across every format x metadata cell downstream.
#
# Multi-GPU is done with independent CUDA_VISIBLE_DEVICES-pinned processes
# (NOT Accelerate) — Accelerate's device_map path crashes on this node.
#
# Examples:
#   bash vlm_captioning/run_generate_captions.sh                       # all GPUs, default Llama-3.1-8B
#   LLM_MODEL=qwen3-8b bash vlm_captioning/run_generate_captions.sh     # use Qwen3-8B instead
#   CUDA_VISIBLE_DEVICES=0,1 MAX_IMAGES=200 bash vlm_captioning/run_generate_captions.sh  # smoke
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"

# -------- knobs --------
PY="${PY:-python3}"
command -v "$PY" >/dev/null 2>&1 || PY="python3"

ALL_PATH="${ALL_PATH:-/path/to/Clip_Fundus_224_Final/annotations/all.csv}"
KEEP_PATHS="${KEEP_PATHS:-$PROJECT_DIR/filters/cache/full/keep_fundus.csv}"
# HF weight cache on the big disk (the captioning LLM) — keep it off the near-full home disk.
export HF_HUB_CACHE="${HF_HUB_CACHE:-/path/to/hf_cache}"
LLM_MODEL="${LLM_MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
PROMPT_MODE="${PROMPT_MODE:-region_note}"
BATCH_SIZE="${BATCH_SIZE:-32}"
# Reduce CUDA fragmentation OOMs for the long-running shards.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
MAX_CHARS="${MAX_CHARS:-512}"
DO_SAMPLE="${DO_SAMPLE:-auto}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.9}"
SEED="${SEED:-42}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-0}"
DTYPE="${DTYPE:-auto}"
MAX_IMAGES="${MAX_IMAGES:-}"
# Re-sample a failing draft up to N extra times before falling back (0 = off).
LLM_RETRIES="${LLM_RETRIES:-0}"
# Reprocess only existing non-clean rows (rule-fallback + skip), keeping clean
# captions; pair with LLM_RETRIES to raise the clean rate. 0 = normal run.
REDO_NONCLEAN="${REDO_NONCLEAN:-0}"

# Default output dir derived from the model name, e.g. captions/llama-3.1-8b-instruct_region_note
model_tag="$(printf '%s' "$LLM_MODEL" | tr '[:upper:]' '[:lower:]' | sed 's#.*/##; s#[^a-z0-9._-]#-#g')"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_DIR/captions/${model_tag}_${PROMPT_MODE}}"
LOG_DIR="${LOG_DIR:-$OUTPUT_DIR/logs}"

# -------- GPU discovery --------
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
elif command -v nvidia-smi >/dev/null 2>&1; then
  mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr -d ' ')
else
  GPUS=(0)
fi
cleaned=(); for g in "${GPUS[@]}"; do g="${g//[[:space:]]/}"; [ -n "$g" ] && cleaned+=("$g"); done
GPUS=("${cleaned[@]}")
[ "${#GPUS[@]}" -ge 1 ] || { echo "No GPUs found." >&2; exit 2; }

NUM_SHARDS="${NUM_SHARDS:-${#GPUS[@]}}"
[ ! -f "$ALL_PATH" ] && { echo "Missing all.csv: $ALL_PATH" >&2; exit 2; }
[ ! -f "$KEEP_PATHS" ] && { echo "Missing keep list: $KEEP_PATHS" >&2; exit 2; }

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

echo "Stage A — LLM caption generation"
echo "  python      : $PY"
echo "  model       : $LLM_MODEL  (prompt=$PROMPT_MODE, 4bit=$LOAD_IN_4BIT, dtype=$DTYPE)"
echo "  all.csv     : $ALL_PATH"
echo "  keep list   : $KEEP_PATHS"
echo "  output dir  : $OUTPUT_DIR"
echo "  GPUs        : ${GPUS[*]}   shards: $NUM_SHARDS   batch: $BATCH_SIZE"
echo "  retries     : $LLM_RETRIES   redo_nonclean: $REDO_NONCLEAN"
[ -n "$MAX_IMAGES" ] && echo "  MAX_IMAGES  : $MAX_IMAGES (smoke)"
echo

# -------- launch one shard per GPU --------
pids=(); slots=()
sample_flag=()  # built per-shard below
for ((s=0; s<NUM_SHARDS; s++)); do
  gpu="${GPUS[$(( s % ${#GPUS[@]} ))]}"
  out="$OUTPUT_DIR/captions_shard_${s}.jsonl"
  log="$LOG_DIR/shard_${s}.log"
  args=(
    "$SCRIPT_DIR/src/generate_captions.py"
    --all-path "$ALL_PATH"
    --keep-paths "$KEEP_PATHS"
    --output "$out"
    --shard "$s" --num-shards "$NUM_SHARDS"
    --llm-model "$LLM_MODEL"
    --prompt-mode "$PROMPT_MODE"
    --batch-size "$BATCH_SIZE"
    --max-new-tokens "$MAX_NEW_TOKENS"
    --max-chars "$MAX_CHARS"
    --do-sample "$DO_SAMPLE"
    --temperature "$TEMPERATURE"
    --top-p "$TOP_P"
    --seed "$SEED"
    --llm-retries "$LLM_RETRIES"
    --device-map auto
    --llm-dtype "$DTYPE"
  )
  if [ "$LOAD_IN_4BIT" = "1" ] || [ "$LOAD_IN_4BIT" = "true" ]; then
    args+=(--llm-load-in-4bit)
  fi
  if [ "$REDO_NONCLEAN" = "1" ] || [ "$REDO_NONCLEAN" = "true" ]; then
    args+=(--redo-nonclean)
  fi
  if [ -n "$MAX_IMAGES" ]; then
    args+=(--max-images "$MAX_IMAGES")
  fi

  echo ">>> shard $s on GPU $gpu  -> $out  (log: $log)"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "${args[@]}" >"$log" 2>&1 &
  pids+=($!); slots+=("$gpu")
done

cleanup() { echo; echo "Interrupted — killing shards..."; for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; exit 130; }
trap cleanup INT TERM

fail=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "<<< shard $i (GPU ${slots[$i]}) FAILED — see $LOG_DIR/shard_${i}.log" >&2
    fail=$((fail+1))
  else
    echo "<<< shard $i (GPU ${slots[$i]}) done"
  fi
done
trap - INT TERM
[ "$fail" -eq 0 ] || { echo "$fail shard(s) failed; not merging." >&2; exit 1; }

# -------- merge shards -> captions.jsonl + manifest --------
echo
echo "Merging $NUM_SHARDS shards -> $OUTPUT_DIR/captions.jsonl"
"$PY" - "$OUTPUT_DIR" "$NUM_SHARDS" "$LLM_MODEL" "$PROMPT_MODE" "$SEED" <<'PYEOF'
import sys, json, glob, os
out_dir, num_shards, model, prompt_mode, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
merged = os.path.join(out_dir, "captions.jsonl")
seen = {}
n_lines = 0
# Glob ALL shard files (robust to a changed shard count / stray shards from an
# earlier run); dedup by image_path.
for path in sorted(glob.glob(os.path.join(out_dir, "captions_shard_*.jsonl"))):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            seen[rec["image_path"]] = rec   # disjoint shards; last wins on any overlap
            n_lines += 1
# Recorded skips have an empty caption: exclude them from the dataset table.
usable = {ip: rec for ip, rec in seen.items() if rec.get("caption", "").strip()}
n_skipped = len(seen) - len(usable)
with open(merged, "w", encoding="utf-8") as f:
    for rec in usable.values():
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
n_fallback = sum(1 for r in usable.values() if r.get("fallback_reason"))
manifest = {
    "llm_model": model,
    "prompt_mode": prompt_mode,
    "seed": int(seed),
    "num_shards": num_shards,
    "usable_captions": len(usable),
    "recorded_skips": n_skipped,
    "unique_image_paths": len(seen),
    "shard_lines_total": n_lines,
    "fallback_count": n_fallback,
    "captions_path": merged,
}
with open(os.path.join(out_dir, "captions_manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)
print(f"[merge] usable captions: {len(usable):,}  (skips excluded: {n_skipped:,}, fallback: {n_fallback:,}, shard lines: {n_lines:,})")
print(f"[merge] wrote {merged}")
print(f"[merge] wrote {os.path.join(out_dir, 'captions_manifest.json')}")
PYEOF

echo
echo "Stage A complete. Captions table: $OUTPUT_DIR/captions.jsonl"
echo "Next: build the cells with"
echo "  CAPTIONS=$OUTPUT_DIR/captions.jsonl bash vlm_captioning/run_loader.sh"
