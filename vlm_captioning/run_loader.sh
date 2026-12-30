#!/usr/bin/env bash
#
# Stage B driver: assemble the format x metadata dataset cells from the
# pre-generated captions table (Stage A, run_generate_captions.sh). No LLM
# runs here — captions are reused as-is; only the user prompt changes per cell.
# CPU-only and fast.
#
# Default grid: 3 formats x 4 metadata conditions = 12 cells (source = llm).
# Split: 70/15/15 patient-level (seed 42).
#
# Examples:
#   CAPTIONS=vlm_captioning/captions/llama-3.1-8b-instruct_region_note/captions.jsonl \
#     bash vlm_captioning/run_loader.sh
#
#   FORMAT=qwen METADATA=demographic CAPTIONS=.../captions.jsonl \
#     bash vlm_captioning/run_loader.sh           # single cell
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"
INVOKE_DIR="$PWD"   # capture caller's cwd BEFORE cd, to resolve relative paths
cd "$PROJECT_DIR"

# Resolve a possibly-relative path against the caller's original cwd.
resolve_path() {
  case "$1" in
    /*) printf '%s' "$1" ;;          # already absolute
    *)  printf '%s/%s' "$INVOKE_DIR" "$1" ;;
  esac
}

ALL_PATH="${ALL_PATH:-/path/to/Clip_Fundus_224_Final/annotations/all.csv}"
CAPTIONS="${CAPTIONS:?Set CAPTIONS=<path to captions.jsonl from Stage A>}"
CAPTIONS="$(resolve_path "$CAPTIONS")"
ALL_PATH="$(resolve_path "$ALL_PATH")"
# Output folder is auto-tagged with the generator LLM so different LLMs' builds
# don't collide (e.g. ..._llama-3.1-8b vs ..._qwen3-8b). Tag = model name from
# the captions manifest (trailing "-instruct" trimmed); falls back to the dir name.
_caption_dir="$(dirname "$CAPTIONS")"
_llm_model="$("${PY:-python3}" -c 'import json,sys;print(json.load(open(sys.argv[1])).get("llm_model",""))' "$_caption_dir/captions_manifest.json" 2>/dev/null || true)"
if [ -n "$_llm_model" ]; then
  llm_tag="$(printf '%s' "$_llm_model" | tr '[:upper:]' '[:lower:]' | sed 's#.*/##; s#[^a-z0-9._-]#-#g; s#-instruct$##')"
else
  llm_tag="$(basename "$_caption_dir")"
fi
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_DIR/captioning_dataset_fundus_70_15_15_${llm_tag}}"
OUTPUT_DIR="$(resolve_path "$OUTPUT_DIR")"
FORMAT="${FORMAT:-llava medgemma qwen}"
METADATA="${METADATA:-neither demographic device both}"
OPENER_STYLE="${OPENER_STYLE:-varied}"
CHUNK_SIZE="${CHUNK_SIZE:-200000}"
KEEP_PATHS="${KEEP_PATHS:-}"
[ -n "$KEEP_PATHS" ] && KEEP_PATHS="$(resolve_path "$KEEP_PATHS")"
ONLY_SPLITS="${ONLY_SPLITS:-}"
OVERWRITE="${OVERWRITE:-0}"

# Patient-level 70/15/15 split (seed 42). Same partition across all cells.
TRAIN_FRACTION="${TRAIN_FRACTION:-0.70}"
VAL_FRACTION="${VAL_FRACTION:-0.15}"
TEST_FRACTION="${TEST_FRACTION:-0.15}"
SEED="${SEED:-42}"
PATIENT_COLUMN="${PATIENT_COLUMN:-mrn_new}"

PY="${PY:-python3}"

[ -f "$CAPTIONS" ] || { echo "Missing captions table: $CAPTIONS" >&2; exit 2; }

read -r -a formats <<< "$FORMAT"
read -r -a metadata_values <<< "$METADATA"

echo "Stage B — dataset assembly"
echo "  captions : $CAPTIONS"
echo "  output   : $OUTPUT_DIR"
echo "  formats  : ${formats[*]}"
echo "  metadata : ${metadata_values[*]}"
echo "  split    : $TRAIN_FRACTION/$VAL_FRACTION/$TEST_FRACTION (seed $SEED)"
echo

for fmt in "${formats[@]}"; do
  for metadata in "${metadata_values[@]}"; do
    prefix="${PREFIX:-clip_fundus_natural_${fmt}_captions}"
    args=(
      "$SCRIPT_DIR/src/build_captioning_dataset.py"
      --all-path "$ALL_PATH"
      --captions "$CAPTIONS"
      --output-dir "$OUTPUT_DIR"
      --prefix "$prefix"
      --format "$fmt"
      --metadata "$metadata"
      --opener-style "$OPENER_STYLE"
      --chunk-size "$CHUNK_SIZE"
      --train-fraction "$TRAIN_FRACTION"
      --val-fraction "$VAL_FRACTION"
      --test-fraction "$TEST_FRACTION"
      --seed "$SEED"
      --patient-column "$PATIENT_COLUMN"
    )
    [ -n "$KEEP_PATHS" ] && args+=(--keep-paths "$KEEP_PATHS")
    [ -n "$ONLY_SPLITS" ] && args+=(--only-splits "$ONLY_SPLITS")
    { [ "$OVERWRITE" = "1" ] || [ "$OVERWRITE" = "true" ]; } && args+=(--overwrite)

    echo "[run_loader] Building FORMAT=$fmt METADATA=$metadata"
    "$PY" "${args[@]}"
  done
done

echo
echo "All cells built under: $OUTPUT_DIR"
