#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-./qwen3.8-27b-exlr8-bit235}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8100}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3.8-27b}"
TESSERAX="${TESSERAX:-tesserax}"
VISION_PATH="${VISION_PATH:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir)   MODEL_DIR="$2"; shift 2 ;;
    --host)        HOST="$2"; shift 2 ;;
    --port)        PORT="$2"; shift 2 ;;
    --vision)      VISION_PATH="${MODEL_DIR}/dense/exlr8-extra-vision.safetensors"; shift ;;
    --vision-path) VISION_PATH="$2"; shift 2 ;;
    *)             echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

ARGS=(
  --model "$MODEL_DIR"
  serve
  --host "$HOST"
  --port "$PORT"
  --served-model-name "$SERVED_MODEL_NAME"
  --manifest bit235
  --head-dtype int4_g32
  --kv-dtype fp8
  --max-model-len 262144
  --kv-cache-tokens 262144
  --slots 4
  --max-batch-rows 512
  --mtp 7
  --spec-adaptive
)

if [[ -n "$VISION_PATH" ]]; then
  ARGS+=(--vision-path "$VISION_PATH")
fi

exec "$TESSERAX" "${ARGS[@]}"
