#!/usr/bin/env bash
# Stage B pipeline: bridge dataset -> encode -> OCR -> pair model (baseline) -> set models (3 seeds)
# -> adaptive-size set-selection evaluation.
#   CHORD_DATA_ROOT=... CHORD_OWNER=... PYTHON=... bash scripts/pipeline_bridge.sh
set -uo pipefail
: "${CHORD_DATA_ROOT:?}" "${CHORD_OWNER:?}"
PY="${PYTHON:-python}"; R="$CHORD_DATA_ROOT"
cd "$(dirname "$0")/.."
cli() { "$PY" -m chord.cli "$@" --data-root "$R"; }
step() { echo "=== $(date +%T) $*"; }
DS=data/datasets/chartlake_lite_wdi_v1_bridge; ENC=runs/encode_so400m_bridge; OCR=runs/ocr_qwen25vl3b_bridge

step render; cli render --config configs/data/chartlake_lite_wdi_v1_bridge.yaml | tail -6 || exit 1
step encode; cli encode --dataset $DS --model-id google/siglip2-so400m-patch16-512 --output-dir $ENC \
  --owner "$CHORD_OWNER" --batch-size 32 > /dev/null || exit 1
step ocr; cli ocr --dataset $DS --output-dir $OCR --owner "$CHORD_OWNER" | tail -2 || exit 1
[ -f "$R/$ENC/ocr_text.npy" ] || cli encode-ocr-text --dataset $DS --index $ENC --ocr $OCR --offline > /dev/null || exit 1
step "train pair baseline"
cli train-pair --dataset $DS --index $ENC --output-dir runs/pair_so400m_ocr_bridge_s42 --seed 42 \
  --use-ocr-text --owner "$CHORD_OWNER" > /dev/null || exit 1
sets=()
for s in 42 43 44; do
  step "train set s$s"
  cli train-set --dataset $DS --index $ENC --output-dir runs/set_so400m_ocr_bridge_s$s --seed $s \
    --use-ocr-text --owner "$CHORD_OWNER" | tail -30 || { echo "!!! set s$s failed"; continue; }
  sets+=(--set-model runs/set_so400m_ocr_bridge_s$s)
done
step evaluate
cli evaluate-sets --dataset $DS --ocr $OCR "${sets[@]}" --pair-model runs/pair_so400m_ocr_bridge_s42 \
  --output-dir runs/evalsets_bridge --owner "$CHORD_OWNER" | tail -25
step done
