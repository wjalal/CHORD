#!/usr/bin/env bash
# Encode + diagnose + evaluate several frozen SigLIP2 variants on one dataset (one GPU).
#   CHORD_DATA_ROOT=/scratch/<user>/chord CHORD_OWNER=<you> bash scripts/sweep_encoders.sh \
#     data/datasets/chartlake_lite_wdi_v0 wdi_v0 google/siglip2-base-patch16-512 ...
# Completed runs are skipped (encode is resumable; evaluate refuses to overwrite).
set -uo pipefail
: "${CHORD_DATA_ROOT:?}" "${CHORD_OWNER:?}"
DATASET="$1"; TAG="$2"; shift 2
PY="${PYTHON:-python}"
cd "$(dirname "$0")/.."
for MODEL in "$@"; do
  SLUG="$(echo "${MODEL#*/}" | tr -c 'a-zA-Z0-9\n' '_')"
  RUN="runs/encode_${SLUG}_${TAG}"
  echo "=== $(date +%T) $MODEL -> $RUN"
  "$PY" -m chord.cli encode --dataset "$DATASET" --output-dir "$RUN" --owner "$CHORD_OWNER" \
    --model-id "$MODEL" --batch-size 32 --planned-hours 0.5 --data-root "$CHORD_DATA_ROOT" \
    || { echo "!!! encode failed for $MODEL"; continue; }
  "$PY" -m chord.cli diagnose-encoder --dataset "$DATASET" --index "$RUN" \
    --output-dir "runs/diag_${SLUG}_${TAG}" --data-root "$CHORD_DATA_ROOT" > /dev/null \
    || echo "!!! diagnose failed for $MODEL"
  [ -f "$CHORD_DATA_ROOT/runs/eval_${SLUG}_${TAG}/report.json" ] || \
    "$PY" -m chord.cli evaluate --dataset "$DATASET" --retriever siglip2 --index "$RUN" \
      --output-dir "runs/eval_${SLUG}_${TAG}" --owner "$CHORD_OWNER" \
      --data-root "$CHORD_DATA_ROOT" > /dev/null || echo "!!! evaluate failed for $MODEL"
  echo "=== $(date +%T) done $MODEL"
done
