#!/usr/bin/env bash
# End-to-end WDI v1 pipeline (one GPU): render -> encode -> OCR -> pair models -> evaluation, for
# the mixed-lineage split and the unemployment family holdout. Every step is resumable/skippable.
#   CHORD_DATA_ROOT=... CHORD_OWNER=... PYTHON=... bash scripts/pipeline_wdi_v1.sh
set -uo pipefail
: "${CHORD_DATA_ROOT:?}" "${CHORD_OWNER:?}"
PY="${PYTHON:-python}"; R="$CHORD_DATA_ROOT"
cd "$(dirname "$0")/.."
cli() { "$PY" -m chord.cli "$@" --data-root "$R"; }
step() { echo "=== $(date +%T) $*"; }

step render; cli render --config configs/data/chartlake_lite_wdi_v1.yaml || exit 1
cli render --config configs/data/chartlake_lite_wdi_v1_holdout.yaml || exit 1
D1=data/datasets/chartlake_lite_wdi_v1; DH=data/datasets/chartlake_lite_wdi_v1_holdout_unemployment

declare -A ENC=([so400m]=google/siglip2-so400m-patch16-512 [b256]=google/siglip2-base-patch16-256)
for k in so400m b256; do
  step "encode $k"; cli encode --dataset $D1 --model-id "${ENC[$k]}" --output-dir runs/encode_${k}_wdi_v1 \
    --owner "$CHORD_OWNER" --batch-size 32 > /dev/null || exit 1
done
step ocr; cli ocr --dataset $D1 --output-dir runs/ocr_qwen25vl3b_wdi_v1 --owner "$CHORD_OWNER" | tail -3 || exit 1
for k in so400m b256; do
  [ -f "$R/runs/encode_${k}_wdi_v1/ocr_text.npy" ] || cli encode-ocr-text --dataset $D1 \
    --index runs/encode_${k}_wdi_v1 --ocr runs/ocr_qwen25vl3b_wdi_v1 --offline > /dev/null || exit 1
done

for TAG in v1 v1hold; do
  DS=$D1; [ $TAG = v1hold ] && DS=$DH
  models=()
  for s in 42 43 44; do
    for variant in "so400m_ocr:so400m:--use-ocr-text" "so400m:so400m:" "b256_ocr:b256:--use-ocr-text" \
                   "so400m_ocr_ablD:so400m:--use-ocr-text --exclude-twin-negatives"; do
      name=${variant%%:*}; rest=${variant#*:}; enc=${rest%%:*}; flags=${rest#*:}
      out=runs/pair_${name}_wdi_${TAG}_s$s
      step "train $out"
      cli train-pair --dataset $DS --index runs/encode_${enc}_wdi_v1 --output-dir $out --seed $s \
        --owner "$CHORD_OWNER" $flags > /dev/null || { echo "!!! train failed $out"; continue; }
      models+=(--pair-model $out)
    done
  done
  step "evaluate $TAG bm25_ocr"
  [ -f "$R/runs/eval_wdi_${TAG}_bm25ocr/report.json" ] || cli evaluate --dataset $DS --retriever bm25_ocr \
    --ocr runs/ocr_qwen25vl3b_wdi_v1 "${models[@]}" --output-dir runs/eval_wdi_${TAG}_bm25ocr \
    --owner "$CHORD_OWNER" > "$R/runs/logs/eval_wdi_${TAG}_bm25ocr.log" 2>&1 || echo "!!! eval failed $TAG"
  step "evaluate $TAG bm25"
  [ -f "$R/runs/eval_wdi_${TAG}_bm25/report.json" ] || cli evaluate --dataset $DS --retriever bm25 \
    "${models[@]}" --output-dir runs/eval_wdi_${TAG}_bm25 --owner "$CHORD_OWNER" \
    > "$R/runs/logs/eval_wdi_${TAG}_bm25.log" 2>&1 || echo "!!! eval failed $TAG bm25"
done
step done
