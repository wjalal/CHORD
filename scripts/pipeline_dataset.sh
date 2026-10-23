#!/usr/bin/env bash
# Generic one-GPU pipeline for a dataset config: render -> so400m encode -> OCR -> OCR-text
# embedding -> pair models (3 seeds x variants) -> BM25+OCR evaluation. Steps are resumable.
#   CHORD_DATA_ROOT=... CHORD_OWNER=... PYTHON=... bash scripts/pipeline_dataset.sh CONFIG TAG
set -uo pipefail
: "${CHORD_DATA_ROOT:?}" "${CHORD_OWNER:?}"
CONFIG="$1"; TAG="$2"; PY="${PYTHON:-python}"; R="$CHORD_DATA_ROOT"
cd "$(dirname "$0")/.."
cli() { "$PY" -m chord.cli "$@" --data-root "$R"; }
step() { echo "=== $(date +%T) $*"; }
NAME=$("$PY" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['dataset_name'])" "$CONFIG")
DS=data/datasets/$NAME; ENC=runs/encode_so400m_$TAG; OCR=runs/ocr_qwen25vl3b_$TAG

step render; cli render --config "$CONFIG" | tail -4 || exit 1
step encode; cli encode --dataset $DS --model-id google/siglip2-so400m-patch16-512 --output-dir $ENC \
  --owner "$CHORD_OWNER" --batch-size 32 > /dev/null || exit 1
step ocr; cli ocr --dataset $DS --output-dir $OCR --owner "$CHORD_OWNER" | tail -2 || exit 1
[ -f "$R/$ENC/ocr_text.npy" ] || cli encode-ocr-text --dataset $DS --index $ENC --ocr $OCR --offline > /dev/null || exit 1
models=()
for s in 42 43 44; do
  for v in "so400m_ocr:--use-ocr-text" "so400m:" "so400m_ocr_ablD:--use-ocr-text --exclude-twin-negatives"; do
    n=${v%%:*}; f=${v#*:}; out=runs/pair_${n}_${TAG}_s$s
    step "train $out"
    cli train-pair --dataset $DS --index $ENC --output-dir $out --seed $s --owner "$CHORD_OWNER" $f > /dev/null \
      || { echo "!!! train failed $out"; continue; }
    models+=(--pair-model $out)
  done
done
step evaluate
[ -f "$R/runs/eval_${TAG}_bm25ocr/report.json" ] || cli evaluate --dataset $DS --retriever bm25_ocr --ocr $OCR \
  "${models[@]}" --output-dir runs/eval_${TAG}_bm25ocr --owner "$CHORD_OWNER" \
  > "$R/runs/logs/eval_${TAG}_bm25ocr.log" 2>&1 || echo "!!! eval failed"
step done
