#!/usr/bin/env bash
# SITE-EDITABLE example: partition/account/GPU flags are cluster-specific.
# Submit only from the authorized owner's account, after creating logs/ (Slurm opens the output
# file before this script runs):
#   mkdir -p logs
#   CHORD_DATA_ROOT=/scratch/<user>/chord CHORD_OWNER=<you> \
#   CHORD_DATASET=data/datasets/chartlake_lite_wdi_v0 \
#   CHORD_RUN=runs/encode_siglip2_wdi_v0 sbatch scripts/slurm_encode.sh
# Re-submitting with the same CHORD_RUN resumes from completed shards.
#SBATCH --job-name=chord_encode
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --partition=public
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
: "${CHORD_DATA_ROOT:?}" "${CHORD_OWNER:?}" "${CHORD_DATASET:?}" "${CHORD_RUN:?}"
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
# The & + wait lets bash forward Slurm's SIGTERM to Python, which then stops cleanly between shards.
python -m chord.cli encode --dataset "$CHORD_DATASET" --output-dir "$CHORD_RUN" \
  --owner "$CHORD_OWNER" --data-root "$CHORD_DATA_ROOT" &
PID=$!
trap 'kill -TERM $PID; wait $PID' TERM
wait $PID
