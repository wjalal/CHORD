#!/usr/bin/env bash
# Offline fixture reproduction (CPU only, no network). Requires an activated environment.
#   CHORD_DATA_ROOT=/scratch/<user>/chord bash scripts/reproduce_fixture.sh
set -euo pipefail
: "${CHORD_DATA_ROOT:?set CHORD_DATA_ROOT to this node's bulk-storage root}"
cd "$(dirname "$0")/.."
python -m chord.cli storage --data-root "$CHORD_DATA_ROOT"
python -m pytest -q
python -m chord.cli smoke --offline --seed 42 --output-dir runs/fixture --data-root "$CHORD_DATA_ROOT"
python -m chord.cli render --config configs/data/chartlake_lite_fixture.yaml --limit 100 \
  --data-root "$CHORD_DATA_ROOT"
