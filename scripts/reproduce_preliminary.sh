#!/usr/bin/env bash
# Phase 4 gate: rebuild every reported figure and metric table from pinned run directories.
#   bash scripts/reproduce_preliminary.sh /scratch/<user>/chord [python-executable]
# No training, no network access and no model inference: figures come from make_figures.py and tables from
# report_tables.py, both reading <data-root>/runs/*/report.json. Missing runs show as "—" in the tables.
set -euo pipefail
DATA_ROOT="${1:?usage: reproduce_preliminary.sh DATA_ROOT [PYTHON]}"
PYTHON="${2:-python}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
"$PYTHON" scripts/tracer_eval.py --data-root "$DATA_ROOT" > /dev/null  # reports/tracer_eval.json (lane TR)
"$PYTHON" scripts/tracer_eval.py --data-root "$DATA_ROOT" --version tr2 > /dev/null  # reports/tracer_eval_v2.json (lane TR2)
"$PYTHON" scripts/make_figures.py --data-root "$DATA_ROOT"
"$PYTHON" scripts/report_tables.py --data-root "$DATA_ROOT" > reports/tables_generated.md
"$PYTHON" scripts/hybrid_fallback.py --data-root "$DATA_ROOT" > reports/tables_hybrid_generated.md  # fallback + cascade
"$PYTHON" scripts/composable_summary.py --data-root "$DATA_ROOT" > reports/tables_composable_generated.md  # runs/cm_*
echo "wrote reports/figures/*.png|json and reports/tables_{generated,hybrid_generated,composable_generated}.md"
