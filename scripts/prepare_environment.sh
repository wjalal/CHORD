#!/usr/bin/env bash
# Create the CPU environment for CHORD on this node and export a lock file.
#   bash scripts/prepare_environment.sh /scratch/<user>/chord [python-executable]
# Python >= 3.10 is required (3.10 is the minimum supported version).
# The venv goes under the data root (bulk storage), not the repo. Override with CHORD_ENV_DIR.
# Scratch filesystems may be purged: re-run this script if the venv disappears.
set -euo pipefail
DATA_ROOT="${1:?usage: prepare_environment.sh DATA_ROOT [PYTHON]}"
PYTHON="${2:-python3}"
ENV_DIR="${CHORD_ENV_DIR:-$DATA_ROOT/envs/chord}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"

"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 10), f"need Python >= 3.10, got {sys.version}"'
mkdir -p "$(dirname "$ENV_DIR")"
"$PYTHON" -m venv "$ENV_DIR"
"$ENV_DIR/bin/python" -m pip install --upgrade pip
"$ENV_DIR/bin/python" -m pip install -e "$REPO[dev]"
mkdir -p "$REPO/env"
"$ENV_DIR/bin/python" -m pip freeze --exclude-editable > "$REPO/env/requirements-cpu.lock.txt"
"$ENV_DIR/bin/python" -m chord.cli storage --data-root "$DATA_ROOT"
echo
echo "Environment ready. Activate with:"
echo "  source $ENV_DIR/bin/activate"
