#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_VERSION="$(tr -d '[:space:]' < "$ROOT_DIR/.python-version")"

if ! uv python find "$PYTHON_VERSION" >/dev/null 2>&1; then
  echo "Python $PYTHON_VERSION not found. Install it first (e.g. uv python install $PYTHON_VERSION)."
  exit 1
fi

echo "Recreating backend venv with Python $PYTHON_VERSION for better accelerator support..."
cd "$ROOT_DIR"
rm -rf .venv
uv venv --python "$PYTHON_VERSION"
uv sync

uv run python - <<'PY'
import torch
print('torch', torch.__version__)
print('cuda_available', torch.cuda.is_available())
print('mps_available', torch.backends.mps.is_available())
PY
