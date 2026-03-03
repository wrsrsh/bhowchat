#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v python3.12 >/dev/null 2>&1; then
  echo "python3.12 not found. Install it first (e.g. brew install python@3.12)."
  exit 1
fi

echo "Recreating backend venv with Python 3.12 for better accelerator support..."
cd "$ROOT_DIR"
rm -rf .venv
uv venv --python 3.12
uv sync

uv run python - <<'PY'
import torch
print('torch', torch.__version__)
print('cuda_available', torch.cuda.is_available())
print('mps_available', torch.backends.mps.is_available())
PY
