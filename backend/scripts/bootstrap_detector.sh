#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="$ROOT_DIR/models"
TARGET_WEIGHTS="$MODELS_DIR/dog_face_yolo.pt"

mkdir -p "$MODELS_DIR"

if [[ -f "$TARGET_WEIGHTS" ]]; then
  echo "Detector weights already present: $TARGET_WEIGHTS"
  exit 0
fi

echo "Bootstrapping detector weights (fallback YOLO model)..."
uv run python -c "from pathlib import Path; import shutil; from ultralytics import YOLO; m=YOLO('yolov8n.pt'); src=Path(m.ckpt_path); dst=Path('$TARGET_WEIGHTS'); shutil.copy2(src, dst); print(f'Saved fallback model to {dst}')"
