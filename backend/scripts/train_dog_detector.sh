#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="$ROOT_DIR/data/kaggle-dog-face"
YOLO_DATA_DIR="$ROOT_DIR/data/kaggle-dog-face-yolo"
MODELS_DIR="$ROOT_DIR/models"
RUNS_DIR="$ROOT_DIR/runs"
CONFIG_FILE="$ROOT_DIR/train_config.yaml"

KAGGLE_DATASET="wutheringwang/dog-face-detectionyolo-format"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-dog-face}"

mkdir -p "$DATA_DIR" "$YOLO_DATA_DIR" "$MODELS_DIR" "$RUNS_DIR"

if [[ -z "${KAGGLE_USERNAME:-}" || -z "${KAGGLE_KEY:-}" ]]; then
  if [[ ! -f "$HOME/.kaggle/kaggle.json" ]]; then
    echo "Missing Kaggle credentials. Set KAGGLE_USERNAME/KAGGLE_KEY or add ~/.kaggle/kaggle.json"
    exit 1
  fi
fi

if [[ -d "$DATA_DIR/train_img" && -d "$DATA_DIR/train_label" && -d "$DATA_DIR/val_img" && -d "$DATA_DIR/val_label" ]]; then
  echo "Dataset already present in $DATA_DIR, skipping download."
else
  echo "Downloading dataset: $KAGGLE_DATASET"
  uv run kaggle datasets download -d "$KAGGLE_DATASET" -p "$DATA_DIR" --unzip
fi

# Locate YOLO data config or create one for this dataset layout.
DATA_YAML="$DATA_DIR/data.yaml"
if [[ ! -f "$DATA_YAML" ]]; then
  if [[ -d "$DATA_DIR/train_img" && -d "$DATA_DIR/val_img" && -d "$DATA_DIR/train_label" && -d "$DATA_DIR/val_label" ]]; then
    echo "Dataset has custom folder names, creating YOLO-compatible layout..."
    mkdir -p "$YOLO_DATA_DIR/images" "$YOLO_DATA_DIR/labels"
    ln -sfn "$DATA_DIR/train_img" "$YOLO_DATA_DIR/images/train"
    ln -sfn "$DATA_DIR/val_img" "$YOLO_DATA_DIR/images/val"
    ln -sfn "$DATA_DIR/train_label" "$YOLO_DATA_DIR/labels/train"
    ln -sfn "$DATA_DIR/val_label" "$YOLO_DATA_DIR/labels/val"

    DATA_YAML="$YOLO_DATA_DIR/data.yaml"
    cat > "$DATA_YAML" <<YAML
path: $YOLO_DATA_DIR
train: images/train
val: images/val
nc: 1
names:
  0: dog_face
YAML
  else
    DATA_YAML="$(find "$DATA_DIR" -maxdepth 4 -type f \( -name 'data.yaml' -o -name '*.yml' -o -name '*.yaml' \) | head -n 1 || true)"
    if [[ -z "$DATA_YAML" ]]; then
      echo "Could not find YOLO dataset yaml in $DATA_DIR"
      exit 1
    fi
  fi
fi

if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "Missing training config: $CONFIG_FILE"
  exit 1
fi

read -r TRAIN_DEVICE CUDA_OK MPS_OK TORCH_VERSION <<<"$(uv run python - <<'PY'
import torch
cuda_ok = int(torch.cuda.is_available())
mps_ok = int(torch.backends.mps.is_available())
if cuda_ok:
    dev = '0'
elif mps_ok:
    dev = 'mps'
else:
    dev = 'cpu'
print(dev, cuda_ok, mps_ok, torch.__version__)
PY
)"

if [[ "${DEVICE:-}" != "" ]]; then
  TRAIN_DEVICE="$DEVICE"
fi

echo "Training preflight"
echo "- torch: $TORCH_VERSION"
echo "- cuda_available: $CUDA_OK"
echo "- mps_available: $MPS_OK"
echo "- selected_device: $TRAIN_DEVICE"
echo "- data_yaml: $DATA_YAML"
echo "- config: $CONFIG_FILE"

if [[ "$TRAIN_DEVICE" == "cpu" ]]; then
  echo "No GPU backend available in current environment."
  echo "If you expect Apple GPU, run ./scripts/recreate_env_for_gpu.sh and rerun setup."
fi

uv run yolo settings mlflow=True tensorboard=True wandb=False >/dev/null

echo "Training YOLOv8 (${EXPERIMENT_NAME})"
uv run python "$ROOT_DIR/scripts/train_dog_detector.py" \
  --data-yaml "$DATA_YAML" \
  --config "$CONFIG_FILE" \
  --project "$RUNS_DIR" \
  --name "$EXPERIMENT_NAME" \
  --device "$TRAIN_DEVICE" \
  --output-weights "$MODELS_DIR/dog_face_yolo.pt"

BEST_WEIGHTS="$RUNS_DIR/$EXPERIMENT_NAME/weights/best.pt"
if [[ ! -f "$BEST_WEIGHTS" ]]; then
  echo "Training finished but best.pt not found at $BEST_WEIGHTS"
  exit 1
fi

echo "Done. Detector weights ready at ./models/dog_face_yolo.pt"
