#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND_DIR="$ROOT_DIR/frontend"
BACKEND_DIR="$ROOT_DIR/backend"
TRAIN_DETECTOR="false"

if [[ "${1:-}" == "--train-detector" ]]; then
  TRAIN_DETECTOR="true"
fi

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Error: '$1' is required but not installed."
    exit 1
  fi
}

detect_lan_ip() {
  local ip=""

  if command -v ipconfig >/dev/null 2>&1; then
    ip="$(ipconfig getifaddr en0 2>/dev/null || true)"
    if [[ -z "$ip" ]]; then
      ip="$(ipconfig getifaddr en1 2>/dev/null || true)"
    fi
  fi

  if [[ -z "$ip" ]] && command -v hostname >/dev/null 2>&1; then
    ip="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
  fi

  if [[ -z "$ip" ]]; then
    ip="127.0.0.1"
  fi

  echo "$ip"
}

ensure_env_key() {
  local file="$1"
  local key="$2"
  local value="$3"

  if [[ ! -f "$file" ]]; then
    echo "${key}=${value}" >> "$file"
    return
  fi

  if ! grep -q "^${key}=" "$file"; then
    echo "${key}=${value}" >> "$file"
  fi
}

require_cmd bun
require_cmd uv

LAN_IP="$(detect_lan_ip)"
BACKEND_URL="http://${LAN_IP}:8000"
FRONTEND_ORIGINS="http://localhost:8081,http://${LAN_IP}:8081"

touch "$FRONTEND_DIR/.env"
touch "$BACKEND_DIR/.env"

ensure_env_key "$FRONTEND_DIR/.env" "EXPO_PUBLIC_BACKEND_URL" "$BACKEND_URL"
ensure_env_key "$FRONTEND_DIR/.env" "EXPO_PUBLIC_CONTRACT_ADDRESS" "0xYourContract"

ensure_env_key "$BACKEND_DIR/.env" "BACKEND_HOST" "0.0.0.0"
ensure_env_key "$BACKEND_DIR/.env" "BACKEND_PORT" "8000"
ensure_env_key "$BACKEND_DIR/.env" "ALLOWED_ORIGINS" "$FRONTEND_ORIGINS"
ensure_env_key "$BACKEND_DIR/.env" "DOG_DB_PATH" "./dogs.db"
ensure_env_key "$BACKEND_DIR/.env" "MATCH_THRESHOLD" "0.92"
ensure_env_key "$BACKEND_DIR/.env" "DETECTION_THRESHOLD" "0.35"
ensure_env_key "$BACKEND_DIR/.env" "DOG_YOLO_WEIGHTS" "./models/dog_face_yolo.pt"
ensure_env_key "$BACKEND_DIR/.env" "DOG_YOLO_FALLBACK_MODEL" "yolov8n.pt"

echo "Installing backend dependencies (uv sync)..."
(cd "$BACKEND_DIR" && uv sync)

echo "Backend accelerator check..."
(cd "$BACKEND_DIR" && uv run python - <<'PY'
import torch
print(f"cuda_available={torch.cuda.is_available()} mps_available={torch.backends.mps.is_available()}")
PY
)

echo "Bootstrapping detector model..."
(cd "$BACKEND_DIR" && ./scripts/bootstrap_detector.sh)

echo "Installing frontend dependencies (bun install)..."
(cd "$FRONTEND_DIR" && bun install)

if [[ "$TRAIN_DETECTOR" == "true" ]]; then
  echo "Training detector from Kaggle dataset..."
  echo "Expected dataset: wutheringwang/dog-face-detectionyolo-format"
  (cd "$BACKEND_DIR" && ./scripts/train_dog_detector.sh)
fi

cat <<DONE

Setup complete.

You now have a working fallback detector at:
- backend/models/dog_face_yolo.pt

Optional: train custom dog-face detector from Kaggle:
cd "$BACKEND_DIR"
./scripts/train_dog_detector.sh

If accelerator is unavailable but your machine has a GPU:
cd "$BACKEND_DIR"
./scripts/recreate_env_for_gpu.sh

Run backend (terminal 1):
cd "$BACKEND_DIR"
set -a && source .env && set +a
uv run uvicorn main:app --host "\${BACKEND_HOST}" --port "\${BACKEND_PORT}" --reload

Run frontend (terminal 2):
cd "$FRONTEND_DIR"
bun run start -- --clear

Current auto-detected backend URL:
- ${BACKEND_URL}
DONE
