import hashlib
import io
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from transformers import CLIPModel, CLIPProcessor
from ultralytics import YOLO

app = FastAPI()

raw_origins = os.getenv('ALLOWED_ORIGINS', 'http://localhost:8081')
allowed_origins = [origin.strip() for origin in raw_origins.split(',') if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

base_dir = Path(__file__).resolve().parent
db_path = Path(os.getenv('DOG_DB_PATH', base_dir / 'dogs.db'))
match_threshold = float(os.getenv('MATCH_THRESHOLD', '0.92'))
detection_threshold = float(os.getenv('DETECTION_THRESHOLD', '0.35'))
yolo_weights_path = Path(os.getenv('DOG_YOLO_WEIGHTS', base_dir / 'models' / 'dog_face_yolo.pt'))
yolo_fallback_model = os.getenv('DOG_YOLO_FALLBACK_MODEL', 'yolov8n.pt')


def init_db() -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            '''
            CREATE TABLE IF NOT EXISTS dogs (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              name TEXT UNIQUE NOT NULL,
              dog_hash TEXT NOT NULL,
              embedding BLOB NOT NULL,
              created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            '''
        )


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


init_db()

device = (
    'cuda'
    if torch.cuda.is_available()
    else 'mps' if torch.backends.mps.is_available()
    else 'cpu'
)
yolo_device = '0' if device == 'cuda' else ('mps' if device == 'mps' else 'cpu')

clip_model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(device)
clip_processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')

resolved_yolo_model = str(yolo_weights_path) if yolo_weights_path.exists() else yolo_fallback_model
detector = YOLO(resolved_yolo_model)


@app.get('/health')
def health() -> dict[str, str]:
    return {'status': 'ok'}


@app.get('/detector-status')
def detector_status() -> dict[str, Any]:
    return {
        'device': yolo_device,
        'configured_weights': str(yolo_weights_path),
        'active_model': resolved_yolo_model,
        'using_trained_weights': yolo_weights_path.exists(),
        'confidence_threshold': detection_threshold,
    }


@app.get('/dogs')
def list_dogs() -> dict[str, Any]:
    with closing(get_db()) as conn:
        rows = conn.execute('SELECT id, name, dog_hash, created_at FROM dogs ORDER BY id DESC').fetchall()
    return {
        'dogs': [
            {'id': row['id'], 'name': row['name'], 'dog_hash': row['dog_hash'], 'created_at': row['created_at']}
            for row in rows
        ]
    }


@app.post('/process-dog/')
async def process_dog(file: UploadFile = File(...)) -> dict[str, str]:
    image = await load_image(file)
    embedding = compute_embedding(image)
    dog_hash = hash_embedding(embedding)
    return {'dog_hash': dog_hash}


@app.post('/analyze-frame/')
async def analyze_frame(file: UploadFile = File(...)) -> dict[str, Any]:
    image = await load_image(file)
    detections = detect_dogs(image)

    db_dogs = fetch_dog_embeddings()
    result: list[dict[str, Any]] = []

    for detection in detections:
        box = detection['bbox']
        crop = crop_image(image, box)
        embedding = compute_embedding(crop)
        dog_hash = hash_embedding(embedding)
        match = best_match(embedding, db_dogs)

        known = bool(match and match['similarity'] >= match_threshold)
        result.append(
            {
                'bbox': box,
                'score': detection['score'],
                'dog_hash': dog_hash,
                'known': known,
                'match_name': match['name'] if known else None,
                'match_similarity': round(float(match['similarity']), 4) if match else None,
                'recommend_add': not known,
            }
        )

    return {
        'frame_size': {'width': image.width, 'height': image.height},
        'detections': result,
    }


@app.post('/dogs/add-from-frame/')
async def add_dog_from_frame(
    file: UploadFile = File(...),
    name: str = Form(...),
    x: float = Form(...),
    y: float = Form(...),
    width: float = Form(...),
    height: float = Form(...),
) -> dict[str, Any]:
    image = await load_image(file)
    bbox = {
        'x': max(0.0, x),
        'y': max(0.0, y),
        'width': max(1.0, width),
        'height': max(1.0, height),
    }
    crop = crop_image(image, bbox)
    embedding = compute_embedding(crop)
    dog_hash = hash_embedding(embedding)

    embedding_blob = embedding.astype(np.float32).tobytes()
    try:
        with closing(get_db()) as conn:
            cursor = conn.execute(
                'INSERT INTO dogs (name, dog_hash, embedding) VALUES (?, ?, ?)',
                (name.strip(), dog_hash, embedding_blob),
            )
            conn.commit()
            dog_id = cursor.lastrowid
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail='Dog name already exists') from exc

    return {'id': dog_id, 'name': name.strip(), 'dog_hash': dog_hash}


async def load_image(file: UploadFile) -> Image.Image:
    contents = await file.read()
    try:
        return Image.open(io.BytesIO(contents)).convert('RGB')
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail='Invalid image file') from exc


def detect_dogs(image: Image.Image) -> list[dict[str, Any]]:
    frame = np.array(image)
    prediction = detector.predict(source=frame, conf=detection_threshold, device=yolo_device, verbose=False)[0]

    class_names = prediction.names
    boxes = prediction.boxes

    detections: list[dict[str, Any]] = []
    for box in boxes:
        class_id = int(box.cls.item()) if box.cls is not None else 0
        class_name = str(class_names[class_id]).lower() if class_id in class_names else ''

        if not should_keep_class(class_name, class_names):
            continue

        score = float(box.conf.item()) if box.conf is not None else 0.0
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        detections.append(
            {
                'bbox': {
                    'x': max(0.0, float(x1)),
                    'y': max(0.0, float(y1)),
                    'width': max(1.0, float(x2 - x1)),
                    'height': max(1.0, float(y2 - y1)),
                },
                'score': round(score, 4),
            }
        )

    return detections


def should_keep_class(class_name: str, class_names: dict[int, str]) -> bool:
    normalized = class_name.replace('-', ' ').replace('_', ' ')
    if 'dog' in normalized:
        return True

    # Custom single-class dog-face models may label class 0 with generic text.
    if len(class_names) == 1:
        only_name = next(iter(class_names.values())).lower().replace('-', ' ').replace('_', ' ')
        return any(token in only_name for token in ('dog', 'face'))

    return False


def crop_image(image: Image.Image, bbox: dict[str, float]) -> Image.Image:
    x = int(max(0, bbox['x']))
    y = int(max(0, bbox['y']))
    w = int(max(1, bbox['width']))
    h = int(max(1, bbox['height']))
    right = min(image.width, x + w)
    bottom = min(image.height, y + h)
    return image.crop((x, y, right, bottom))


def compute_embedding(image: Image.Image) -> np.ndarray:
    inputs = clip_processor(images=image, return_tensors='pt')
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        embedding = clip_model.get_image_features(**inputs)

    embedding = torch.nn.functional.normalize(embedding, dim=-1)
    return embedding.detach().cpu().numpy()[0]


def hash_embedding(embedding: np.ndarray) -> str:
    return hashlib.sha256(embedding.astype(np.float32).tobytes()).hexdigest()


def fetch_dog_embeddings() -> list[dict[str, Any]]:
    with closing(get_db()) as conn:
        rows = conn.execute('SELECT id, name, dog_hash, embedding FROM dogs').fetchall()

    db_items: list[dict[str, Any]] = []
    for row in rows:
        db_items.append(
            {
                'id': row['id'],
                'name': row['name'],
                'dog_hash': row['dog_hash'],
                'embedding': np.frombuffer(row['embedding'], dtype=np.float32),
            }
        )
    return db_items


def best_match(embedding: np.ndarray, db_dogs: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not db_dogs:
        return None

    emb = embedding.astype(np.float32)
    emb_norm = np.linalg.norm(emb) + 1e-12

    best: dict[str, Any] | None = None
    for dog in db_dogs:
        db_emb = dog['embedding']
        similarity = float(np.dot(emb, db_emb) / (emb_norm * (np.linalg.norm(db_emb) + 1e-12)))
        if best is None or similarity > best['similarity']:
            best = {'id': dog['id'], 'name': dog['name'], 'dog_hash': dog['dog_hash'], 'similarity': similarity}

    return best
