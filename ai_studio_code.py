import zipfile
from pathlib import Path

ROOT = Path("digitvision-ai")
ZIP_PATH = Path("digitvision-ai.zip")

FILES = {
    ".gitignore": r'''
# Python
__pycache__/
*.py[cod]
*$py.class
*.egg-info/
.venv/
venv/
env/

# Environment & Local DB
.env
*.db
*.sqlite
*.sqlite3

# MNIST Dataset Cache (downloaded automatically on training)
backend/data/
data/MNIST/

# Node / Frontend
frontend/node_modules/
frontend/dist/
frontend/.vite/
npm-debug.log*

# OS / IDE
.DS_Store
Thumbs.db
.vscode/
.idea/
'''.lstrip("\n"),

    ".env.example": r'''
# Backend Configuration
HOST=0.0.0.0
PORT=8000
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
SAVED_MODELS_DIR=./saved_models
DATA_DIR=./data
DB_PATH=./digitvision.db
MAX_UPLOAD_SIZE_MB=5

# Frontend Configuration (frontend/.env)
VITE_API_URL=http://localhost:8000
'''.lstrip("\n"),

    "render.yaml": r'''
services:
  - type: web
    name: digitvision-ai-backend
    runtime: python
    rootDir: backend
    buildCommand: pip install -r requirements.txt
    startCommand: uvicorn main:app --host 0.0.0.0 --port $PORT
    healthCheckPath: /api/health
    disk:
      name: digitvision-storage
      mountPath: /var/data
      sizeGB: 1
    envVars:
      - key: PYTHON_VERSION
        value: 3.11.9
      - key: DB_PATH
        value: /var/data/digitvision.db
      - key: DATA_DIR
        value: /var/data/mnist_data
      - key: SAVED_MODELS_DIR
        value: ./saved_models
      - key: CORS_ORIGINS
        value: https://digitvision-ai.onrender.com

  - type: web
    name: digitvision-ai-frontend
    runtime: static
    rootDir: frontend
    buildCommand: npm install && npm run build
    staticPublishPath: dist
    routes:
      - type: rewrite
        source: /*
        destination: /index.html
    envVars:
      - key: VITE_API_URL
        value: https://digitvision-ai-backend.onrender.com
'''.lstrip("\n"),

    "backend/saved_models/.gitkeep": "",
    "screenshots/.gitkeep": "",
    "frontend/src/assets/.gitkeep": "",

    "backend/requirements.txt": r'''
fastapi==0.115.6
uvicorn[standard]==0.34.0
python-multipart==0.0.20
pydantic==2.10.4
torch==2.5.1
torchvision==0.20.1
numpy==2.2.1
pillow==11.1.0
scikit-learn==1.6.1
matplotlib==3.10.0
'''.lstrip("\n"),

    "backend/models/__init__.py": r'''
from .mlp_model import MNIST_MLP, count_parameters

__all__ = ["MNIST_MLP", "count_parameters"]
'''.lstrip("\n"),

    "backend/models/mlp_model.py": r'''
import torch
import torch.nn as nn


class MNIST_MLP(nn.Module):
    """
    Lightweight PyTorch Multilayer Perceptron for MNIST handwritten digit classification.
    Architecture: 784 -> 256 (ReLU) -> 128 (ReLU) -> 10
    """

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
'''.lstrip("\n"),

    "backend/services/__init__.py": r'''
from .database import (
    delete_all_predictions,
    get_prediction_activity,
    get_predictions,
    get_total_predictions,
    init_db,
    insert_prediction,
)
from .prediction import PredictionService
from .preprocessing import preprocess_image_bytes

__all__ = [
    "init_db",
    "insert_prediction",
    "get_predictions",
    "get_total_predictions",
    "get_prediction_activity",
    "delete_all_predictions",
    "preprocess_image_bytes",
    "PredictionService",
]
'''.lstrip("\n"),

    "backend/services/database.py": r'''
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "digitvision.db"


def get_db_path() -> Path:
    env_path = os.getenv("DB_PATH")
    if env_path:
        path = Path(env_path)
    else:
        path = DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def get_connection() -> Generator[sqlite3.Connection, None, None]:
    conn = sqlite3.connect(str(get_db_path()), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                predicted_digit INTEGER NOT NULL,
                confidence REAL NOT NULL,
                input_type TEXT NOT NULL,
                processing_time REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_digit ON predictions(predicted_digit)"
        )


def insert_prediction(
    predicted_digit: int,
    confidence: float,
    input_type: str,
    processing_time: float,
) -> Dict[str, Any]:
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (predicted_digit, confidence, input_type, processing_time, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (predicted_digit, round(confidence, 2), input_type, round(processing_time, 2), created_at),
        )
        record_id = cursor.lastrowid

    return {
        "id": record_id,
        "predicted_digit": predicted_digit,
        "confidence": round(confidence, 2),
        "input_type": input_type,
        "processing_time": round(processing_time, 2),
        "created_at": created_at,
    }


def get_predictions(
    digit: Optional[int] = None,
    input_type: Optional[str] = None,
    search: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    query = "SELECT id, predicted_digit, confidence, input_type, processing_time, created_at FROM predictions WHERE 1=1"
    params: List[Any] = []

    if digit is not None:
        query += " AND predicted_digit = ?"
        params.append(digit)

    if input_type in ("canvas", "upload"):
        query += " AND input_type = ?"
        params.append(input_type)

    if search:
        term = f"%{search.strip()}%"
        query += " AND (CAST(predicted_digit AS TEXT) LIKE ? OR LOWER(input_type) LIKE ? OR CAST(id AS TEXT) LIKE ?)"
        params.extend([term, term.lower(), term])

    query += " ORDER BY datetime(created_at) DESC, id DESC"

    if limit is not None and limit > 0:
        query += " LIMIT ?"
        params.append(limit)

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


def get_total_predictions() -> int:
    with get_connection() as conn:
        row = conn.execute("SELECT COUNT(*) AS count FROM predictions").fetchone()
        return int(row["count"]) if row else 0


def get_prediction_activity(days: int = 14) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                substr(created_at, 1, 10) AS date,
                COUNT(*) AS count,
                ROUND(AVG(confidence), 2) AS avg_confidence
            FROM predictions
            GROUP BY substr(created_at, 1, 10)
            ORDER BY date ASC
            LIMIT ?
            """,
            (days,),
        ).fetchall()
        return [dict(row) for row in rows]


def delete_all_predictions() -> int:
    with get_connection() as conn:
        cursor = conn.execute("DELETE FROM predictions")
        return cursor.rowcount
'''.lstrip("\n"),

    "backend/services/preprocessing.py": r'''
import base64
import io
from typing import Tuple

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

try:
    RESAMPLE_LANCZOS = Image.Resampling.LANCZOS
except AttributeError:
    RESAMPLE_LANCZOS = Image.LANCZOS


class ImagePreprocessingError(ValueError):
    """Raised when an uploaded or drawn image cannot be preprocessed safely."""


def _composite_alpha_on_white(image: Image.Image) -> Image.Image:
    """
    If image has transparency (RGBA, LA, or palette transparency), composite onto
    a white background before converting to grayscale so transparent canvas strokes
    do not turn black.
    """
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(white_bg, rgba)
        return composited.convert("L")
    return ImageOps.exif_transpose(image).convert("L")


def _detect_and_align_polarity(gray_np: np.ndarray) -> np.ndarray:
    """
    MNIST digits are white foreground (255) on black background (0).
    Inspect border pixels to detect light vs dark background without blindly inverting.
    """
    h, w = gray_np.shape
    border_pixels = np.concatenate(
        [
            gray_np[0, :],
            gray_np[h - 1, :],
            gray_np[:, 0],
            gray_np[:, w - 1],
        ]
    )
    border_median = float(np.median(border_pixels))

    if border_median > 127.0:
        return 255.0 - gray_np
    return gray_np


def preprocess_image_bytes(image_bytes: bytes) -> Tuple[torch.Tensor, str]:
    """
    Preprocess raw image bytes into a normalized (1, 1, 28, 28) PyTorch tensor
    aligned with MNIST training statistics, plus a base64 PNG preview of the 28x28 input.
    """
    if not image_bytes:
        raise ImagePreprocessingError("Empty image payload received.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(image_bytes)) as img:
            gray_img = _composite_alpha_on_white(img)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImagePreprocessingError(f"Invalid or corrupted image file: {exc}") from exc

    gray_np = np.asarray(gray_img, dtype=np.float32)
    aligned = _detect_and_align_polarity(gray_np)

    h, w = aligned.shape
    border = np.concatenate([aligned[0, :], aligned[h - 1, :], aligned[:, 0], aligned[:, w - 1]])
    bg_level = float(np.percentile(border, 85))
    cleaned = np.clip(aligned - bg_level, 0.0, 255.0)

    max_val = float(cleaned.max())
    if max_val < 15.0:
        raise ImagePreprocessingError(
            "No digit detected in the image. Please draw or upload a clear digit (0-9)."
        )

    cleaned = (cleaned / max_val) * 255.0

    mask = cleaned > 25.0
    if not np.any(mask):
        raise ImagePreprocessingError("Image appears blank after preprocessing.")

    ys, xs = np.where(mask)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())

    cropped = cleaned[y_min : y_max + 1, x_min : x_max + 1]
    crop_h, crop_w = cropped.shape

    scale = 20.0 / max(crop_h, crop_w)
    new_w = max(1, int(round(crop_w * scale)))
    new_h = max(1, int(round(crop_h * scale)))

    crop_pil = Image.fromarray(cropped.astype(np.uint8), mode="L")
    resized_pil = crop_pil.resize((new_w, new_h), resample=RESAMPLE_LANCZOS)
    resized_np = np.asarray(resized_pil, dtype=np.float32)

    canvas = np.zeros((28, 28), dtype=np.float32)
    y_offset = (28 - new_h) // 2
    x_offset = (28 - new_w) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized_np

    total_mass = float(canvas.sum())
    if total_mass > 0:
        y_coords, x_coords = np.indices((28, 28))
        com_y = float((y_coords * canvas).sum() / total_mass)
        com_x = float((x_coords * canvas).sum() / total_mass)
        shift_y = int(round(14.0 - com_y))
        shift_x = int(round(14.0 - com_x))

        nz_y, nz_x = np.where(canvas > 0)
        shift_y = max(-int(nz_y.min()), min(27 - int(nz_y.max()), shift_y))
        shift_x = max(-int(nz_x.min()), min(27 - int(nz_x.max()), shift_x))

        if shift_y != 0 or shift_x != 0:
            shifted = np.zeros_like(canvas)
            shifted[nz_y + shift_y, nz_x + shift_x] = canvas[nz_y, nz_x]
            canvas = shifted

    preview_img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="L")
    preview_buf = io.BytesIO()
    preview_img.save(preview_buf, format="PNG")
    preview_b64 = "data:image/png;base64," + base64.b64encode(preview_buf.getvalue()).decode("ascii")

    tensor = torch.from_numpy(canvas / 255.0).unsqueeze(0).unsqueeze(0)
    tensor = (tensor - MNIST_MEAN) / MNIST_STD

    return tensor, preview_b64
'''.lstrip("\n"),

    "backend/services/prediction.py": r'''
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from models.mlp_model import MNIST_MLP, count_parameters
from services.preprocessing import preprocess_image_bytes

BASE_DIR = Path(__file__).resolve().parent.parent


def get_saved_models_dir() -> Path:
    env_dir = os.getenv("SAVED_MODELS_DIR")
    if env_dir:
        return Path(env_dir)
    return BASE_DIR / "saved_models"


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is requested before a trained model is loaded."""


class PredictionService:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[MNIST_MLP] = None
        self.model_loaded: bool = False
        self.load_error: Optional[str] = None
        self.load_model()

    @property
    def weights_path(self) -> Path:
        return get_saved_models_dir() / "mnist_mlp.pth"

    @property
    def metrics_path(self) -> Path:
        return get_saved_models_dir() / "training_metrics.json"

    @property
    def confusion_matrix_path(self) -> Path:
        return get_saved_models_dir() / "confusion_matrix.json"

    @property
    def model_trained(self) -> bool:
        return self.weights_path.exists()

    @property
    def metrics_available(self) -> bool:
        return self.metrics_path.exists() and self.confusion_matrix_path.exists()

    def load_model(self) -> bool:
        self.model = None
        self.model_loaded = False
        self.load_error = None

        if not self.weights_path.exists():
            self.load_error = (
                f"Model weights not found at {self.weights_path}. "
                "Run 'python training/train.py' to train the PyTorch MLP."
            )
            return False

        try:
            model = MNIST_MLP().to(self.device)
            state_dict = torch.load(
                self.weights_path,
                map_location=self.device,
                weights_only=True,
            )
            model.load_state_dict(state_dict)
            model.eval()
            self.model = model
            self.model_loaded = True
            return True
        except Exception as exc:
            self.load_error = f"Failed to load PyTorch model weights: {exc}"
            self.model = None
            self.model_loaded = False
            return False

    def get_parameter_count(self) -> int:
        if self.model is not None:
            return count_parameters(self.model)
        return count_parameters(MNIST_MLP())

    def get_metrics(self) -> Optional[Dict[str, Any]]:
        if not self.metrics_available:
            return None

        with open(self.metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        with open(self.confusion_matrix_path, "r", encoding="utf-8") as f:
            cm_data = json.load(f)

        metrics["trained"] = True
        metrics["confusion_matrix"] = cm_data
        return metrics

    def predict(self, image_bytes: bytes) -> Dict[str, Any]:
        if not self.model_loaded or self.model is None:
            raise ModelNotLoadedError(
                self.load_error
                or "PyTorch MLP model is not loaded. Train the model first."
            )

        start = time.perf_counter()

        input_tensor, preview_b64 = preprocess_image_bytes(image_bytes)
        input_tensor = input_tensor.to(self.device)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

        elapsed_ms = (time.perf_counter() - start) * 1000.0

        predicted_digit = int(max(range(10), key=lambda i: probs[i]))
        confidence = float(probs[predicted_digit] * 100.0)

        probability_list: List[Dict[str, Any]] = [
            {
                "digit": idx,
                "probability": round(float(prob), 6),
                "percentage": round(float(prob) * 100.0, 2),
            }
            for idx, prob in enumerate(probs)
        ]

        return {
            "predicted_digit": predicted_digit,
            "confidence": round(confidence, 2),
            "probabilities": probability_list,
            "processing_time": round(elapsed_ms, 2),
            "processed_preview": preview_b64,
        }
'''.lstrip("\n"),

    "backend/training/__init__.py": "# Training package for DigitVision AI\n",

    "backend/training/train.py": r'''
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from models.mlp_model import MNIST_MLP, count_parameters


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, List[int], List[int]]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += images.size(0)

            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())

    avg_loss = total_loss / total
    accuracy = (correct / total) * 100.0
    return avg_loss, accuracy, all_targets, all_preds


def save_diagnostic_plots(
    output_dir: Path,
    epoch_history: List[Dict[str, float]],
    cm: np.ndarray,
) -> None:
    epochs = [item["epoch"] for item in epoch_history]
    train_acc = [item["train_accuracy"] for item in epoch_history]
    test_acc = [item["test_accuracy"] for item in epoch_history]
    train_loss = [item["train_loss"] for item in epoch_history]
    test_loss = [item["test_loss"] for item in epoch_history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, train_acc, marker="o", color="#4361EE", label="Train Accuracy")
    axes[0].plot(epochs, test_acc, marker="s", color="#16A36A", label="Test Accuracy")
    axes[0].set_title("Accuracy per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_loss, marker="o", color="#4361EE", label="Train Loss")
    axes[1].plot(epochs, test_loss, marker="s", color="#D69E36", label="Test Loss")
    axes[1].set_title("Loss per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("CrossEntropy Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    fig_cm, ax_cm = plt.subplots(figsize=(6.5, 5.5))
    im = ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_title("MNIST Confusion Matrix (Test Split)")
    ax_cm.set_xlabel("Predicted Label")
    ax_cm.set_ylabel("True Label")
    ax_cm.set_xticks(range(10))
    ax_cm.set_yticks(range(10))
    fig_cm.colorbar(im, ax=ax_cm)
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig_cm)


def train_model(
    epochs: int = 5,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    data_dir: Path = BACKEND_DIR / "data",
    output_dir: Path = BACKEND_DIR / "saved_models",
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"[DigitVision AI] Starting MNIST MLP training on device: {device}")
    print(f"[DigitVision AI] Config -> epochs={epochs}, batch_size={batch_size}, lr={learning_rate}")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    train_dataset = datasets.MNIST(
        root=str(data_dir), train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root=str(data_dir), train=False, download=True, transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = MNIST_MLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    epoch_history: List[Dict[str, float]] = []
    start_time = time.perf_counter()

    final_targets: List[int] = []
    final_preds: List[int] = []
    final_train_loss = 0.0
    final_train_acc = 0.0
    final_test_loss = 0.0
    final_test_acc = 0.0

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += images.size(0)

        train_loss = running_loss / total
        train_accuracy = (correct / total) * 100.0
        test_loss, test_accuracy, targets, preds = evaluate(model, test_loader, criterion, device)
        epoch_duration = time.perf_counter() - epoch_start

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_accuracy": round(train_accuracy, 2),
            "test_loss": round(test_loss, 4),
            "test_accuracy": round(test_accuracy, 2),
            "duration_seconds": round(epoch_duration, 2),
        }
        epoch_history.append(epoch_record)

        final_targets = targets
        final_preds = preds
        final_train_loss = train_loss
        final_train_acc = train_accuracy
        final_test_loss = test_loss
        final_test_acc = test_accuracy

        print(
            f"Epoch [{epoch}/{epochs}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_accuracy:.2f}% | "
            f"Test Loss: {test_loss:.4f} | Test Acc: {test_accuracy:.2f}% "
            f"({epoch_duration:.1f}s)"
        )

    total_duration = time.perf_counter() - start_time

    cm = confusion_matrix(final_targets, final_preds, labels=list(range(10)))
    per_class_accuracy = []
    for digit in range(10):
        row_total = int(cm[digit].sum())
        correct_digit = int(cm[digit, digit])
        acc = (correct_digit / row_total * 100.0) if row_total > 0 else 0.0
        per_class_accuracy.append(
            {
                "digit": digit,
                "accuracy": round(acc, 2),
                "correct": correct_digit,
                "total": row_total,
            }
        )

    weights_path = output_dir / "mnist_mlp.pth"
    torch.save(model.state_dict(), weights_path)

    metrics_payload = {
        "model_name": "MNIST_MLP",
        "architecture": "784 -> 256 (ReLU) -> 128 (ReLU) -> 10",
        "train_accuracy": round(final_train_acc, 2),
        "test_accuracy": round(final_test_acc, 2),
        "train_loss": round(final_train_loss, 4),
        "test_loss": round(final_test_loss, 4),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "parameter_count": count_parameters(model),
        "training_duration_seconds": round(total_duration, 2),
        "device": str(device),
        "dataset_samples": {
            "train": len(train_dataset),
            "test": len(test_dataset),
            "total": len(train_dataset) + len(test_dataset),
        },
        "epoch_history": epoch_history,
        "per_class_accuracy": per_class_accuracy,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    with open(output_dir / "training_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    cm_payload = {
        "labels": list(range(10)),
        "matrix": cm.tolist(),
    }
    with open(output_dir / "confusion_matrix.json", "w", encoding="utf-8") as f:
        json.dump(cm_payload, f, indent=2)

    save_diagnostic_plots(output_dir, epoch_history, cm)

    print(f"\n[DigitVision AI] Training complete in {total_duration:.2f}s")
    print(f"[DigitVision AI] Saved weights: {weights_path}")
    print(f"[DigitVision AI] Saved metrics: {output_dir / 'training_metrics.json'}")
    print(f"[DigitVision AI] Saved confusion matrix: {output_dir / 'confusion_matrix.json'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a PyTorch Multilayer Perceptron on the MNIST 