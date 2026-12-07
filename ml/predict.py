"""
Tahap 4 Pipeline ML: Modul Inferensi Reusable (untuk CLI, ESP32-CAM, dan Dashboard Streamlit).

Contoh penggunaan CLI:
  python -m ml.predict --image "samsung japil/Dataset/parkir_sesuai/20261207_170147.jpg"
  python -m ml.predict --esp32-url "http://192.168.1.50/capture"
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import requests
from PIL import Image, ImageOps
from tensorflow import keras

from ml.config import (
    ALERT_CLASSES,
    CLASS_DISPLAY_LABELS,
    CLASS_NAMES,
    IMG_SIZE,
    LABELS_PATH,
    MODEL_PATH,
)


class ParkingClassifier:
    """Wrapper inferensi yang konsisten dengan preprocessing saat training."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        labels_path: Path = LABELS_PATH,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model belum ada di {model_path}. Jalankan pipeline training terlebih dahulu."
            )
        self.model = keras.models.load_model(model_path)

        if labels_path.exists():
            meta = json.loads(labels_path.read_text(encoding="utf-8"))
            self.class_names: list[str] = meta.get("class_names", CLASS_NAMES)
            self.display_labels: dict[str, str] = meta.get("display_labels", CLASS_DISPLAY_LABELS)
            self.img_size: tuple[int, int] = tuple(meta.get("img_size", IMG_SIZE))
        else:
            self.class_names = list(CLASS_NAMES)
            self.display_labels = dict(CLASS_DISPLAY_LABELS)
            self.img_size = IMG_SIZE

    def preprocess_pil(self, image: Image.Image) -> np.ndarray:
        """Terapkan preprocessing identik dengan tahap prepare_dataset."""
        img = ImageOps.exif_transpose(image).convert("RGB")
        img = ImageOps.fit(img, self.img_size, method=Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.float32)
        return np.expand_dims(arr, axis=0)

    def predict_pil(self, image: Image.Image) -> dict:
        batch = self.preprocess_pil(image)
        probs = self.model.predict(batch, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        pred_class = self.class_names[pred_idx]
        confidence = float(probs[pred_idx])
        is_alert = pred_class in ALERT_CLASSES

        return {
            "class_name": pred_class,
            "display_label": self.display_labels.get(pred_class, pred_class),
            "confidence": confidence,
            "is_alert": is_alert,
            "status": "PERINGATAN" if is_alert else "NORMAL",
            "probabilities": {
                cls: float(probs[i]) for i, cls in enumerate(self.class_names)
            },
        }

    def predict_file(self, image_path: str | Path) -> dict:
        with Image.open(image_path) as img:
            return self.predict_pil(img)

    def predict_from_esp32(self, capture_url: str, timeout: float = 5.0) -> tuple[Image.Image, dict]:
        """Ambil frame dari endpoint `/capture` ESP32-CAM lalu klasifikasikan."""
        url = capture_url.rstrip("/")
        if not url.endswith("/capture"):
            url = f"{url}/capture"
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        image = Image.open(io.BytesIO(resp.content))
        image = ImageOps.exif_transpose(image).convert("RGB")
        result = self.predict_pil(image)
        return image, result


def main() -> None:
    parser = argparse.ArgumentParser(description="Prediksi kondisi parkir dari gambar atau ESP32-CAM.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Path ke file gambar lokal.")
    group.add_argument("--esp32-url", type=str, help="URL ESP32-CAM (mis. http://192.168.1.50/capture).")
    args = parser.parse_args()

    classifier = ParkingClassifier()
    if args.image:
        result = classifier.predict_file(args.image)
    else:
        _, result = classifier.predict_from_esp32(args.esp32_url)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
