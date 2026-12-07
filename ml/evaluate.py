"""
Tahap 3 Pipeline ML: Evaluasi Model pada Data Uji Terpisah (Held-Out Test Set).

Menghasilkan:
- Accuracy, Precision, Recall, F1-score (per kelas, macro, weighted)
- Confusion Matrix dalam bentuk JSON (`artifacts/evaluation_metrics.json`)
  dan gambar heatmap (`artifacts/confusion_matrix.png`)
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow import keras

from ml.config import (
    BATCH_SIZE,
    CLASS_DISPLAY_LABELS,
    CLASS_NAMES,
    CONFUSION_MATRIX_PATH,
    DATA_SPLIT_DIR,
    IMG_SIZE,
    METRICS_PATH,
    MODEL_PATH,
)


def evaluate() -> dict:
    test_dir = DATA_SPLIT_DIR / "test"
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan di {MODEL_PATH}. Jalankan `python -m ml.train` terlebih dahulu."
        )
    if not test_dir.exists():
        raise FileNotFoundError(
            f"Folder test set tidak ditemukan di {test_dir}. Jalankan `python -m ml.prepare_dataset` terlebih dahulu."
        )

    model = keras.models.load_model(MODEL_PATH)
    test_ds = keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    y_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))

    # Plot confusion matrix
    display_names = [CLASS_DISPLAY_LABELS[c] for c in CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=display_names,
        yticklabels=display_names,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - Test Set (Accuracy: {acc * 100:.2f}%)")
    ax.set_xlabel("Prediksi Model")
    ax.set_ylabel("Label Sebenarnya")
    fig.tight_layout()
    CONFUSION_MATRIX_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CONFUSION_MATRIX_PATH, dpi=150)
    plt.close(fig)

    metrics = {
        "test_samples": int(len(y_true)),
        "test_accuracy": acc,
        "classification_report": report_dict,
        "confusion_matrix": {
            "labels": CLASS_NAMES,
            "matrix": cm.tolist(),
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("=== HASIL EVALUASI TEST SET ===")
    print(f"Jumlah sampel uji : {len(y_true)}")
    print(f"Test Accuracy     : {acc * 100:.2f}%\n")
    print(report_text)
    print("Confusion Matrix (baris=aktual, kolom=prediksi):")
    print(cm)
    print(f"\nMetrik disimpan di          : {METRICS_PATH}")
    print(f"Confusion matrix disimpan di: {CONFUSION_MATRIX_PATH}")
    return metrics


if __name__ == "__main__":
    evaluate()
