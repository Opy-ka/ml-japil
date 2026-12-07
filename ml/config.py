"""Konfigurasi terpusat untuk pipeline ML Smart Parking Alignment & Monitoring System."""

from pathlib import Path

# Path utama proyek
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATASET_DIR = PROJECT_ROOT / "samsung japil" / "Dataset"
DATA_SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "parking_classifier.keras"
LABELS_PATH = ARTIFACTS_DIR / "class_names.json"
METRICS_PATH = ARTIFACTS_DIR / "evaluation_metrics.json"
CONFUSION_MATRIX_PATH = ARTIFACTS_DIR / "confusion_matrix.png"
TRAINING_CURVES_PATH = ARTIFACTS_DIR / "training_curves.png"
DATASET_REPORT_PATH = ARTIFACTS_DIR / "dataset_report.json"

# Kelas sesuai PRD (urut alfabetis agar konsisten dengan Keras image_dataset_from_directory)
CLASS_NAMES = [
    "menghalangi_jalur",
    "parkir_sesuai",
    "parkir_tidak_sejajar",
]

# Label tampilan yang ramah untuk dashboard / laporan
CLASS_DISPLAY_LABELS = {
    "parkir_sesuai": "Parkir Sesuai",
    "parkir_tidak_sejajar": "Parkir Tidak Sejajar",
    "menghalangi_jalur": "Menghalangi Jalur",
}

# Status peringatan untuk dashboard & indikator LED/Buzzer
ALERT_CLASSES = {"parkir_tidak_sejajar", "menghalangi_jalur"}

# Parameter preprocessing & split
IMG_SIZE = (224, 224)
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train, val, test
RANDOM_SEED = 42

# Parameter training (2 tahap: feature extraction + fine-tuning ringan)
BATCH_SIZE = 16
INITIAL_EPOCHS = 15
FINE_TUNE_EPOCHS = 10
INITIAL_LR = 1e-3
FINE_TUNE_LR = 1e-4
FINE_TUNE_AT_LAYER = 100  # MobileNetV2 memiliki 154 layer
