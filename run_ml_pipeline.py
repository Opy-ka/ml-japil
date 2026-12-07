"""
Runner End-to-End Pipeline ML Smart Parking Alignment & Monitoring System.

Menjalankan secara berurutan:
1. prepare_dataset -> membersihkan EXIF, center-crop 224x224, stratified split 70/15/15
2. train           -> transfer learning MobileNetV2 + fine-tuning ringan
3. evaluate        -> evaluasi pada held-out test set + confusion matrix
"""

from ml.evaluate import evaluate
from ml.prepare_dataset import prepare_dataset
from ml.train import train


def main() -> None:
    print("[1/3] Mempersiapkan dataset...")
    prepare_dataset()

    print("\n[2/3] Melatih model MobileNetV2...")
    train()

    print("\n[3/3] Mengevaluasi model pada test set...")
    evaluate()

    print("\n=== PIPELINE ML SELESAI ===")


if __name__ == "__main__":
    main()
