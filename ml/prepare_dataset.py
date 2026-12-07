"""
Tahap 1 Pipeline ML: Persiapan & Pembersihan Dataset.

Fungsi script ini:
1. Membaca seluruh gambar dari folder dataset mentah (`samsung japil/Dataset/`).
2. Memperbaiki orientasi EXIF secara otomatis (`ImageOps.exif_transpose`) agar
   gambar dari HP tidak terputar 90 derajat.
3. Mengonversi ke RGB dan melakukan center-crop ke rasio 1:1 lalu resize ke IMG_SIZE
   (224x224) sehingga tidak ada distorsi rasio aspek antara foto landscape (1024x768)
   dan portrait (3000x4000).
4. Membagi dataset secara stratified (70% train / 15% val / 15% test) ke `data/splits/`.
5. Menyimpan laporan statistik & peringatan kualitas data ke `artifacts/dataset_report.json`.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

from ml.config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    DATA_SPLIT_DIR,
    DATASET_REPORT_PATH,
    IMG_SIZE,
    RANDOM_SEED,
    RAW_DATASET_DIR,
    SPLIT_RATIOS,
)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def preprocess_and_save(src_path: Path, dst_path: Path, target_size: tuple[int, int]) -> tuple[int, int]:
    """Buka gambar, perbaiki EXIF, center-crop & resize tanpa distorsi, lalu simpan sebagai JPEG."""
    with Image.open(src_path) as img:
        img = ImageOps.exif_transpose(img)
        orig_size = img.size
        img = img.convert("RGB")
        # ImageOps.fit melakukan center-crop agar rasio aspek tetap terjaga
        img = ImageOps.fit(img, target_size, method=Image.Resampling.LANCZOS)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst_path, format="JPEG", quality=92)
    return orig_size


def prepare_dataset() -> dict:
    if not RAW_DATASET_DIR.exists():
        raise FileNotFoundError(f"Folder dataset mentah tidak ditemukan: {RAW_DATASET_DIR}")

    all_paths: list[Path] = []
    all_labels: list[str] = []
    class_counts: dict[str, int] = {}
    resolution_summary: dict[str, dict[str, int]] = {}
    corrupt_files: list[str] = []

    for cls in CLASS_NAMES:
        cls_dir = RAW_DATASET_DIR / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Folder kelas tidak ditemukan: {cls_dir}")

        files = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )
        valid_files: list[Path] = []
        res_counter: Counter[str] = Counter()

        for f in files:
            try:
                with Image.open(f) as im:
                    im = ImageOps.exif_transpose(im)
                    res_counter[f"{im.size[0]}x{im.size[1]}"] += 1
                valid_files.append(f)
            except Exception as exc:
                corrupt_files.append(f"{f}: {exc}")

        class_counts[cls] = len(valid_files)
        resolution_summary[cls] = dict(res_counter)
        all_paths.extend(valid_files)
        all_labels.extend([cls] * len(valid_files))

    if not all_paths:
        raise RuntimeError("Tidak ada file gambar valid ditemukan di dataset.")

    train_ratio, val_ratio, test_ratio = SPLIT_RATIOS
    temp_ratio = val_ratio + test_ratio

    # Stratified split: train vs (val + test)
    x_train, x_temp, y_train, y_temp = train_test_split(
        all_paths,
        all_labels,
        test_size=temp_ratio,
        stratify=all_labels,
        random_state=RANDOM_SEED,
    )

    # Stratified split: val vs test
    relative_test_ratio = test_ratio / temp_ratio
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=relative_test_ratio,
        stratify=y_temp,
        random_state=RANDOM_SEED,
    )

    # Bersihkan folder split lama agar tidak ada sisa file
    if DATA_SPLIT_DIR.exists():
        shutil.rmtree(DATA_SPLIT_DIR)

    splits = {
        "train": list(zip(x_train, y_train)),
        "val": list(zip(x_val, y_val)),
        "test": list(zip(x_test, y_test)),
    }

    split_summary: dict[str, dict[str, int]] = {}
    for split_name, items in splits.items():
        counter: Counter[str] = Counter()
        for src_path, cls in items:
            dst_path = DATA_SPLIT_DIR / split_name / cls / f"{src_path.stem}.jpg"
            preprocess_and_save(src_path, dst_path, IMG_SIZE)
            counter[cls] += 1
        split_summary[split_name] = {cls: counter[cls] for cls in CLASS_NAMES}

    # Deteksi potensi peringatan data (imbalance & perbedaan resolusi antar kelas)
    warnings: list[str] = []
    max_c, min_c = max(class_counts.values()), min(class_counts.values())
    if min_c > 0 and (max_c / min_c) >= 1.5:
        warnings.append(
            f"Class imbalance terdeteksi (max={max_c}, min={min_c}). "
            "Training akan otomatis menerapkan class_weight."
        )

    res_sets = [set(v.keys()) for v in resolution_summary.values()]
    if any(r != res_sets[0] for r in res_sets[1:]):
        warnings.append(
            "Resolusi/orientasi gambar mentah berbeda antar kelas "
            "(mis. 1024x768 vs 3000x4000). Center-crop ke 224x224 telah diterapkan, "
            "namun disarankan menambah foto langsung dari ESP32-CAM untuk semua kelas "
            "agar model tidak bias terhadap sumber kamera."
        )

    report = {
        "raw_dataset_dir": str(RAW_DATASET_DIR),
        "split_dir": str(DATA_SPLIT_DIR),
        "img_size": list(IMG_SIZE),
        "total_images": len(all_paths),
        "class_counts": class_counts,
        "resolution_summary": resolution_summary,
        "splits": split_summary,
        "corrupt_files": corrupt_files,
        "warnings": warnings,
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== PERSIAPAN DATASET SELESAI ===")
    print(f"Total gambar valid : {report['total_images']}")
    print(f"Distribusi kelas   : {class_counts}")
    for split_name, counts in split_summary.items():
        print(f"  - {split_name:5s}: {counts} (total={sum(counts.values())})")
    if warnings:
        print("\n[PERINGATAN DATA]")
        for w in warnings:
            print(f"  * {w}")
    print(f"\nLaporan disimpan di: {DATASET_REPORT_PATH}")
    return report


if __name__ == "__main__":
    prepare_dataset()
