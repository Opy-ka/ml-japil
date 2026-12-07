"""
Tahap 2 Pipeline ML: Training Model Klasifikasi Kondisi Parkir (MobileNetV2 Transfer Learning).

Fitur utama:
- Menggunakan MobileNetV2 (pretrained ImageNet) yang ringan untuk inferensi CPU di laptop.
- Menggunakan Keras Rescaling(1/127.5, offset=-1) tanpa Lambda layer agar model `.keras`
  aman dimuat ulang di berbagai versi Keras/TensorFlow.
- Menangani ketidakseimbangan kelas dengan `class_weight="balanced"`.
- Augmentasi gambar konservatif (horizontal flip, rotasi kecil, zoom, brightness/contrast)
  agar tidak merusak makna arah/posisi parkir.
- Training 2 tahap: (1) Feature Extraction, (2) Fine-tuning ringan dengan BatchNorm tetap frozen.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

from ml.config import (
    ARTIFACTS_DIR,
    BATCH_SIZE,
    CLASS_DISPLAY_LABELS,
    CLASS_NAMES,
    DATA_SPLIT_DIR,
    FINE_TUNE_AT_LAYER,
    FINE_TUNE_EPOCHS,
    FINE_TUNE_LR,
    IMG_SIZE,
    INITIAL_EPOCHS,
    INITIAL_LR,
    LABELS_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    TRAINING_CURVES_PATH,
)


def set_seeds(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_datasets():
    train_dir = DATA_SPLIT_DIR / "train"
    val_dir = DATA_SPLIT_DIR / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            "Folder split dataset belum tersedia. Jalankan `python -m ml.prepare_dataset` terlebih dahulu."
        )

    train_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=RANDOM_SEED,
    )
    val_ds = keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    # Hitung class_weight dari distribusi label train
    y_train = np.concatenate([y.numpy() for _, y in train_ds], axis=0)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CLASS_NAMES)),
        y=y_train,
    )
    class_weight = {int(i): float(w) for i, w in enumerate(weights)}

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=autotune)
    val_ds = val_ds.cache().prefetch(buffer_size=autotune)

    return train_ds, val_ds, class_weight


def build_model(num_classes: int) -> tuple[keras.Model, keras.Model]:
    inputs = keras.Input(shape=(*IMG_SIZE, 3), name="image_input")

    # Augmentasi hanya aktif saat training=True
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.06),
            layers.RandomZoom(0.10),
            layers.RandomBrightness(0.15),
            layers.RandomContrast(0.15),
        ],
        name="data_augmentation",
    )

    x = data_augmentation(inputs)
    # Normalisasi sesuai MobileNetV2: [0, 255] -> [-1, 1]
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_rescale")(x)

    base_model = keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.30, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="smart_parking_mobilenetv2")
    return model, base_model


def save_training_curves(hist_stage1: dict, hist_stage2: dict) -> None:
    acc = hist_stage1.get("accuracy", []) + hist_stage2.get("accuracy", [])
    val_acc = hist_stage1.get("val_accuracy", []) + hist_stage2.get("val_accuracy", [])
    loss = hist_stage1.get("loss", []) + hist_stage2.get("loss", [])
    val_loss = hist_stage1.get("val_loss", []) + hist_stage2.get("val_loss", [])
    split_epoch = len(hist_stage1.get("accuracy", []))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(acc, label="Train Accuracy")
    axes[0].plot(val_acc, label="Val Accuracy")
    if split_epoch > 0 and hist_stage2:
        axes[0].axvline(split_epoch - 1, color="gray", linestyle="--", label="Start Fine-Tune")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(loss, label="Train Loss")
    axes[1].plot(val_loss, label="Val Loss")
    if split_epoch > 0 and hist_stage2:
        axes[1].axvline(split_epoch - 1, color="gray", linestyle="--", label="Start Fine-Tune")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sparse Categorical Crossentropy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    TRAINING_CURVES_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(TRAINING_CURVES_PATH, dpi=150)
    plt.close(fig)


def train() -> keras.Model:
    set_seeds()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, class_weight = load_datasets()
    print("Class weights (balanced):", {CLASS_NAMES[k]: round(v, 3) for k, v in class_weight.items()})

    model, base_model = build_model(num_classes=len(CLASS_NAMES))

    # --- TAHAP 1: Feature Extraction ---
    print("\n=== TAHAP 1: Feature Extraction (Backbone Frozen) ===")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=INITIAL_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks_stage1 = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=INITIAL_EPOCHS,
        class_weight=class_weight,
        callbacks=callbacks_stage1,
        verbose=1,
    )

    # --- TAHAP 2: Fine-Tuning Ringan ---
    print("\n=== TAHAP 2: Fine-Tuning Ringan ===")
    base_model.trainable = True
    for i, layer in enumerate(base_model.layers):
        if i < FINE_TUNE_AT_LAYER or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks_stage2 = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        class_weight=class_weight,
        callbacks=callbacks_stage2,
        verbose=1,
    )

    # Simpan metadata label untuk dipakai inference & dashboard
    label_metadata = {
        "class_names": CLASS_NAMES,
        "display_labels": CLASS_DISPLAY_LABELS,
        "img_size": list(IMG_SIZE),
    }
    LABELS_PATH.write_text(json.dumps(label_metadata, indent=2), encoding="utf-8")

    save_training_curves(history1.history, history2.history)
    print(f"\nModel terbaik disimpan di : {MODEL_PATH}")
    print(f"Metadata label disimpan di: {LABELS_PATH}")
    print(f"Grafik training disimpan  : {TRAINING_CURVES_PATH}")
    return model


if __name__ == "__main__":
    train()
