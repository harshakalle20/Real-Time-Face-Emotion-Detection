import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

from src.config import (
    BATCH_SIZE,
    DATA_CSV,
    EPOCHS,
    IMG_SIZE,
    MODEL_H5_PATH,
    NUM_CLASSES,
    PLOTS_DIR,
)
from src.model import build_cnn
from src.preprocess import get_train_generator


def _load_dataset(csv_path=DATA_CSV):
    if not os.path.isfile(csv_path) or os.path.getsize(csv_path) == 0:
        raise FileNotFoundError(
            f"FER2013 data is missing or empty: {csv_path}. "
            "Provide the real FER2013 CSV before training."
        )

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.lower()
    required_columns = {"emotion", "pixels"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"FER2013 CSV is missing required columns: {missing}.")
    if df.empty:
        raise ValueError(f"FER2013 CSV contains no training rows: {csv_path}.")

    numeric_labels = pd.to_numeric(df["emotion"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(numeric_labels).all():
        raise ValueError("Emotion labels must be integers from 0 through 6.")
    if not np.equal(numeric_labels, np.floor(numeric_labels)).all():
        raise ValueError("Emotion labels must be integers from 0 through 6.")

    labels = numeric_labels.astype(np.int32)
    if np.any(labels < 0) or np.any(labels >= NUM_CLASSES):
        raise ValueError("Emotion labels must be integers from 0 through 6.")

    expected_pixels = IMG_SIZE * IMG_SIZE
    image_rows = np.empty((len(df), expected_pixels), dtype=np.float32)
    for row_index, pixel_text in enumerate(df["pixels"], start=2):
        if not isinstance(pixel_text, str) or not pixel_text.strip():
            raise ValueError(f"Pixel data is missing in CSV row {row_index}.")

        pixels = np.fromstring(pixel_text, sep=" ", dtype=np.float32)
        if pixels.size != expected_pixels:
            raise ValueError(
                f"CSV row {row_index} has {pixels.size} pixel values; "
                f"expected {expected_pixels}."
            )
        if not np.isfinite(pixels).all() or np.any(pixels < 0) or np.any(pixels > 255):
            raise ValueError(
                f"Pixel values in CSV row {row_index} must be finite values from 0 to 255."
            )
        image_rows[row_index - 2] = pixels

    images = image_rows.reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
    if "usage" not in df.columns:
        if np.any(np.bincount(labels, minlength=NUM_CLASSES) < 2):
            raise ValueError(
                "Each emotion needs at least two rows for a stratified train/validation split."
            )
        X_train, X_val, y_train, y_val = train_test_split(
            images,
            labels,
            test_size=0.2,
            random_state=42,
            stratify=labels,
        )
    else:
        usage = df["usage"].astype(str).str.strip().str.casefold()
        train_mask = usage.eq("training").to_numpy()
        validation_mask = usage.eq("publictest").to_numpy()
        if not train_mask.any() or not validation_mask.any():
            raise ValueError(
                "FER2013 Usage must include both Training and PublicTest rows."
            )
        if len(np.unique(labels[train_mask])) != NUM_CLASSES:
            raise ValueError("FER2013 Training rows must include all seven emotions.")

        X_train, X_val = images[train_mask], images[validation_mask]
        y_train, y_val = labels[train_mask], labels[validation_mask]

    return (
        X_train,
        X_val,
        to_categorical(y_train, num_classes=NUM_CLASSES),
        to_categorical(y_val, num_classes=NUM_CLASSES),
    )


def train():
    X_train, X_val, y_train, y_val = _load_dataset()
    os.makedirs(os.path.dirname(MODEL_H5_PATH), exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    model = build_cnn()
    train_gen = get_train_generator()
    callbacks = [
        ModelCheckpoint(
            MODEL_H5_PATH,
            save_best_only=True,
            monitor="val_accuracy",
            mode="max",
            verbose=1,
        ),
        EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
        ),
    ]

    history = model.fit(
        train_gen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    plt.figure(figsize=(10, 4))
    plt.plot(history.history["accuracy"], label="Train Acc")
    plt.plot(history.history["val_accuracy"], label="Val Acc")
    plt.title("CNN Training History")
    plt.legend()
    plt.savefig(os.path.join(PLOTS_DIR, "training_history.png"))
    plt.close()
    print(f"Trained model saved to: {MODEL_H5_PATH}")


if __name__ == "__main__":
    train()
