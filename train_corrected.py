"""
Leak-free training and evaluation for HAM10000 skin-lesion classification.

Why this exists
---------------
FINAL_YEAR_PROJECT.ipynb oversampled every class to 6,500 images *with
replacement* and only THEN split into train/test. Copies of the same photo
therefore ended up on both sides of the split. The 11,375-image test set (more
than the 10,015 images in the whole dataset) was mostly duplicates of training
images, so the reported 96-99% accuracy measures memorisation, not diagnosis.
HAM10000 also contains several photos of the same lesion (`lesion_id`), which
must stay on the same side of the split for the same reason.

This script:
  1. splits by lesion_id (no lesion in more than one split), stratified by class,
  2. balances ONLY the training split (or uses class weights),
  3. picks the epoch on a validation split and touches the test split once,
  4. reports balanced accuracy, macro-F1 and melanoma recall alongside accuracy,
     because 67% of images are benign nevi: always answering "nv" already
     scores 67% accuracy.

Usage (e.g. in a Kaggle notebook with the HAM10000 dataset attached):
    python train_corrected.py --data /kaggle/input/skin-cancer-lesions-inzip
"""

import argparse
import json
import os
from glob import glob

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils import resample
from tensorflow.keras import layers, models

SEED = 42
SIZE = 64
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def load_metadata(data_dir: str) -> pd.DataFrame:
    meta = pd.read_csv(glob(os.path.join(data_dir, "**", "HAM10000_metadata.csv"),
                            recursive=True)[0])
    paths = {os.path.splitext(os.path.basename(p))[0]: p
             for p in glob(os.path.join(data_dir, "**", "*.jpg"), recursive=True)}
    meta["path"] = meta["image_id"].map(paths)
    meta = meta.dropna(subset=["path"]).reset_index(drop=True)
    meta["label"] = meta["dx"].map({c: i for i, c in enumerate(CLASSES)})
    return meta


def lesion_split(meta: pd.DataFrame):
    """~70/15/15 split with every lesion_id in exactly one part."""
    outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    trval_idx, test_idx = next(outer.split(meta, meta["label"], meta["lesion_id"]))
    trval = meta.iloc[trval_idx]
    inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    tr_idx, val_idx = next(inner.split(trval, trval["label"], trval["lesion_id"]))
    train, val, test = trval.iloc[tr_idx], trval.iloc[val_idx], meta.iloc[test_idx]
    for a, b in [(train, val), (train, test), (val, test)]:
        assert not set(a["lesion_id"]) & set(b["lesion_id"]), "lesion leak!"
    return train, val, test


def oversample_train(train: pd.DataFrame, per_class: int) -> pd.DataFrame:
    parts = [resample(g, replace=len(g) < per_class, n_samples=per_class, random_state=SEED)
             for _, g in train.groupby("label")]
    return pd.concat(parts).sample(frac=1, random_state=SEED)


def load_images(df: pd.DataFrame) -> np.ndarray:
    cache = {}
    out = np.empty((len(df), SIZE, SIZE, 3), dtype=np.float32)
    for i, p in enumerate(df["path"]):
        if p not in cache:
            cache[p] = np.asarray(Image.open(p).convert("RGB").resize((SIZE, SIZE)),
                                  dtype=np.float32) / 255.0
        out[i] = cache[p]
    return out


def build_model() -> tf.keras.Model:
    return models.Sequential([
        layers.Input(shape=(SIZE, SIZE, 3)),
        # Augmentation matters even more once duplicates are only in training.
        layers.RandomFlip("horizontal_and_vertical", seed=SEED),
        layers.RandomRotation(0.2, seed=SEED),
        layers.RandomZoom(0.1, seed=SEED),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.4),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(len(CLASSES), activation="softmax"),
    ])


def run(data_dir: str, epochs: int = 30, per_class: int = 2000,
        out_model: str = "skin_cancer_cnn.keras") -> dict:
    """Train on leak-free splits and return held-out test metrics."""
    tf.keras.utils.set_random_seed(SEED)

    meta = load_metadata(data_dir)
    train, val, test = lesion_split(meta)
    print(f"Images  train={len(train)}  val={len(val)}  test={len(test)}  "
          f"(lesions never shared between splits)")
    train_bal = oversample_train(train, per_class)

    x_tr, y_tr = load_images(train_bal), train_bal["label"].to_numpy()
    x_val, y_val = load_images(val), val["label"].to_numpy()
    x_te, y_te = load_images(test), test["label"].to_numpy()

    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=epochs,
              batch_size=64, callbacks=[
                  tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                                   restore_best_weights=True),
                  tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2,
                                                       factor=0.5)])

    pred = model.predict(x_te, verbose=0).argmax(1)
    labels = list(range(len(CLASSES)))
    mel = CLASSES.index("mel")
    metrics = {
        "accuracy": float((pred == y_te).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_te, pred)),
        "macro_f1": float(f1_score(y_te, pred, average="macro", labels=labels, zero_division=0)),
        "melanoma_recall": float(((pred == mel) & (y_te == mel)).sum() / max(1, (y_te == mel).sum())),
        "majority_baseline": float((y_te == CLASSES.index("nv")).mean()),
    }
    print("\n=== Held-out test set (unseen lesions) ===")
    for k, v in metrics.items():
        print(f"{k:<18}: {v:.4f}")
    print()
    print(classification_report(y_te, pred, labels=labels, target_names=CLASSES,
                                digits=3, zero_division=0))
    print(confusion_matrix(y_te, pred, labels=labels))
    model.save(out_model)
    with open("results.json", "w") as f:
        json.dump({k: round(v, 4) for k, v in metrics.items()}, f, indent=2)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with HAM10000 images + metadata")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--per_class", type=int, default=2000,
                    help="training images per class after oversampling")
    args = ap.parse_args()
    run(args.data, args.epochs, args.per_class)

if __name__ == "__main__":
    main()
