"""Tests for the leak-free HAM10000 pipeline in train_corrected.py."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

import train_corrected as tc

COUNTS = {"akiec": 12, "bcc": 15, "bkl": 25, "df": 8, "mel": 25, "nv": 120, "vasc": 8}


def fake_meta(seed=0):
    """HAM10000-like metadata: several images per lesion, imbalanced classes."""
    rng = np.random.default_rng(seed)
    rows, k = [], 0
    for dx, n_lesions in COUNTS.items():
        for l in range(n_lesions):
            for _ in range(rng.integers(1, 4)):
                rows.append(dict(lesion_id=f"HAM_{dx}_{l}", image_id=f"ISIC_{k:07d}", dx=dx))
                k += 1
    meta = pd.DataFrame(rows)
    meta["label"] = meta["dx"].map({c: i for i, c in enumerate(tc.CLASSES)})
    return meta


def test_lesion_split_has_no_shared_lesions():
    train, val, test = tc.lesion_split(fake_meta())
    for a, b in [(train, val), (train, test), (val, test)]:
        assert not set(a["lesion_id"]) & set(b["lesion_id"])
    assert len(train) + len(val) + len(test) == len(fake_meta())


def test_lesion_split_keeps_every_class_in_test():
    _, _, test = tc.lesion_split(fake_meta())
    assert set(test["dx"]) == set(COUNTS)


def test_oversampling_touches_only_training_rows():
    train, val, test = tc.lesion_split(fake_meta())
    bal = tc.oversample_train(train, per_class=50)
    assert bal["label"].value_counts().eq(50).all()
    assert set(bal["image_id"]) <= set(train["image_id"])
    assert not set(bal["image_id"]) & set(test["image_id"])


def test_original_notebook_method_leaks():
    """Documents the bug: oversample-then-split puts test copies in training."""
    meta = fake_meta()
    parts = [resample(g, replace=True, n_samples=500, random_state=42)
             for _, g in meta.groupby("label")]
    balanced = pd.concat(parts)
    tr, te = train_test_split(balanced, test_size=0.25, random_state=42)
    leaked = te["image_id"].isin(set(tr["image_id"])).mean()
    assert leaked > 0.8


@pytest.mark.slow
def test_run_end_to_end_on_synthetic_images(tmp_path, monkeypatch):
    meta = fake_meta()
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rng = np.random.default_rng(1)
    for iid, lab in zip(meta["image_id"], meta["label"]):
        a = (rng.random((40, 40, 3)) * 80).astype(np.uint8)
        a[..., lab % 3] += 120
        Image.fromarray(a).save(img_dir / f"{iid}.jpg")
    meta[["lesion_id", "image_id", "dx"]].to_csv(tmp_path / "HAM10000_metadata.csv", index=False)
    monkeypatch.chdir(tmp_path)
    m = tc.run(str(tmp_path), epochs=1, per_class=20, out_model=str(tmp_path / "m.keras"))
    for key in ("accuracy", "balanced_accuracy", "macro_f1", "melanoma_recall"):
        assert 0.0 <= m[key] <= 1.0
    assert (tmp_path / "results.json").exists()
