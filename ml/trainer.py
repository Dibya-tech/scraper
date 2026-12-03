"""
ml/trainer.py — train a binary LogisticRegression classifier per challenge key.

Usage:
    python -m ml.trainer               # train all keys that have enough data
    python -m ml.trainer coffee        # only keys containing 'coffee'

For each challenge key, loads the .npz dataset built by dataset_builder.py
and trains a scikit-learn LogisticRegression on CLIP embeddings.

Design notes (architecture + tech-debt):
  - LogisticRegression on 512-dim L2-normalised features is fast, interpretable,
    and rarely overfits on small datasets (< 500 samples).
  - Each classifier is scoped to one challenge key — no shared weights.
    This keeps classifiers independent and site-agnostic: a 'coffee shop'
    classifier trained on wanhai.com will work on any other site using the same
    challenge type without retraining the model.
  - Models are stored as .pkl files in models/ so the main solver can load them
    at startup without any training overhead.
  - Tech-debt note: label noise is inherent (hCaptcha accepts 1-2 wrong tiles),
    so the classifier may learn some noisy positives. Revisit with a noise-robust
    loss (e.g. symmetric cross-entropy) once per-key sample counts > 1000.
"""
import os
import sys
import pickle
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

from .config import DATASETS_DIR, MODELS_DIR, MIN_SAMPLES_PER_CLASS


def _safe_name(key: str) -> str:
    return key.replace(" ", "_").replace("/", "-")


def train_classifier(key: str) -> bool:
    """
    Train and save a classifier for one challenge key.
    Returns True if a model was saved, False otherwise.
    """
    npz_path = os.path.join(DATASETS_DIR, f"{_safe_name(key)}.npz")
    if not os.path.exists(npz_path):
        print(f"[TRAIN]: No dataset for '{key}'.")
        return False

    data = np.load(npz_path)
    X = data["X"]
    y = data["y"]

    pos = int(y.sum())
    neg = int((y == 0).sum())
    print(f"[TRAIN]: '{key}' — {pos} pos, {neg} neg ({len(y)} total)")

    if pos < MIN_SAMPLES_PER_CLASS or neg < MIN_SAMPLES_PER_CLASS:
        print(f"[TRAIN]: Skipping '{key}' — need >= {MIN_SAMPLES_PER_CLASS} samples per class "
              f"(have {pos} pos, {neg} neg).")
        return False

    # Pipeline: StandardScaler + L2-regularised logistic regression.
    # class_weight='balanced' compensates for the natural pos/neg imbalance
    # in captcha steps (typically ~3 positives out of 9 tiles = 1:2 ratio).
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=42,
        )),
    ])

    # Cross-validation on small datasets (skip if < 50 samples)
    if len(y) >= 50:
        scores = cross_val_score(pipe, X, y, cv=min(5, pos, neg), scoring="roc_auc")
        print(f"[TRAIN]: CV ROC-AUC = {scores.mean():.3f} ± {scores.std():.3f}")

    pipe.fit(X, y)

    pkl_path = os.path.join(MODELS_DIR, f"{_safe_name(key)}.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump({"key": key, "model": pipe, "n_pos": pos, "n_neg": neg}, f)

    print(f"[TRAIN]: Saved model → {pkl_path}")
    return True


def train_all(key_filter: str | None = None) -> list[str]:
    """Train classifiers for all challenge keys that have enough data."""
    trained = []
    for fname in os.listdir(DATASETS_DIR):
        if not fname.endswith(".npz") or fname == "universal_dataset.npz":
            continue
        key = fname[:-4].replace("_", " ")
        if key_filter and key_filter.lower() not in key.lower():
            continue
        if train_classifier(key):
            trained.append(key)
    return trained


if __name__ == "__main__":
    kf = sys.argv[1] if len(sys.argv) > 1 else None
    result = train_all(key_filter=kf)
    if result:
        print(f"\n[TRAIN]: Trained classifiers for: {result}")
    else:
        print("\n[TRAIN]: No classifiers trained — not enough data yet.")
