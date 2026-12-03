"""
ml/universal_trainer.py — train the universal tile-match classifier.

Loads the universal dataset built by universal_dataset_builder.py and trains
a two-layer MLP on (tile_emb, query_emb, elementwise_product) → P(match).

One model for all challenge types. Dynamic challenges are handled naturally
because the query_emb encodes the challenge meaning via CLIP text embeddings.

Usage:
    python -m ml.universal_trainer
"""
import os
import sys
import shutil
import pickle
import numpy as np

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report

from .config import UNIVERSAL_DATASET_PATH, UNIVERSAL_MODEL_PATH, MIN_SAMPLES_PER_CLASS


def train_universal() -> bool:
    """
    Train and save the universal classifier.
    Returns True if a model was saved.
    """
    if not os.path.exists(UNIVERSAL_DATASET_PATH):
        print("[TRAIN]: No universal dataset found. Run universal_dataset_builder.py first.")
        return False

    data = np.load(UNIVERSAL_DATASET_PATH)
    X = data["X"]
    y = data["y"]

    pos = int(y.sum())
    neg = int((y == 0).sum())
    print(f"[TRAIN]: Universal dataset — {pos} pos, {neg} neg ({len(y)} total)")

    if pos < MIN_SAMPLES_PER_CLASS or neg < MIN_SAMPLES_PER_CLASS:
        print(f"[TRAIN]: Not enough data (need >= {MIN_SAMPLES_PER_CLASS} per class).")
        return False

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    print(f"[TRAIN]: Train={len(y_train)}, Val={len(y_val)}")

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(512, 128),
            activation="relu",
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
            verbose=False,
        )),
    ])

    print("[TRAIN]: Fitting MLP(512-128-1)...")
    pipe.fit(X_train, y_train)

    probs = pipe.predict_proba(X_val)[:, 1]
    auc   = roc_auc_score(y_val, probs)
    preds = (probs >= 0.5).astype(int)
    print(f"[TRAIN]: Val ROC-AUC = {auc:.4f}")
    print(classification_report(y_val, preds, target_names=["no-match", "match"]))

    if os.path.exists(UNIVERSAL_MODEL_PATH):
        shutil.copy2(UNIVERSAL_MODEL_PATH, UNIVERSAL_MODEL_PATH.replace(".pkl", ".prev.pkl"))

    with open(UNIVERSAL_MODEL_PATH, "wb") as f:
        pickle.dump({
            "model":   pipe,
            "n_pos":   pos,
            "n_neg":   neg,
            "val_auc": auc,
        }, f)
    print(f"[TRAIN]: Universal model saved -> {UNIVERSAL_MODEL_PATH}")
    return True


if __name__ == "__main__":
    train_universal()
