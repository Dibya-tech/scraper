"""
ml/inference.py — load the universal classifier and predict tile match probabilities.

The universal model answers one question for ANY challenge type:
    "Does this tile match the challenge query?"

It takes (tile_emb, query_emb) pairs as input, where:
    tile_emb  — CLIP image embedding (512-dim) of one tile
    query_emb — CLIP embedding (512-dim) of the challenge text or reference image

This replaces the old per-challenge-key classifiers completely.
"""
import os
import pickle
import numpy as np

from .config import (UNIVERSAL_MODEL_PATH, SCORE_BLEND_WEIGHT, FEATURE_DIM)

_universal_model = None
_universal_meta: dict = {}


def _load_universal_model():
    global _universal_model, _universal_meta
    if _universal_model is not None:
        return _universal_model
    if not os.path.exists(UNIVERSAL_MODEL_PATH):
        return None
    try:
        with open(UNIVERSAL_MODEL_PATH, "rb") as f:
            payload = pickle.load(f)
    except Exception as e:
        print(f"[ML]: Failed to load classifier ({e.__class__.__name__}): {e}")
        return None
    _universal_model = payload["model"]
    _universal_meta = payload
    n_pos = payload.get("n_pos", "?")
    n_neg = payload.get("n_neg", "?")
    auc   = payload.get("val_auc", "?")
    print(f"[ML]: Universal classifier loaded "
          f"(trained on {n_pos}pos/{n_neg}neg, val_auc={auc})")
    return _universal_model


def is_trained(_key=None) -> bool:
    """Return True if the universal classifier exists (key is ignored)."""
    return os.path.exists(UNIVERSAL_MODEL_PATH)


def predict_from_embeddings(
    tile_embeddings: np.ndarray,
    query_emb: np.ndarray | None,
    clip_scores: list[float] | None = None,
) -> list[float] | None:
    """
    Given a (9, 512) array of tile CLIP embeddings and a (512,) query embedding,
    return 9 probability scores (0.0–1.0) — one per tile.

    If clip_scores is provided, blends classifier output with existing CLIP
    scores: final = (1-w)*prob + w*clip_norm, where w = SCORE_BLEND_WEIGHT.

    Returns None if the universal model is not trained yet.
    """
    model = _load_universal_model()
    if model is None:
        return None
    if query_emb is None:
        return None

    # Build 2304-dim feature per tile: [tile_emb, query_emb, elementwise_product]
    q = query_emb.astype(np.float32)
    features = np.stack([
        np.concatenate([t.astype(np.float32), q, t.astype(np.float32) * q])
        for t in tile_embeddings
    ])  # (9, 1536)

    probs = model.predict_proba(features)[:, 1].tolist()

    if clip_scores is not None and SCORE_BLEND_WEIGHT > 0:
        c = np.array(clip_scores, dtype=np.float32)
        c_min, c_max = c.min(), c.max()
        if c_max > c_min:
            c_norm = ((c - c_min) / (c_max - c_min)).tolist()
        else:
            c_norm = [0.5] * len(clip_scores)
        probs = [
            (1 - SCORE_BLEND_WEIGHT) * p + SCORE_BLEND_WEIGHT * cn
            for p, cn in zip(probs, c_norm)
        ]

    return probs
