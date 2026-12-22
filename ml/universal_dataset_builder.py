"""
ml/universal_dataset_builder.py — build the universal (tile_emb, query_emb, label) dataset.

The universal classifier answers one question for ANY challenge type:
    "Does this tile match the challenge query?"

Feature vector per sample:
    tile_emb  (768)  — CLIP image embedding of the tile (ViT-L-14)
    query_emb (768)  — CLIP embedding of challenge text or reference image
    product   (768)  — elementwise tile_emb * query_emb (interaction features)
    Total: 2304 dimensions

Sources of training data:
  1. External datasets (from external_data_importer.py)
       Each image has a class label. Positive = query matches class. Negative = doesn't.
  2. Live step_logs (from step_logger.py)
       Accepted/rejected steps from real captcha runs.

Usage:
    python -m ml.universal_dataset_builder
"""
import os
import sys
import json
import time
import numpy as np

import ctypes as _ctypes
for _dll in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
    try:
        _ctypes.CDLL(f"C:/Windows/System32/{_dll}")
    except OSError:
        pass

import torch
import open_clip

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import pickle

from .config import (STEP_LOGS_DIR, EXTERNAL_DATA_DIR, UNIVERSAL_DATASET_PATH,
                     UNIVERSAL_EMBED_CACHE, CLIP_DIM, FEATURE_DIM)
from .tile_extractor import extract_tiles_from_file

# ── CLIP (shared singleton) ───────────────────────────────────────────────────

_model = _tokenizer = _preprocess = None


def _load_clip():
    global _model, _tokenizer, _preprocess
    if _model is None:
        print("[UNIDATA]: Loading CLIP ViT-L-14…")
        _model, _, _preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="laion2b_s32b_b82k"
        )
        _model.eval()
        _tokenizer = open_clip.get_tokenizer("ViT-L-14")
        print("[UNIDATA]: CLIP ready.")


def _embed_image(pil) -> np.ndarray:
    t = _preprocess(pil).unsqueeze(0)
    with torch.no_grad():
        f = _model.encode_image(t)
        f = f / f.norm(dim=-1, keepdim=True)
    return f.squeeze(0).cpu().numpy().astype(np.float32)


def _embed_text(text: str) -> np.ndarray:
    tokens = _tokenizer([text])
    with torch.no_grad():
        f = _model.encode_text(tokens)
        f = f / f.norm(dim=-1, keepdim=True)
    return f.squeeze(0).cpu().numpy().astype(np.float32)


def _make_feature(tile_emb: np.ndarray, query_emb: np.ndarray) -> np.ndarray:
    """Concatenate tile_emb, query_emb, and their elementwise product → 1536-dim."""
    return np.concatenate([tile_emb, query_emb, tile_emb * query_emb])


# ── Query templates per class name ────────────────────────────────────────────

def _query_variants(class_name: str) -> list[str]:
    """Generate several natural-language query variants for a class name."""
    n = class_name.lower().strip()
    return [
        f"click on {n}",
        f"select {n}",
        f"click on a {n}",
        f"select all {n}",
        f"a photo of a {n}",
        f"a photo of {n}",
    ]


# ── Source 1: External datasets ───────────────────────────────────────────────

def _load_external_embeddings() -> dict[str, np.ndarray]:
    """Load all pre-computed embedding caches from external_data/."""
    all_embs: dict[str, np.ndarray] = {}
    for fname in os.listdir(EXTERNAL_DATA_DIR):
        if not fname.endswith("_embeddings.pkl"):
            continue
        path = os.path.join(EXTERNAL_DATA_DIR, fname)
        with open(path, "rb") as f:
            dataset_embs: dict[str, np.ndarray] = pickle.load(f)
        for cls, embs in dataset_embs.items():
            if cls in all_embs:
                all_embs[cls] = np.vstack([all_embs[cls], embs])
            else:
                all_embs[cls] = embs
        print(f"[UNIDATA]: Loaded {fname} — {sum(len(v) for v in dataset_embs.values())} embeddings")
    return all_embs


def _build_from_external(all_embs: dict[str, np.ndarray],
                          negatives_per_positive: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """
    For each (class, image_emb) pair, build:
      - positive: feature(tile_emb, query_emb_matching_class)  → label 1
      - negative: feature(tile_emb, query_emb_other_class) × N → label 0

    Uses one random query variant per sample to increase diversity.
    """
    _load_clip()
    classes = sorted(all_embs.keys())
    # Pre-compute one query embedding per class (randomly rotated per sample later)
    class_query_embs: dict[str, list[np.ndarray]] = {}
    print("[UNIDATA]: Embedding class queries…")
    for cls in classes:
        variants = _query_variants(cls)
        class_query_embs[cls] = [_embed_text(v) for v in variants]

    X_list, y_list = [], []
    rng = np.random.default_rng(42)

    for pos_cls, tile_embs in all_embs.items():
        n = len(tile_embs)
        print(f"  {pos_cls}: {n} tiles…", end="", flush=True)
        neg_classes = [c for c in classes if c != pos_cls]

        for i, tile_emb in enumerate(tile_embs):
            # Positive: pick a random query variant for this class
            q_emb = class_query_embs[pos_cls][i % len(class_query_embs[pos_cls])]
            X_list.append(_make_feature(tile_emb, q_emb))
            y_list.append(1)

            # Negatives: pick N random other classes
            neg_cls_sample = rng.choice(neg_classes,
                                        size=min(negatives_per_positive, len(neg_classes)),
                                        replace=False)
            for neg_cls in neg_cls_sample:
                q_neg = class_query_embs[neg_cls][i % len(class_query_embs[neg_cls])]
                X_list.append(_make_feature(tile_emb, q_neg))
                y_list.append(0)

        print(f" done.")

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    pos = int(y.sum())
    print(f"[UNIDATA]: External data — {len(y)} samples ({pos} pos, {len(y)-pos} neg)")
    return X, y


# ── Source 2: Live step logs ──────────────────────────────────────────────────

def _delete_unusable_logs(min_age_s: int = 3600) -> None:
    """
    Delete step logs that can never be trained on (rejected, never finalized, old
    label format, or no prompt text): the JSON, grid PNG and reference PNG.
    Recent files are kept, because a scraper that is still running may not have
    recorded their verdict yet.
    """
    pages = 0
    for fname in os.listdir(STEP_LOGS_DIR):
        if not fname.endswith(".json"):
            continue
        json_path = os.path.join(STEP_LOGS_DIR, fname)
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            continue

        if (meta.get("label_version", 1) >= 2 and meta.get("outcome") == "accepted"
                and meta.get("challenge_text")):
            continue
        if time.time() - os.path.getmtime(json_path) < min_age_s:
            continue

        base = json_path[:-len(".json")]
        for path in (f"{base}.png", f"{base}_ref.png", json_path):
            if os.path.exists(path):
                os.remove(path)
        pages += 1

    if pages:
        print(f"[UNIDATA]: Deleted {pages} unusable step logs.")


def _build_from_step_logs() -> tuple[np.ndarray, np.ndarray]:
    """
    Build training samples from real captcha step logs.
    Only pages of challenges hCaptcha accepted are used: their clicked tiles are
    the answer (1) and unclicked tiles are not (0). Failed challenges are skipped
    because the verdict doesn't say which page or tile was wrong.
    """
    from PIL import Image

    # Embeddings of a finalized step never change, so cache them per log_id and only
    # run CLIP on logs added since the last build.
    try:
        with open(UNIVERSAL_EMBED_CACHE, "rb") as f:
            cache: dict = pickle.load(f)
    except Exception:
        cache = {}
    new_embedded = 0

    X_list, y_list = [], []
    logs_processed = 0

    for fname in sorted(os.listdir(STEP_LOGS_DIR)):
        if not fname.endswith(".json"):
            continue
        json_path = os.path.join(STEP_LOGS_DIR, fname)
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            continue

        if meta.get("label_version", 1) < 2 or meta.get("outcome") != "accepted":
            continue

        png_path = os.path.join(STEP_LOGS_DIR, f"{meta['log_id']}.png")
        if not os.path.exists(png_path):
            continue

        challenge_text = meta.get("challenge_text", "")
        if not challenge_text:
            continue

        cached = cache.get(meta["log_id"])
        if cached is not None and cached[0].shape == (9, CLIP_DIM) and cached[1].shape == (CLIP_DIM,):
            tile_embs, query_emb = cached
        else:
            tiles = extract_tiles_from_file(png_path)
            if len(tiles) != 9:
                continue
            _load_clip()
            # Query embedding: use reference image if available (image-image mode),
            # otherwise fall back to challenge text embedding
            is_img_mode = meta.get("is_image_mode", False)
            ref_png_path = os.path.join(STEP_LOGS_DIR, f"{meta['log_id']}_ref.png")
            if is_img_mode and os.path.exists(ref_png_path):
                query_emb = _embed_image(Image.open(ref_png_path).convert("RGB"))
            else:
                query_emb = _embed_text(challenge_text)
            tile_embs = np.stack([_embed_image(t) for t in tiles])
            cache[meta["log_id"]] = (tile_embs, query_emb)
            new_embedded += 1
            if new_embedded % 25 == 0:
                with open(UNIVERSAL_EMBED_CACHE, "wb") as f:
                    pickle.dump(cache, f)

        clicked = set(meta.get("clicked_tiles") or [])
        for tile_idx in range(9):
            X_list.append(_make_feature(tile_embs[tile_idx], query_emb))
            y_list.append(1 if (tile_idx + 1) in clicked else 0)

        logs_processed += 1

    if new_embedded:
        with open(UNIVERSAL_EMBED_CACHE, "wb") as f:
            pickle.dump(cache, f)
        print(f"[UNIDATA]: Embedded {new_embedded} new steps (rest from cache).")

    if not X_list:
        print("[UNIDATA]: No step log samples found.")
        return np.empty((0, FEATURE_DIM), np.float32), np.empty(0, np.int32)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    pos = int(y.sum())
    print(f"[UNIDATA]: Step logs - {logs_processed} steps -> {len(y)} samples ({pos} pos, {len(y)-pos} neg)")
    return X, y


# ── Main builder ──────────────────────────────────────────────────────────────

def build_universal_dataset(negatives_per_positive: int = 3) -> int:
    """
    Build and save the universal dataset from all available sources.
    Returns total sample count.
    """
    X_parts, y_parts = [], []

    # Source 1: external datasets (if embeddings have been pre-computed)
    all_external = _load_external_embeddings()
    if all_external:
        X_ext, y_ext = _build_from_external(all_external, negatives_per_positive)
        if len(y_ext) > 0:
            X_parts.append(X_ext)
            y_parts.append(y_ext)

    # Source 2: live step logs
    _delete_unusable_logs()
    X_live, y_live = _build_from_step_logs()
    if len(y_live) > 0:
        X_parts.append(X_live)
        y_parts.append(y_live)

    if not X_parts:
        print("[UNIDATA]: No data found. Run external_data_importer.py first.")
        return 0

    X = np.vstack(X_parts).astype(np.float32)
    y = np.concatenate(y_parts).astype(np.int32)

    np.savez_compressed(UNIVERSAL_DATASET_PATH, X=X, y=y)
    pos = int(y.sum())
    print(f"\n[UNIDATA]: Saved {len(y)} samples ({pos} pos, {len(y)-pos} neg) -> {UNIVERSAL_DATASET_PATH}")
    return len(y)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    build_universal_dataset(negatives_per_positive=n)
