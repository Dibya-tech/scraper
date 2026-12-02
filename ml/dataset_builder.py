"""
ml/dataset_builder.py — build CLIP-embedding datasets from captured step logs.

Usage:
    python -m ml.dataset_builder           # build/update all challenge types
    python -m ml.dataset_builder coffee    # only keys containing 'coffee'

For each challenge_key with enough finalized logs, this script:
  1. Loads each step_log PNG and slices it into 9 tiles.
  2. Gets the CLIP ViT-L-14 embedding for every tile.
  3. Assigns a weak label per tile:
       accepted step  →  clicked tile  = positive (1)
                         unclicked     = negative (0)
       rejected step  →  clicked tile  = negative (0)
                         unclicked     = unlabeled (skip)
  4. Saves embeddings + labels to datasets/{challenge_key}.npz
"""
import os
import sys
import json
import numpy as np

# Pre-load System32 C++ runtime before conda's older msvcp140 is pulled in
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

from .config import STEP_LOGS_DIR, DATASETS_DIR, CLIP_DIM
from .tile_extractor import extract_tiles_from_file


def _load_clip():
    print("[DATASET]: Loading CLIP ViT-L-14…")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="laion2b_s32b_b82k"
    )
    model.eval()
    print("[DATASET]: CLIP ready.")
    return model, preprocess


def _embed_tiles(model, preprocess, tile_pils: list) -> np.ndarray:
    """Return (N, 768) float32 array of L2-normalised CLIP embeddings."""
    embeddings = []
    batch_size = 8
    for batch_start in range(0, len(tile_pils), batch_size):
        batch_end = min(batch_start + batch_size, len(tile_pils))
        batch_pils = tile_pils[batch_start:batch_end]
        try:
            with torch.no_grad():
                for pil in batch_pils:
                    t = preprocess(pil).unsqueeze(0)
                    feat = model.encode_image(t)
                    feat = feat / feat.norm(dim=-1, keepdim=True)
                    embeddings.append(feat.squeeze(0).cpu().numpy().astype(np.float32))
            if batch_end % 50 == 0 or batch_end == len(tile_pils):
                print(f"  [Embedded {batch_end}/{len(tile_pils)} tiles]", flush=True)
        except Exception as e:
            print(f"  [ERROR in batch {batch_start}-{batch_end}]: {e}", flush=True)
            raise
    return np.stack(embeddings) if embeddings else np.empty((0, CLIP_DIM), np.float32)


def build_datasets(key_filter: str | None = None) -> dict[str, int]:
    """
    Scan step_logs/ and build/update .npz datasets.

    Returns a dict: {challenge_key: total_samples_added}.
    """
    # Gather all finalized log entries grouped by challenge_key
    logs_by_key: dict[str, list[dict]] = {}
    for fname in sorted(os.listdir(STEP_LOGS_DIR)):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(STEP_LOGS_DIR, fname)
        try:
            with open(path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            continue

        if meta.get("outcome") is None:
            continue
        key = meta.get("challenge_key")
        if not key:
            continue
        if key_filter and key_filter.lower() not in key.lower():
            continue

        logs_by_key.setdefault(key, []).append(meta)

    if not logs_by_key:
        print("[DATASET]: No finalized logs found.")
        return {}

    model, preprocess = _load_clip()
    added: dict[str, int] = {}

    for key, entries in logs_by_key.items():
        print(f"\n[DATASET]: Processing '{key}' ({len(entries)} steps)…")
        X_list: list[np.ndarray] = []
        y_list: list[int] = []

        # Load existing dataset if present (incremental builds)
        npz_path = os.path.join(DATASETS_DIR, f"{_safe_name(key)}.npz")
        if os.path.exists(npz_path):
            prev = np.load(npz_path)
            X_list.append(prev["X"])
            y_list.extend(prev["y"].tolist())
            print(f"  Loaded existing {len(y_list)} samples.")

        new_count = 0
        for meta in entries:
            png_stem   = meta["log_id"]
            png_path   = os.path.join(STEP_LOGS_DIR, f"{png_stem}.png")
            if not os.path.exists(png_path):
                continue

            tiles = extract_tiles_from_file(png_path)
            if len(tiles) != 9:
                print(f"  [SKIP]: {png_stem} — only {len(tiles)} tiles extracted")
                continue

            embeddings = _embed_tiles(model, preprocess, tiles)  # (9, 512)

            clicked   = set(meta.get("clicked_tiles") or [])
            outcome   = meta["outcome"]  # "accepted" | "rejected"

            for tile_idx in range(9):
                tile_num = tile_idx + 1
                is_clicked = tile_num in clicked

                if outcome == "accepted":
                    label = 1 if is_clicked else 0
                elif outcome == "rejected":
                    if is_clicked:
                        label = 0  # clicked and wrong
                    else:
                        continue   # unclicked on rejected step = unlabeled, skip
                else:
                    continue

                X_list.append(embeddings[tile_idx:tile_idx + 1])
                y_list.append(label)
                new_count += 1

        if new_count == 0:
            print(f"  No new samples for '{key}'.")
            continue

        X = np.vstack(X_list).astype(np.float32)
        y = np.array(y_list, dtype=np.int32)
        np.savez_compressed(npz_path, X=X, y=y)
        added[key] = new_count
        pos = int(y.sum())
        print(f"  Saved {len(y)} samples ({pos} pos, {len(y)-pos} neg) → {npz_path}")

    return added


def _safe_name(key: str) -> str:
    """Filesystem-safe version of a challenge key."""
    return key.replace(" ", "_").replace("/", "-")


if __name__ == "__main__":
    kf = sys.argv[1] if len(sys.argv) > 1 else None
    result = build_datasets(key_filter=kf)
    if result:
        print("\n[DATASET]: Done.", result)
    else:
        print("\n[DATASET]: Nothing built — run more iterations to collect step logs first.")
