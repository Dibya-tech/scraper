"""
ml/external_data_importer.py — download and embed external hCaptcha/reCAPTCHA datasets.

Downloads two datasets into ml/external_data/ and produces CLIP embeddings for
every image. Each dataset's images are stored as:
    external_data/{dataset_name}/{class_name}/{image_file}

The class folder name IS the label. This module only handles downloading and
embedding — dataset_builder.py handles pairing tile_embs with query_embs.

Usage:
    python -m ml.external_data_importer                  # download + embed all
    python -m ml.external_data_importer --dataset orlov  # one dataset only
    python -m ml.external_data_importer --embed-only     # skip download, re-embed
"""
import os
import sys
import subprocess
import pickle
import numpy as np
from pathlib import Path

# Pre-load System32 C++ runtime before conda's older msvcp140 is pulled in
import ctypes as _ctypes
for _dll in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
    try:
        _ctypes.CDLL(f"C:/Windows/System32/{_dll}")
    except OSError:
        pass

import torch
import open_clip
from PIL import Image

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from .config import EXTERNAL_DATA_DIR, CLIP_DIM

# ── Dataset definitions ───────────────────────────────────────────────────────

DATASETS = {
    "orlov": {
        "description": "orlov-ai/hcaptcha-dataset — 4k vehicle images, 8 classes",
        "type": "git",
        "url": "https://github.com/orlov-ai/hcaptcha-dataset",
        "classes": ["airplane", "bicycle", "boat", "motorbus",
                    "motorcycle", "seaplane", "train", "truck"],
    },
    "recaptcha57k": {
        "description": "DannyLuna/recaptcha-57k-images-dataset — 57k images, 14 classes",
        "type": "huggingface",
        "repo": "DannyLuna/recaptcha-57k-images-dataset",
        "classes": ["bicycle", "bridge", "bus", "car", "chimney", "crosswalk",
                    "fire hydrant", "motorcycle", "mountain", "palm tree",
                    "stairs", "tractor", "traffic light", "other"],
    },
}

# ── CLIP loader ───────────────────────────────────────────────────────────────

_model = None
_preprocess = None


def _load_clip():
    global _model, _preprocess
    if _model is None:
        print("[IMPORT]: Loading CLIP ViT-L-14…")
        _model, _, _preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="laion2b_s32b_b82k"
        )
        _model.eval()
        print("[IMPORT]: CLIP ready.")


def embed_image(pil_img) -> np.ndarray:
    """Return 768-dim L2-normalised CLIP embedding for one PIL image (ViT-L-14)."""
    t = _preprocess(pil_img).unsqueeze(0)
    with torch.no_grad():
        f = _model.encode_image(t)
        f = f / f.norm(dim=-1, keepdim=True)
    return f.squeeze(0).cpu().numpy().astype(np.float32)


# ── Downloaders ───────────────────────────────────────────────────────────────

def _download_git(name: str, url: str):
    dest = os.path.join(EXTERNAL_DATA_DIR, name)
    if os.path.exists(dest):
        print(f"[IMPORT]: '{name}' already cloned at {dest}, skipping.")
        return
    print(f"[IMPORT]: Cloning {url} → {dest}")
    subprocess.run(["git", "clone", "--depth=1", url, dest], check=True)
    print(f"[IMPORT]: Clone complete.")


def _download_huggingface(name: str, repo: str):
    dest = os.path.join(EXTERNAL_DATA_DIR, name)
    if os.path.exists(dest) and any(Path(dest).rglob("*.jpg")) or any(Path(dest).rglob("*.png")):
        print(f"[IMPORT]: '{name}' already downloaded at {dest}, skipping.")
        return
    os.makedirs(dest, exist_ok=True)
    print(f"[IMPORT]: Downloading {repo} via HuggingFace CLI → {dest}")
    print(f"[IMPORT]: This may take several minutes (~1.44 GB)…")
    subprocess.run([
        "huggingface-cli", "download", repo,
        "--repo-type", "dataset",
        "--local-dir", dest,
    ], check=True)
    print(f"[IMPORT]: Download complete.")


# ── Embedder ──────────────────────────────────────────────────────────────────

def embed_dataset(name: str) -> dict[str, np.ndarray]:
    """
    Embed all images in external_data/{name}/.
    Returns {class_name: (N, 512) array}.
    Saves to external_data/{name}_embeddings.pkl for fast reload.
    """
    root = os.path.join(EXTERNAL_DATA_DIR, name)
    cache_path = os.path.join(EXTERNAL_DATA_DIR, f"{name}_embeddings.pkl")

    if os.path.exists(cache_path):
        print(f"[IMPORT]: Loading cached embeddings for '{name}'…")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    _load_clip()
    IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    result: dict[str, list] = {}

    for cls_dir in sorted(Path(root).iterdir()):
        if not cls_dir.is_dir():
            continue
        cls_name = cls_dir.name.lower()
        imgs = [p for p in cls_dir.rglob("*") if p.suffix.lower() in IMG_EXTS]
        if not imgs:
            continue
        print(f"  [{cls_name}]: {len(imgs)} images…", end="", flush=True)
        embs = []
        for img_path in imgs:
            try:
                pil = Image.open(img_path).convert("RGB")
                embs.append(embed_image(pil))
            except Exception:
                continue
        if embs:
            result[cls_name] = np.stack(embs)
            print(f" {len(embs)} embedded.")
        else:
            print(" skipped (no valid images).")

    # Save cache
    with open(cache_path, "wb") as f:
        pickle.dump(result, f)
    total = sum(len(v) for v in result.values())
    print(f"[IMPORT]: '{name}' — {total} embeddings cached → {cache_path}")
    return result


def embed_dataset_huggingface(name: str, repo: str) -> dict[str, np.ndarray]:
    """
    Embed a HuggingFace dataset using the datasets library (handles Parquet format).
    Returns {class_name: (N, 512) array}.
    """
    cache_path = os.path.join(EXTERNAL_DATA_DIR, f"{name}_embeddings.pkl")
    if os.path.exists(cache_path):
        print(f"[IMPORT]: Loading cached embeddings for '{name}'…")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    _load_clip()
    try:
        from datasets import load_dataset
    except ImportError:
        print("[IMPORT]: Install 'datasets' library: pip install datasets")
        return {}

    print(f"[IMPORT]: Loading HuggingFace dataset '{repo}'…")
    try:
        ds = load_dataset(repo, split="train")
    except Exception as e:
        print(f"[IMPORT]: load_dataset failed: {e}")
        print(f"[IMPORT]: Falling back to local file scan at {os.path.join(EXTERNAL_DATA_DIR, name)}")
        return embed_dataset(name)

    result: dict[str, list] = {}
    label_col = "label" if "label" in ds.column_names else ds.column_names[-1]
    img_col   = "image" if "image" in ds.column_names else ds.column_names[0]

    # Get class name mapping
    if hasattr(ds.features[label_col], "names"):
        id2name = ds.features[label_col].names
    else:
        id2name = None

    total = len(ds)
    print(f"[IMPORT]: {total} samples. Embedding…")
    for i, sample in enumerate(ds):
        if i % 5000 == 0:
            print(f"  {i}/{total}…", end="\r", flush=True)
        try:
            pil = sample[img_col]
            if not isinstance(pil, Image.Image):
                pil = Image.fromarray(pil).convert("RGB")
            else:
                pil = pil.convert("RGB")
            lbl = sample[label_col]
            cls_name = (id2name[lbl] if id2name and isinstance(lbl, int)
                        else str(lbl)).lower()
            emb = embed_image(pil)
            result.setdefault(cls_name, []).append(emb)
        except Exception:
            continue

    result = {k: np.stack(v) for k, v in result.items() if v}
    with open(cache_path, "wb") as f:
        pickle.dump(result, f)
    grand_total = sum(len(v) for v in result.values())
    print(f"\n[IMPORT]: '{name}' — {grand_total} embeddings cached → {cache_path}")
    return result


# ── Main entry point ──────────────────────────────────────────────────────────

def run_import(dataset_filter: str | None = None, embed_only: bool = False):
    results = {}
    for name, cfg in DATASETS.items():
        if dataset_filter and dataset_filter.lower() not in name:
            continue
        print(f"\n{'='*55}")
        print(f"  Dataset: {cfg['description']}")
        print(f"{'='*55}")

        if not embed_only:
            if cfg["type"] == "git":
                _download_git(name, cfg["url"])
            elif cfg["type"] == "huggingface":
                _download_huggingface(name, cfg["repo"])

        if cfg["type"] == "huggingface":
            embs = embed_dataset_huggingface(name, cfg["repo"])
        else:
            embs = embed_dataset(name)

        results[name] = embs

    return results


if __name__ == "__main__":
    df = None
    eo = "--embed-only" in sys.argv
    for arg in sys.argv[1:]:
        if not arg.startswith("--"):
            df = arg
    run_import(dataset_filter=df, embed_only=eo)
