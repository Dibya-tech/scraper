"""
Wanhai B/L tracking scraper.

Restructured to follow the same architecture as the Maersk scraper:
  - dataclasses for structured output
  - dedicated Scraper class with clear lifecycle methods
  - Formatter class that turns structured data into human-readable text
  - logging instead of print
  - async-facing wrapper (scrape_wanhai_bl) running sync CDP via asyncio.to_thread

CAPTCHA solving is handled by a local two-stage hCaptcha solver merged in from
wanhai_local_model_qwen2.5-1.5b.py:
  - Stage 1: CLIP ViT-B/32 (open_clip, CPU) scores each tile.
  - Stage 2: deterministic gap/margin tile selection (optional Ollama/ML blend).
SeleniumBase's built-in solver is kept as a fallback.
"""

import asyncio
import csv
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from io import StringIO
from typing import Optional, Tuple, List, Dict, Any

# Pre-load System32 C++ runtime DLLs before conda's older msvcp140.dll gets
# pulled in (conda ships v14.27 which crashes on this machine; System32 has a
# newer version that works).
import ctypes as _ctypes
for _dll in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
    try:
        _ctypes.CDLL(f"C:/Windows/System32/{_dll}")
    except OSError:
        pass

import cv2
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from PIL import Image
from playwright.sync_api import (
    sync_playwright,
    Page,
    Error as PlaywrightError,
    TimeoutError as PlaywrightTimeoutError,
)
from playwright._impl._errors import TargetClosedError
from seleniumbase import sb_cdp

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

import torch
import open_clip

# ML pipeline — step logging + trained-classifier inference (optional, falls back gracefully)
try:
    from ml import save_step_log, finalize_step_log, predict_from_embeddings, is_trained
    from ml.dataset_builder import build_datasets
    from ml.trainer import train_all
    _ML_AVAILABLE = True
except ImportError:
    _ML_AVAILABLE = False
    def save_step_log(*a, **kw): return None
    def finalize_step_log(*a, **kw): pass
    def predict_from_embeddings(*a, **kw): return None
    def is_trained(*a, **kw): return False
    def build_datasets(*a, **kw): return {}
    def train_all(*a, **kw): return []

try:
    from ml.label_drafter import draft_labels
except ImportError:
    def draft_labels(*a, **kw): return None


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════════
#  LOCAL hCAPTCHA SOLVER  (merged from wanhai_local_model_qwen2.5-1.5b.py)
# ════════════════════════════════════════════════════════════════════════════

import json as _json

STAGE2_MODEL = "phi3.5:3.8b"
OLLAMA_URL   = "http://localhost:11434/api/generate"
MAX_STEPS    = 10

TEMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp")
os.makedirs(TEMP_DIR, exist_ok=True)

# ── Stage 1: CLIP ViT-B/32 loaded once at startup ────────────────────────────

_clip_model      = None
_clip_preprocess = None
_clip_tokenizer  = None


def _load_clip():
    global _clip_model, _clip_preprocess, _clip_tokenizer
    if _clip_model is None:
        # Choose model: ViT-L-14 for better accuracy (slower), ViT-B-32 for speed (faster)
        model_name = "ViT-L-14"
        pretrained_weights = "laion2b_s32b_b82k"
        logger.info(f"[STAGE1]: Loading CLIP {model_name} ({pretrained_weights}) (first run downloads ~600 MB)…")
        _clip_model, _, _clip_preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained_weights
        )
        _clip_model.eval()
        _clip_tokenizer = open_clip.get_tokenizer(model_name)
        logger.info(f"[STAGE1]: CLIP {model_name} ready.")


# ── Label datalake — loaded from disk, updated by feedback ───────────────────

LABELS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels.json")
_MIN_FEEDBACK_COUNT = 3   # votes needed before a label is promoted


def _load_labels() -> dict:
    if os.path.exists(LABELS_PATH):
        try:
            with open(LABELS_PATH, "r", encoding="utf-8") as f:
                return _json.load(f)
        except Exception:
            pass
    return {}


def _save_labels(data: dict):
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        _json.dump(data, f, indent=2, ensure_ascii=False)


# Live label dict — loaded once at import, mutated by feedback
CHALLENGE_LABELS: dict = _load_labels()


def _match_challenge_key(challenge_text: str) -> str | None:
    ct = challenge_text.lower()
    for key in CHALLENGE_LABELS:
        if key in ct:
            return key
    return None


def apply_feedback_to_labels():
    """Reload the live label dict from disk (counts only — lists are curated manually)."""
    # Auto-promotion of labels based on vote counts is intentionally disabled.
    # The positive/negative lists are hand-curated and must not be modified
    # by run feedback, which is too noisy to trust at low vote counts.
    # Counts in labels.json feed the ML universal dataset builder instead.
    data = _load_labels()
    CHALLENGE_LABELS.clear()
    CHALLENGE_LABELS.update(data)


def record_step_feedback(challenge_key: str, tile_labels: list, clicked_tiles: list,
                         step_accepted: bool, was_rejected: bool = False,
                         score_spread: float = 1.0, scores: list = None):
    """
    Accepted step:  high-confidence clicked tiles = positive, unclicked = negative.
    Rejected step:  clicked tiles = negative (they were wrong), unclicked = untouched.

    On acceptance, only clicked tiles whose CLIP score is >= the median score of
    ALL 9 tiles are voted positive.  Tiles that were clicked but scored below the
    median were borderline/lucky guesses that hCaptcha tolerated — voting them
    positive would pollute the label counts with false signal.

    Skipped entirely when score_spread < _MIN_CONFIDENCE_SPREAD (scores too flat).
    """
    if not challenge_key:
        return
    if not step_accepted and not was_rejected:
        return
    if score_spread < _MIN_CONFIDENCE_SPREAD:
        logger.info(f"[FEEDBACK]: Skipped (low confidence spread={score_spread:.4f})")
        return

    # Build a per-tile confidence gate for accepted steps.
    # Tiles clicked with score below median are skipped (not voted positive).
    median_score = None
    if step_accepted and scores and len(scores) == len(tile_labels):
        import statistics
        median_score = statistics.median(scores)

    data = _load_labels()
    if challenge_key not in data:
        data[challenge_key] = {"positive": [], "negative": [], "counts": {}}
    counts = data[challenge_key].setdefault("counts", {})
    skipped_low = 0
    for idx, label in enumerate(tile_labels):
        if label is None:
            continue
        clicked = (idx + 1) in clicked_tiles
        entry = counts.setdefault(label, {"pos": 0, "neg": 0})
        if was_rejected:
            if clicked:
                entry["neg"] += 1
        else:
            if clicked:
                # Only vote positive when the tile's score was above median —
                # below-median clicked tiles were uncertain guesses hCaptcha forgave.
                tile_score = scores[idx] if scores and idx < len(scores) else None
                if tile_score is None or tile_score >= median_score:
                    entry["pos"] += 1
                else:
                    skipped_low += 1
            else:
                entry["neg"] += 1
    if skipped_low:
        logger.info(f"[FEEDBACK]: Skipped {skipped_low} low-confidence clicked tiles (below median score)")
    _save_labels(data)


# Universal distractor negatives — things that rarely appear as captcha targets
# but are common background noise, used when no curated key is matched.
UNIVERSAL_NEGATIVES = [
    "a photo of text",
    "a photo of a blank wall",
    "a photo of the sky",
    "a photo of a road",
    "a photo of a person",
    "a photo of a building",
    "a photo of a car",
    "a photo of a tree",
    "a photo of a crowd",
    "a photo of water",
]

# Minimum score spread (max - min) required to trust the model's selection.
# Below this the scores are too flat to log reliably — votes would be noise.
_MIN_CONFIDENCE_SPREAD = 0.03


def _build_text_query(challenge_text: str) -> str:
    """Strip hCaptcha instruction boilerplate, pass the rest to CLIP as-is."""
    ct = challenge_text.lower().strip()
    ct = re.sub(r"^(please\s+)?(click on|select|tap on|find|choose|pick)\s+", "", ct)
    ct = re.sub(r"^(all\s+)?(the\s+)?", "", ct)
    return ct.strip() or challenge_text.strip()


def _expand_query_labels(query: str) -> list[str]:
    """Build several positive label variants from a bare query noun."""
    q = query.strip()
    return [
        f"a photo of {q}",
        f"a photo of a {q}",
        f"a photo of {q} equipment",
        f"a photo of a {q} object",
        f"a photo showing {q}",
    ]


_POOL_EMB_CACHE: dict = {}


def _encode_texts(strs: list):
    tokens = _clip_tokenizer(strs)
    with torch.no_grad():
        f = _clip_model.encode_text(tokens)
        return f / f.norm(dim=-1, keepdim=True)


def _pooled_negatives(bare_pos: list, sim_cutoff: float = 0.85) -> list:
    """Negatives pooled from every curated challenge type (this site's real distractors),
    minus anything CLIP-close to a positive so a true match is never used as a distractor."""
    pool = []
    for v in CHALLENGE_LABELS.values():
        if v.get("positive"):
            pool += v.get("negative", [])
    posset = {p.lower() for p in bare_pos}
    pool = [w for w in dict.fromkeys(pool) if w.lower() not in posset]
    if not pool:
        return []
    ck = tuple(pool)
    if ck not in _POOL_EMB_CACHE:
        _POOL_EMB_CACHE[ck] = _encode_texts([f"a photo of {w}" for w in pool])
    pos_f = _encode_texts([f"a photo of {w}" for w in bare_pos])
    keep = ((_POOL_EMB_CACHE[ck] @ pos_f.T).max(dim=1).values < sim_cutoff).tolist()
    return [w for w, k in zip(pool, keep) if k]


def _auto_seed_challenge_key(challenge_text: str) -> str:
    """
    If the challenge text matches no known key, create a skeleton entry in
    labels.json so vote accumulation can begin immediately.
    Returns the new key string.
    """
    key = _build_text_query(challenge_text)
    data = _load_labels()
    if key not in data:
        data[key] = {"positive": [], "negative": [], "counts": {}}
        _save_labels(data)
        CHALLENGE_LABELS[key] = data[key]
        logger.info(f"[AUTO-SEED]: New challenge type '{key}' added to labels.json")
    return key


# Challenge keys where curated labels give better discrimination than
# image-image cosine similarity. Text-image mode forces contrastive scoring
# (pos_score - neg_score) which cleanly separates matching from non-matching tiles.
_TEXT_PREFERRED_KEYS = {
    "flying animal", "gym", "coffee shop",
    "things you can drink from", "things that hold drinks",
    "food that is made in a bakery", "things with batteries you can charge",
}


def clip_score_tiles(tile_pils: list, challenge_text: str, ref_pil=None) -> tuple:
    """
    Score each tile PIL image. Two modes:
    - ref_pil provided: image-image cosine similarity (best for reference-image challenges)
    - ref_pil is None:  image-text cosine similarity against challenge text

    Returns (scores, tile_labels, challenge_key, embeddings, query_emb)
    where embeddings is a (9, 512) numpy float32 array of L2-normalised CLIP features
    and query_emb is a (512,) L2-normalised array for the challenge query (image or text).
    """
    import numpy as _np
    _load_clip()

    # For curated challenge types, text-image contrastive scoring is more reliable
    # than image-image similarity (e.g. bears and eagles look similar to a bird ref img).
    # ViT-L-14 is more sensitive to these distinctions, so text-image mode shines here.
    _label_key_check = _match_challenge_key(challenge_text)
    if ref_pil is not None and _label_key_check in _TEXT_PREFERRED_KEYS:
        logger.info(f"[CLIP MODE]: overriding to text-image for '{_label_key_check}' (curated labels preferred)")
        ref_pil = None  # drop ref image, fall through to text-image branch

    if ref_pil is not None:
        logger.info("[CLIP MODE]: image-image (reference image found)")
        ref_t = _clip_preprocess(ref_pil).unsqueeze(0)
        with torch.no_grad():
            ref_feat = _clip_model.encode_image(ref_t)
            ref_feat = ref_feat / ref_feat.norm(dim=-1, keepdim=True)
        query_emb = ref_feat.squeeze(0).cpu().numpy().astype(_np.float32)

        scores = []
        tile_labels_img = []
        raw_embeddings = []
        for pil in tile_pils:
            img_t = _clip_preprocess(pil).unsqueeze(0)
            with torch.no_grad():
                f = _clip_model.encode_image(img_t)
                f = f / f.norm(dim=-1, keepdim=True)
                score = (ref_feat @ f.T)[0, 0].item()
            scores.append(round(score, 4))
            raw_embeddings.append(f.squeeze(0).cpu().numpy().astype(_np.float32))
            # Classify tile so feedback can log wrong labels as negatives
            lbl, _, _ = classify_image(pil)
            tile_labels_img.append(lbl)
        label_key = _match_challenge_key(challenge_text)
        embeddings = _np.stack(raw_embeddings)
        return scores, tile_labels_img, label_key, embeddings, query_emb

    # Text-image: contrastive scoring (pos - neg).
    # Use curated label lists when the challenge type is known, else expanded fallback.
    label_key = _match_challenge_key(challenge_text)
    if label_key:
        pos_labels = [f"a photo of {l}" for l in CHALLENGE_LABELS[label_key]["positive"]]
        neg_labels = [f"a photo of {l}" for l in CHALLENGE_LABELS[label_key]["negative"]]
        bare_pos = list(CHALLENGE_LABELS[label_key]["positive"])
        bare_neg = list(CHALLENGE_LABELS[label_key]["negative"])
        logger.info(f"[CLIP MODE]: curated labels '{label_key}' ({len(pos_labels)}pos / {len(neg_labels)}neg)")
        if not pos_labels:
            # Auto-seeded key with no labels yet — fall through to expanded fallback
            label_key = None
    if not label_key:
        # Unknown challenge type — expand query into several variants and use
        # universal distractors as negatives. Auto-seed for future vote accumulation.
        query = _build_text_query(challenge_text)
        drafted = draft_labels(query)
        if drafted:
            bare_pos, draft_neg = drafted
            pooled = _pooled_negatives(bare_pos)
            bare_neg = pooled if len(pooled) >= 5 else draft_neg
            pos_labels = [f"a photo of {l}" for l in bare_pos]
            neg_labels = [f"a photo of {l}" for l in bare_neg]
            logger.info(f"[LABELS]: drafted via Groq for '{query}' ({'pooled site negatives' if bare_neg is pooled else 'Groq negatives'}) "
                        f"— review and add to labels.json to curate")
        else:
            pos_labels = _expand_query_labels(query)
            neg_labels = UNIVERSAL_NEGATIVES
            bare_pos = pos_labels  # keep full "a photo of …" strings as label names
            bare_neg = neg_labels
        label_key = _auto_seed_challenge_key(challenge_text)
        logger.info(f"[CLIP MODE]: fallback '{query}' ({len(pos_labels)}pos / {len(neg_labels)}neg)")

    all_labels = pos_labels + neg_labels
    tokens = _clip_tokenizer(all_labels)
    with torch.no_grad():
        txt_feats = _clip_model.encode_text(tokens)
        txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True)
    pos_feats = txt_feats[:len(pos_labels)]
    neg_feats = txt_feats[len(pos_labels):]

    # Build a single query embedding from the challenge text for the universal model.
    # Use the mean of all positive label embeddings as the query representation.
    query_emb = pos_feats.mean(dim=0)
    query_emb = (query_emb / query_emb.norm()).cpu().numpy().astype(_np.float32)

    scores = []
    top_labels = []
    raw_embeddings = []
    for pil in tile_pils:
        img_t = _clip_preprocess(pil).unsqueeze(0)
        with torch.no_grad():
            f = _clip_model.encode_image(img_t)
            f = f / f.norm(dim=-1, keepdim=True)
            pos_sims = (f @ pos_feats.T)[0]
            neg_sims = (f @ neg_feats.T)[0]
            best_pos_idx = pos_sims.argmax().item()
            best_neg_idx = neg_sims.argmax().item()
            score = round(pos_sims[best_pos_idx].item() - neg_sims[best_neg_idx].item(), 4)
        scores.append(score)
        top_labels.append(bare_pos[best_pos_idx] if score > 0 else bare_neg[best_neg_idx])
        raw_embeddings.append(f.squeeze(0).cpu().numpy().astype(_np.float32))
    embeddings = _np.stack(raw_embeddings)
    return scores, top_labels, label_key, embeddings, query_emb


_REF_LABELS = [
    "coffee beans", "a cup of coffee", "tea", "bread", "cake", "pizza",
    "fruit", "vegetables", "meat", "cheese", "eggs", "rice", "pasta",
    "ice cream", "chocolate", "cookies", "soup", "salad", "juice", "milk",
    "a bird", "a dog", "a cat", "a bear", "a fish", "a turtle", "a snake",
    "a horse", "a cow", "a sheep", "a rabbit", "a deer", "a frog",
    "a butterfly", "a bee", "an elephant", "a lion", "a parrot", "an eagle",
    "a penguin", "a dolphin", "a whale", "a spider",
    "a dumbbell", "gym weights", "a treadmill", "exercise equipment",
    "a yoga mat", "a swimming pool", "a boxing glove",
    "a wrench", "a hammer", "scissors", "a drill",
    "an airplane", "a car", "a truck", "a motorcycle", "a boat", "a bicycle",
    "a flower", "a tree", "a mountain", "a river", "a desert", "snow",
    "a fire hydrant", "a traffic light", "a stop sign", "a building",
    "a chair", "a lamp", "a clock", "a book", "a camera", "a phone",
    "a guitar", "a piano", "a ball", "a helmet",
    "a pot", "a pan", "a stove", "an oven", "a blender",
    "a candle", "a painting", "a toy", "a robot", "a coin",
    "a spray bottle", "cleaning supplies", "a sponge",
]


def classify_image(pil_img, label: str = "image") -> tuple:
    """Use CLIP to identify what an image shows. Returns (top_label, score, top3_str)."""
    _load_clip()
    tokens = _clip_tokenizer(_REF_LABELS)
    with torch.no_grad():
        text_feats = _clip_model.encode_text(tokens)
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
        img_t = _clip_preprocess(pil_img).unsqueeze(0)
        img_feat = _clip_model.encode_image(img_t)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        sims = (img_feat @ text_feats.T)[0]
    top = sims.topk(3)
    labels = [_REF_LABELS[top.indices[i].item()] for i in range(3)]
    scores_top = [top.values[i].item() for i in range(3)]
    top3_str = ", ".join(f"'{labels[i]}'({scores_top[i]:.3f})" for i in range(3))
    return labels[0], scores_top[0], top3_str


# ── Stage 2: local LLM tile selector (via Ollama) ────────────────────────────

def ask_ollama(prompt: str) -> str:
    import requests
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model":   STAGE2_MODEL,
            "prompt":  prompt,
            "stream":  False,
            "options": {"temperature": 0, "num_predict": 64},
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


# ── Fallback: gap + margin tile selector ─────────────────────────────────────

# Per-prompt score cutoffs fitted on 11 gold grids; confirm on fresh live batches.
_TEXT_THRESHOLDS = {"things you can drink from": 0.014}


def pick_tiles(scores: list, is_image_mode: bool = False, threshold: float = 0.0,
               use_otsu: bool = False) -> list:
    """
    Select the matching tiles from their CLIP similarity scores.

    Image-image mode (is_image_mode=True):
        Uses BOTH gap detection AND a margin-based threshold (max_score − 0.13).
        Takes whichever selects more tiles.

    Text-image mode (is_image_mode=False):
        Selects every tile whose raw (best positive − best negative) score is > 0.

    Returns 2–9 tile numbers (1-indexed).
    """
    indexed = sorted(enumerate(scores, 1), key=lambda x: -x[1])
    n = len(indexed)

    # ── gap detection across all positions ──
    best_cut = 3
    best_gap = -1.0
    for i in range(2, n):
        gap = indexed[i - 1][1] - indexed[i][1]
        if gap > best_gap:
            best_gap = gap
            best_cut = i

    final_cut = best_cut

    if is_image_mode:
        # margin-based: include anything within 0.13 of the top score
        max_score = indexed[0][1]
        margin_cut = sum(1 for _, s in indexed if s >= max_score - 0.13)
        final_cut = max(best_cut, margin_cut)
        final_cut = max(2, min(final_cut, 9))
    elif use_otsu:
        # Uncurated labels leave the zero point uncalibrated (score > 0 picks the wrong
        # count), so split the sorted scores at the best two-cluster boundary instead.
        best_v, final_cut = -1.0, best_cut
        for i in range(1, n):
            top = [s for _, s in indexed[:i]]
            rest = [s for _, s in indexed[i:]]
            v = i * (n - i) * (sum(top) / i - sum(rest) / (n - i)) ** 2
            if v > best_v:
                best_v, final_cut = v, i
    else:
        # Raw contrastive score > 0 means the tile is closer to a positive label
        # than to every curated distractor. 9/9 positive means the negatives don't
        # cover this grid, so fall back to the largest gap.
        n_pos = sum(1 for _, s in indexed if s > threshold)
        final_cut = max(1, n_pos) if n_pos < 9 else best_cut

    selected = sorted(idx for idx, _ in indexed[:final_cut])
    method = "gap+margin" if is_image_mode else "pos>neg"
    logger.info(f"[SELECT ({method})]: top-{final_cut} tiles (gap={best_gap:.4f}) -> {selected}")
    return selected


# ── Core solver ───────────────────────────────────────────────────────────────

def solve_single_captcha_page(
    challenge_context,
    step: int = 1,
    attempt: int = 1,
    site: str = "wanhai",
) -> tuple:
    """Returns (submitted, challenge_key, tile_labels, clicked_tiles, challenge_text, scores,
    log_id, is_image_mode, is_final_page)"""
    _no_data = (False, None, [], [], "", [], None, False, False)
    # ── Locate grid ──
    try:
        grid_el = challenge_context.locator(".task-grid, [class*='task-grid']").first
        if not grid_el.is_visible():
            return _no_data
    except (TargetClosedError, PlaywrightError):
        return _no_data

    # ── Screenshot body + cache grid bbox before any slow work ──
    try:
        body_bytes = challenge_context.locator("body").first.screenshot()
        grid_box   = grid_el.bounding_box()
    except (TargetClosedError, PlaywrightError):
        return _no_data

    if not grid_box:
        logger.warning("[GRID ERROR]: Could not get grid bounding box.")
        return _no_data

    tile_h = int(grid_box["height"] / 3)
    tile_w = int(grid_box["width"]  / 3)
    gx     = int(grid_box["x"])
    gy     = int(grid_box["y"])

    ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(TEMP_DIR, f"{ts}_step{step}_attempt{attempt}.png")
    with open(save_path, "wb") as f:
        f.write(body_bytes)
    logger.info(f"[SAVED]: {save_path}")

    # ── Read challenge prompt text from DOM ──
    challenge_text = ""
    for sel in [
        ".challenge-title",
        "[class*='challenge-title']",
        ".challenge-header",
        "[class*='prompt-text']",
        "[class*='challenge-prompt']",
    ]:
        try:
            el = challenge_context.locator(sel).first
            if el.is_visible():
                challenge_text = el.inner_text().strip()
                if challenge_text:
                    break
        except Exception:
            continue
    logger.info(f"[PROMPT]: {challenge_text!r}")

    # ── Stage 1: CLIP-score all 9 tiles against the challenge text ──
    # Screenshot the grid element directly to avoid body-vs-viewport offset issues
    try:
        grid_bytes = grid_el.screenshot()
    except (TargetClosedError, PlaywrightError):
        return _no_data

    # Save grid PNG + ref PNG + stub JSON for ML training (fields filled after challenge reads)
    _ref_bytes_for_log: bytes | None = None  # captured below after ref_pil is found
    _ml_log_id = None  # saved after ref image is known

    nparr    = np.frombuffer(grid_bytes, np.uint8)
    grid_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if grid_bgr is None:
        logger.warning("[GRID ERROR]: Could not decode grid screenshot.")
        return _no_data

    gh, gw   = grid_bgr.shape[:2]
    tile_h_px = gh // 3
    tile_w_px = gw // 3

    tile_pils: list = []
    for tid in range(1, 10):
        row  = (tid - 1) // 3
        col  = (tid - 1) % 3
        crop = grid_bgr[row * tile_h_px:(row + 1) * tile_h_px,
                        col * tile_w_px:(col + 1) * tile_w_px]
        rgb  = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tile_pils.append(Image.fromarray(rgb))

    # ── Try to get the reference image shown in the challenge banner ──
    # When present, image-image CLIP similarity is far more accurate than text-image.
    ref_pil = None
    for ref_sel in [
        ".challenge-example",
        "[class*='challenge-example']",
        ".task-image-example",
        "[class*='example-image']",
        ".prompt-image",
        "[class*='prompt-image']",
    ]:
        try:
            ref_el = challenge_context.locator(ref_sel).first
            if ref_el.is_visible():
                ref_bytes = ref_el.screenshot()
                nparr_r   = np.frombuffer(ref_bytes, np.uint8)
                ref_bgr   = cv2.imdecode(nparr_r, cv2.IMREAD_COLOR)
                if ref_bgr is not None and ref_bgr.size > 400:
                    ref_pil = Image.fromarray(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB))
                    _ref_bytes_for_log = ref_bytes
                    logger.info(f"[REF IMAGE]: Found via '{ref_sel}' ({ref_bgr.shape[1]}×{ref_bgr.shape[0]})")
                    break
        except Exception:
            continue

    # Classify the reference image so we can tell the LLM what to look for
    ref_label = None
    if ref_pil is not None:
        ref_label, _, ref_top3 = classify_image(ref_pil)
        logger.info(f"[REF CLASSIFY]: {ref_top3}")
    else:
        logger.info("[REF IMAGE]: Not found -- falling back to text-image CLIP mode")

    is_image_mode = ref_pil is not None
    _ml_log_id = save_step_log(grid_bytes, None, "", step, attempt, site,
                               ref_img_bytes=_ref_bytes_for_log)
    scores, tile_labels, challenge_key, tile_embeddings, query_emb = clip_score_tiles(tile_pils, challenge_text, ref_pil=ref_pil)
    # Text-image override inside clip_score_tiles clears ref_pil — correct the flag here
    if challenge_key in _TEXT_PREFERRED_KEYS:
        is_image_mode = False

    # Update log stub now that we have challenge_key and challenge_text
    if _ml_log_id:
        from ml.step_logger import finalize_step_log as _fsl, STEP_LOGS_DIR as _sld
        import json as _json, os as _os
        _jp = _os.path.join(_sld, f"{_ml_log_id}.json")
        if _os.path.exists(_jp):
            with open(_jp, "r", encoding="utf-8") as _f:
                _m = _json.load(_f)
            _m["challenge_key"] = challenge_key
            _m["challenge_text"] = challenge_text
            with open(_jp, "w", encoding="utf-8") as _f:
                _json.dump(_m, _f, indent=2)

    # If the universal classifier is trained, blend its probabilities with the CLIP scores.
    # Blending min-max normalises scores, which would break the sign-based text-mode rule.
    if is_image_mode and is_trained():
        ml_scores = predict_from_embeddings(tile_embeddings, query_emb, scores)
        if ml_scores is not None:
            logger.info(f"[ML]: Universal classifier active — scores blended ({challenge_key})")
            scores = [round(s, 4) for s in ml_scores]

    for tid, (s, lbl) in enumerate(zip(scores, tile_labels), 1):
        lbl_str = f" ({lbl})" if lbl else ""
        logger.info(f"[Tile {tid}]: CLIP score={s:.4f}{lbl_str}")

    # ── Stage 2: select tiles ──
    target_tiles = None

    if is_image_mode:
        # Image-image: CLIP scores are highly discriminative (0.6-0.93 range),
        # so the deterministic gap+margin algorithm works well.
        target_tiles = pick_tiles(scores, is_image_mode=True)
        logger.info(f"[SELECT via gap+margin]: Tiles {target_tiles}")
    else:
        curated = bool(CHALLENGE_LABELS.get(challenge_key, {}).get("positive"))
        target_tiles = pick_tiles(scores, is_image_mode=False,
                                  threshold=_TEXT_THRESHOLDS.get(challenge_key, 0.0),
                                  use_otsu=not curated)
        logger.info(f"[SELECT via pos>neg]: Tiles {target_tiles}")

    if not target_tiles:
        logger.info("[SELECT]: No tiles selected.")
        return _no_data

    # ── Re-locate grid after inference and click tiles ──
    time.sleep(0.3)
    try:
        grid_el = challenge_context.locator(".task-grid, [class*='task-grid']").first
        grid_el.wait_for(state="visible", timeout=12_000)
    except (TargetClosedError, PlaywrightError) as e:
        logger.warning(f"[GRID ERROR]: {e}")
        return _no_data

    click_tile_w = grid_box["width"]  / 3
    click_tile_h = grid_box["height"] / 3

    for tid in sorted(target_tiles):
        row      = (tid - 1) // 3
        col      = (tid - 1) % 3
        center_x = int(col * click_tile_w + click_tile_w / 2)
        center_y = int(row * click_tile_h + click_tile_h / 2)
        lbl_str = f":{tile_labels[tid - 1]}" if tile_labels and tile_labels[tid - 1] else ""
        logger.info(f" -> [CLICK]: Tile #{tid}{lbl_str} (Row {row+1}, Col {col+1})")
        try:
            grid_el.click(position={"x": center_x, "y": center_y})
            time.sleep(0.4)
        except (TargetClosedError, PlaywrightError):
            return _no_data

    # ── Submit ──
    time.sleep(1.5)
    try:
        submit = challenge_context.locator(
            ".button-submit, [class*='submit-button'], .verify-button, "
            ".button-verify, [aria-label*='Submit'], [class*='button-wrapper'] button"
        ).first
        try:
            submit.wait_for(state="visible", timeout=4_000)
        except Exception:
            pass
        if submit.is_visible():
            # hCaptcha only judges the challenge on the last page ("Verify");
            # earlier pages show "Next"/"Skip" and advance without a verdict.
            btn_text = (submit.inner_text() or "").strip().lower()
            is_final_page = "verify" in btn_text
            logger.info(f"Clicking submit ('{btn_text}')…")
            submit.click()
            time.sleep(2.5)
            return (True, challenge_key, tile_labels, list(target_tiles), challenge_text, scores,
                    _ml_log_id, is_image_mode, is_final_page)
        for btn in challenge_context.locator("button").all():
            try:
                if btn.is_visible() and btn.is_enabled():
                    lbl = btn.inner_text().strip().lower()
                    if any(w in lbl for w in ("submit", "verify", "check", "next")) or lbl == "":
                        logger.info(f"[SUBMIT fallback]: '{lbl}'")
                        btn.click()
                        time.sleep(2.5)
                        return (True, challenge_key, tile_labels, list(target_tiles), challenge_text, scores,
                                _ml_log_id, is_image_mode, "verify" in lbl)
            except (TargetClosedError, PlaywrightError):
                continue
    except (TargetClosedError, PlaywrightError):
        return _no_data
    return _no_data


# ── Verdict polling ─────────────────────────────────────────────────────────

_TRY_AGAIN_RE = re.compile(r"try again", re.I)


def _await_verdict(is_checked, challenge_ctx, timeout: float) -> str | None:
    """
    After a submit, wait for hCaptcha's verdict. ``is_checked`` is a zero-arg
    callable that returns True once the hCaptcha checkbox reads solved.
    Returns "accepted", "rejected", or None (no verdict yet: a non-final page).
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if is_checked():
            return "accepted"
        try:
            if challenge_ctx.get_by_text(_TRY_AGAIN_RE).first.is_visible():
                return "rejected"
        except (TargetClosedError, PlaywrightError):
            pass
        time.sleep(0.5)
    if timeout < 5:
        return None
    try:
        grid_open = challenge_ctx.locator(".task-grid, [class*='task-grid']").first.is_visible()
    except (TargetClosedError, PlaywrightError):
        grid_open = False
    return "rejected" if grid_open else "accepted"


# ── Custom exceptions ────────────────────────────────────────────────────

class BLDataUnavailableError(Exception):
    """Raised when the site confirms the BL was found but its data is unavailable
    (e.g. 'Over O/B date 120 days, data is not available.')"""


# ── Data models ──────────────────────────────────────────────────────────

@dataclass
class RoutingPoint:
    location: str = ""
    vessel_voyage: str = ""
    date_type: str = ""
    date: str = ""


@dataclass
class TSPort:
    location: str = ""
    vessel_voyage_in: str = ""
    arrival_date_type: str = ""
    arrival_date: str = ""
    vessel_voyage_out: str = ""
    departure_date_type: str = ""
    departure_date: str = ""


@dataclass
class ContainerData:
    container_number: str
    type_size: str
    seal_no: str
    max_gross_weight: str
    max_cargo_weight: str
    package_cargo_weight: str
    current_status: str
    status_date: str
    movement_history: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ShipmentData:
    tracking_number: str
    bl_issue_date: str
    bl_type: str
    vessel_name: str
    voyage: str
    gate_in_date: str
    place_of_receipt: Optional[RoutingPoint] = None
    port_of_loading: Optional[RoutingPoint] = None
    ts_ports: List[TSPort] = field(default_factory=list)
    port_of_discharging: Optional[RoutingPoint] = None
    place_of_delivery: Optional[RoutingPoint] = None
    final_destination: Optional[RoutingPoint] = None
    totals: str = ""
    containers: List[ContainerData] = field(default_factory=list)
    screenshot: Optional[bytes] = None


# ── Scraper ──────────────────────────────────────────────────────────────

class WanhaiScraper:
    BASE_URL = "https://www.wanhai.com/views/Main.xhtml"

    def __init__(self):
        self.sb = None
        self.playwright = None
        self.browser = None
        self.page: Optional[Page] = None

    def take_screenshot(self, target_page: Optional[Page] = None) -> Optional[bytes]:
        page = target_page or self.page
        if not page:
            return None
        try:
            return page.screenshot(full_page=True)
        except Exception as e:
            logger.warning(f"Screenshot failed: {e}")
            return None

    def initialize_browser(self):
        logger.info("Launching browser via SeleniumBase CDP...")
        self.sb = sb_cdp.Chrome(locale="en")
        endpoint_url = self.sb.get_endpoint_url()

        self.playwright = sync_playwright().start()
        self.browser = self.playwright.chromium.connect_over_cdp(endpoint_url)
        self.page = self.browser.contexts[0].pages[0]

    def solve_captcha(self):
        logger.info("Waiting for CAPTCHA to load...")
        self.page.wait_for_timeout(3000)

        try:
            self.page.wait_for_selector("#main-iframe", timeout=8000)
        except PlaywrightTimeoutError:
            logger.info("No hCaptcha iframe detected; continuing without solving.")
            return

        try:
            if not self.page.locator("#main-iframe").is_visible():
                logger.info("hCaptcha iframe not visible; continuing without solving.")
                return
        except (TargetClosedError, PlaywrightError):
            return

        logger.info("Attempting to solve CAPTCHA with the local CLIP model...")
        try:
            self._solve_hcaptcha_local()
        except Exception as e:
            logger.warning(f"Local CAPTCHA solver failed ({e}); falling back to SeleniumBase.")
            try:
                self.sb.solve_captcha()
            except Exception as e2:
                logger.warning(f"SeleniumBase solve_captcha fallback also failed: {e2}")

        self.page.wait_for_timeout(3000)

    def _solve_hcaptcha_local(self):
        """Drive the local two-stage hCaptcha solver against self.page."""
        page = self.page

        outer_frame = page.frame_locator("#main-iframe")
        checkbox_frame = outer_frame.frame_locator(
            "iframe[title='Widget containing checkbox for hCaptcha security challenge']"
        )
        checkbox = checkbox_frame.locator("#checkbox")
        checkbox.wait_for(timeout=15_000)

        def _is_checked() -> bool:
            try:
                return (checkbox.get_attribute("aria-checked") or "").lower() == "true"
            except (TargetClosedError, PlaywrightError):
                return False

        for _click_try in range(3):
            try:
                checkbox.hover()
                time.sleep(0.3)
                checkbox.click(timeout=15_000)
                break
            except PlaywrightTimeoutError:
                if _click_try == 2:
                    raise
                time.sleep(2)
        logger.info("Checkbox toggled.")

        logger.info("Waiting for hCaptcha popup…")
        # The popup can take well over 3.5 s to render; poll instead of a single check.
        active_ctx = None
        deadline = time.time() + 20
        while active_ctx is None and time.time() < deadline:
            time.sleep(1.0)
            if _is_checked():
                logger.info("hCaptcha cleared without a visual challenge.")
                return
            for frame in page.frames:
                if "hcaptcha.com" in frame.url and "box" not in frame.url:
                    try:
                        if frame.locator(".task-grid, [class*='task-grid']").first.is_visible():
                            logger.info("Matched active challenge frame.")
                            active_ctx = frame
                            break
                    except (TargetClosedError, PlaywrightError):
                        continue
            if active_ctx is None:
                try:
                    if outer_frame.locator(".task-grid, [class*='task-grid']").first.is_visible():
                        active_ctx = outer_frame
                except (TargetClosedError, PlaywrightError):
                    pass

        if active_ctx is None:
            if _is_checked():
                return
            logger.warning("Could not isolate challenge frame.")
            return

        # Merge accumulated feedback into label sets, then warm up CLIP.
        apply_feedback_to_labels()
        _load_clip()

        step = 1
        pending_pages: list[tuple] = []  # pages of the current challenge awaiting a verdict
        while True:
            if _is_checked():
                logger.info("hCaptcha solved.")
                break

            if step > MAX_STEPS:
                logger.warning(f"[STEP LIMIT]: Reached {MAX_STEPS} steps, stopping.")
                break

            logger.info(f"--- Challenge Page Step #{step} ---")

            try:
                grid_visible = active_ctx.locator(
                    ".task-grid, [class*='task-grid']"
                ).first.is_visible()
            except (TargetClosedError, PlaywrightError):
                logger.info("Challenge frame closed.")
                break

            if not grid_visible:
                logger.info("Challenge grid closed.")
                break

            (submitted, c_key, t_labels, clicked, _prompt, t_scores, ml_log_id,
             is_img_mode, is_final_page) = solve_single_captcha_page(
                active_ctx, step=step, attempt=1
            )

            if not submitted:
                logger.info("No interactable puzzle remaining.")
                break

            spread = round(max(t_scores) - min(t_scores), 4) if t_scores else 0.0
            pending_pages.append((ml_log_id, c_key, t_labels, clicked, t_scores, spread, is_img_mode))

            verdict = _await_verdict(_is_checked, active_ctx, timeout=20 if is_final_page else 1)

            if verdict == "accepted" or is_final_page:
                # Verdict covers every page of this challenge.
                outcome = "accepted" if verdict == "accepted" else "rejected"
                if outcome == "accepted":
                    logger.info(f"[CHALLENGE]: Passed ({len(pending_pages)} pages)")
                else:
                    logger.info(f"[CHALLENGE]: Failed ({len(pending_pages)} pages)")
                for (lid, ck, lbls, clk, scs, spr, img) in pending_pages:
                    if outcome == "accepted":
                        record_step_feedback(ck, lbls, clk, step_accepted=True,
                                             score_spread=spr, scores=scs)
                    if lid:
                        finalize_step_log(lid, scs, lbls, clk, outcome, spr, is_image_mode=img)
                pending_pages = []
                if outcome == "accepted":
                    logger.info("hCaptcha solved.")
                    break
            else:
                logger.info("[PAGE]: Advanced to next page (no verdict until 'Verify')")

            step += 1

    @staticmethod
    def _extract_text(page: Page, label: str) -> str:
        locator = page.locator(f"th:has-text('{label}') + td").first
        if locator.count() > 0:
            return re.sub(r'\s+', ' ', locator.inner_text()).strip()
        return ""

    @staticmethod
    def _extract_routing_table(details_tab: Page) -> Tuple[Dict[str, Optional[RoutingPoint]], List[TSPort]]:
        html = details_tab.content()
        soup = BeautifulSoup(html, "html.parser")

        routing: Dict[str, Optional[RoutingPoint]] = {
            "Place of Receipt": None,
            "Port of Loading": None,
            "Port of Discharging": None,
            "Place of Delivery": None,
            "Final Destination": None,
        }
        ts_ports: List[TSPort] = []

        routing_table = None
        for table in soup.find_all("table"):
            if table.find(lambda tag: tag.name in ["th", "td"] and "Place of Receipt" in tag.get_text()):
                routing_table = table
                break

        rows = routing_table.find_all("tr") if routing_table else soup.find_all("tr")

        i = 0
        while i < len(rows):
            row = rows[i]
            ths = [re.sub(r'\s+', ' ', th.get_text()).strip() for th in row.find_all("th")]
            tds = [re.sub(r'\s+', ' ', td.get_text()).strip() for td in row.find_all("td")]

            if not ths and not tds:
                i += 1
                continue

            label = ths[0] if ths else ""

            # Check if this row is a Transhipment Port (T/S Port)
            if any(k in label for k in ["T/S Port", "TS Port", "Transhipment"]):
                location = tds[0] if len(tds) > 0 else ""
                vessel_in = ""
                arr_type = ths[1] if len(ths) > 1 else ""
                arr_date = ""

                if len(tds) >= 3:
                    vessel_in = tds[1]
                    arr_date = tds[2]
                elif len(tds) == 2:
                    arr_date = tds[1]

                vessel_out = ""
                dep_type = ""
                dep_date = ""

                # Check if the subsequent row is the departure leg for this T/S Port
                if i + 1 < len(rows):
                    next_row = rows[i + 1]
                    next_ths = [re.sub(r'\s+', ' ', th.get_text()).strip() for th in next_row.find_all("th")]
                    next_tds = [re.sub(r'\s+', ' ', td.get_text()).strip() for td in next_row.find_all("td")]

                    if next_ths and any("Departure" in t for t in next_ths):
                        dep_type = next_ths[0]
                        if len(next_tds) >= 2:
                            vessel_out = next_tds[0]
                            dep_date = next_tds[1]
                        elif len(next_tds) == 1:
                            dep_date = next_tds[0]
                        i += 1  # consumed departure row

                ts_ports.append(TSPort(
                    location=location,
                    vessel_voyage_in=vessel_in,
                    arrival_date_type=arr_type,
                    arrival_date=arr_date,
                    vessel_voyage_out=vessel_out,
                    departure_date_type=dep_type,
                    departure_date=dep_date,
                ))
                i += 1
                continue

            # Standard routing point
            pt = None
            if len(tds) >= 3:
                pt = RoutingPoint(
                    location=tds[0],
                    vessel_voyage=tds[1],
                    date_type=ths[1] if len(ths) > 1 else "",
                    date=tds[2],
                )
            elif len(tds) == 2:
                pt = RoutingPoint(
                    location=tds[0],
                    vessel_voyage="",
                    date_type=ths[1] if len(ths) > 1 else "",
                    date=tds[1],
                )
            elif len(tds) == 1:
                pt = RoutingPoint(location=tds[0])

            for key in routing.keys():
                if key in label:
                    routing[key] = pt
                    break

            i += 1

        return routing, ts_ports

    def navigate_and_submit(self, tracking_number: str) -> Page:
        """Load the tracking page, solve CAPTCHA, submit BL number, and wait for popups and content to fully render."""
        logger.info(f"Navigating to: {self.BASE_URL}")
        self.page.goto(self.BASE_URL, wait_until="load")

        self.solve_captcha()

        input_selector = "#q_ref_no1"
        self.page.wait_for_selector(input_selector, state="visible")
        self.page.fill(input_selector, tracking_number)
        logger.info(f"Entered BL number: {tracking_number}")

        logger.info("Clicking Query button...")
        with self.page.expect_popup() as new_tab_info:
            self.page.locator("#quick_ctnr_query").click()
        first_tab = new_tab_info.value

        # Wait for the first popup content to load
        first_tab.wait_for_load_state("load")

        # Wait for EITHER the B/L Data link OR a known "no data" indicator.
        # The tracking_data_list page can show:
        #   (a) a "B/L Data" / "Booking Data" link  → click through to details
        #   (b) "Over O/B date … data is not available."  → data too old
        #   (c) "No Data." in red  → BL not found in system
        # Cases (b) and (c) are valid responses — not failures.
        try:
            first_tab.wait_for_selector(
                "a:has-text('B/L Data'), a:has-text('Booking Data'), "
                "td:has-text('data is not available'), td:has-text('No Data')",
                timeout=30000,
            )
        except Exception:
            pass  # let the text check below decide

        page_txt = first_tab.locator("body").inner_text()
        page_txt_lower = page_txt.lower()
        if "data is not available" in page_txt_lower or "over o/b date" in page_txt_lower:
            raise BLDataUnavailableError("Over O/B date — data is not available on the site")
        if "no data" in page_txt_lower:
            raise BLDataUnavailableError("No data found for this BL number on the site")

        bl_data_link = first_tab.locator("a", has_text="B/L Data")
        booking_data_link = first_tab.locator("a", has_text="Booking Data")

        logger.info("Opening data link and waiting for details tab...")
        with first_tab.expect_popup() as details_tab_info:
            if bl_data_link.count() > 0:
                bl_data_link.first.click()
            elif booking_data_link.count() > 0:
                booking_data_link.first.click()
            else:
                raise RuntimeError("Could not find 'B/L Data' or 'Booking Data' link")

        details_tab = details_tab_info.value
        details_tab.wait_for_load_state("load")

        # Wait until background network calls finish
        try:
            details_tab.wait_for_load_state("networkidle", timeout=15000)
        except Exception:
            pass

        # Wait for the table data element to appear on screen
        try:
            details_tab.wait_for_selector("th:has-text('B/L Issue Date')", state="visible", timeout=15000)
        except Exception:
            logger.warning("Main data table took long to render, proceeding with extraction attempt...")

        return details_tab

    def extract_shipment_data(self, tracking_number: str, details_tab: Page) -> ShipmentData:
        logger.info("Extracting shipment summary and routing info...")

        # Extract totals using regex from body text
        page_text = details_tab.locator("body").inner_text()
        totals_match = re.search(r'B/L Total Quantity\s*/\s*Weight\s*:\s*.*?(?=(?:\s*Ctnr|\n|\r|$))', page_text)
        totals_text = re.sub(r'\s+', ' ', totals_match.group(0)).strip() if totals_match else ""

        routing_dict, ts_ports = self._extract_routing_table(details_tab)

        return ShipmentData(
            tracking_number=tracking_number,
            bl_issue_date=self._extract_text(details_tab, "B/L Issue Date"),
            bl_type=self._extract_text(details_tab, "B/L Type"),
            vessel_name=self._extract_text(details_tab, "Vessel Name"),
            voyage=self._extract_text(details_tab, "Voyage"),
            gate_in_date=self._extract_text(details_tab, "Gate-in Date"),
            place_of_receipt=routing_dict.get("Place of Receipt"),
            port_of_loading=routing_dict.get("Port of Loading"),
            ts_ports=ts_ports,
            port_of_discharging=routing_dict.get("Port of Discharging"),
            place_of_delivery=routing_dict.get("Place of Delivery"),
            final_destination=routing_dict.get("Final Destination"),
            totals=totals_text,
        )

    def extract_containers(self, details_tab: Page) -> List[ContainerData]:
        containers: List[ContainerData] = []
        ctnr_table = details_tab.locator("table", has=details_tab.locator("th", has_text="Ctnr No.")).first
        if ctnr_table.count() == 0:
            return containers

        rows = ctnr_table.locator("tr").all()
        for row in rows[1:]:  # skip header row
            cells = row.locator("td").all()
            if len(cells) < 9:
                continue

            container = ContainerData(
                container_number=re.sub(r'\s+', ' ', cells[1].inner_text()).strip(),
                type_size=re.sub(r'\s+', ' ', cells[2].inner_text()).strip(),
                seal_no=re.sub(r'\s+', ' ', cells[3].inner_text()).strip(),
                max_gross_weight=re.sub(r'\s+', ' ', cells[4].inner_text()).strip(),
                max_cargo_weight=re.sub(r'\s+', ' ', cells[5].inner_text()).strip(),
                package_cargo_weight=re.sub(r'\s+', ' ', cells[6].inner_text()).strip(),
                current_status=re.sub(r'\s+', ' ', cells[7].inner_text()).strip(),
                status_date=re.sub(r'\s+', ' ', cells[8].inner_text()).strip(),
            )

            ctnr_link = cells[1].locator("a").first
            if ctnr_link.count() > 0:
                logger.info(f"Fetching history for container: {container.container_number}...")
                with details_tab.expect_popup() as history_tab_info:
                    ctnr_link.click()
                history_tab = history_tab_info.value

                history_tab.wait_for_load_state("load")
                try:
                    history_tab.wait_for_load_state("networkidle", timeout=10000)
                except Exception:
                    pass

                try:
                    history_tab.wait_for_selector("th:has-text('Ctnr Date')", state="visible", timeout=10000)
                except Exception:
                    logger.warning(f"History table did not render in time for container {container.container_number}")

                try:
                    page_html = history_tab.content()
                    dfs = pd.read_html(StringIO(page_html), match="Ctnr Date")
                    if dfs:
                        df = dfs[0].fillna("")
                        df = df.apply(lambda col: col.map(lambda x: str(x).strip() if pd.notnull(x) else ""))
                        container.movement_history = df.to_dict(orient="records")
                except Exception as e:
                    logger.warning(f"Error parsing history for {container.container_number}: {e}")

                history_tab.close()

            containers.append(container)

        return containers

    def scrape_shipment(
        self, tracking_number: str
    ) -> Tuple[Optional[ShipmentData], Optional[str], Optional[bytes]]:
        """
        Returns (shipment, content, screenshot):
          - genuine failure (never reached the details page): (None, None, screenshot)
          - reached details page but no data extracted:        (None, "<no data msg>", screenshot)
          - success with data:                                 (ShipmentData, content, screenshot)
        """
        details_tab = None
        try:
            self.initialize_browser()
            details_tab = self.navigate_and_submit(tracking_number)

            # Once we've reached the details page, the run counts as successful.
            # If extraction yields nothing, report "no data for this BL number"
            # rather than treating it as a scrape failure.
            try:
                shipment = self.extract_shipment_data(tracking_number, details_tab)
                shipment.containers = self.extract_containers(details_tab)

                # Take screenshot of the details_tab instead of the default page
                shipment.screenshot = self.take_screenshot(details_tab)

                content = ShipmentFormatter.format(shipment)
                logger.info(f"WANHAI scraping completed successfully for {tracking_number}")
                return shipment, content, shipment.screenshot
            except Exception as e:
                logger.warning(f"Reached details page but no data extracted for {tracking_number}: {e}")
                screenshot = self.take_screenshot(details_tab)
                return None, f"No data found for BL number {tracking_number}.", screenshot

        except BLDataUnavailableError as e:
            logger.warning(f"[{tracking_number}] {e}")
            screenshot = self.take_screenshot() if self.page else None
            return None, str(e), screenshot

        except Exception as e:
            logger.error(f"Critical error scraping WANHAI {tracking_number}: {e}")
            # Never reached the details page — this is a genuine failure.
            screenshot = self.take_screenshot(details_tab) if details_tab else self.take_screenshot()
            return None, None, screenshot

        finally:
            self._cleanup()

    def scrape(self, tracking_number: str) -> Tuple[Optional[str], Optional[bytes]]:
        _shipment, content, screenshot = self.scrape_shipment(tracking_number)
        return content, screenshot

    def _cleanup(self):
        if self.playwright:
            try:
                self.playwright.stop()
            except Exception:
                pass
        if self.sb:
            try:
                self.sb.driver.stop()
            except Exception:
                pass


# ── Formatter ────────────────────────────────────────────────────────────

class ShipmentFormatter:
    SEP = "=" * 80
    DASH = "-" * 50
    END = "*" * 80

    @staticmethod
    def _fmt_routing_point(label: str, point: Optional[RoutingPoint]) -> str:
        if not point:
            return ""
        if point.location in ("", "---") and point.date in ("", "---") and not point.vessel_voyage:
            if point.location == "---":
                return f"{label}: ---\n"
            return ""
        parts = [point.location] if point.location and point.location != "---" else ([] if not point.location else [point.location])
        if point.vessel_voyage and point.vessel_voyage != "---":
            parts.append(point.vessel_voyage)
        if point.date_type and point.date and point.date != "---":
            parts.append(f"{point.date_type}: {point.date}")
        elif point.date and point.date != "---":
            parts.append(point.date)

        content = " | ".join(p for p in parts if p)
        if not content:
            return ""
        return f"{label}: {content}\n"

    @staticmethod
    def _fmt_ts_port(ts: TSPort) -> str:
        lines = []
        in_parts = [ts.location] if ts.location and ts.location != "---" else []
        if ts.vessel_voyage_in and ts.vessel_voyage_in != "---":
            in_parts.append(ts.vessel_voyage_in)
        if ts.arrival_date_type and ts.arrival_date and ts.arrival_date != "---":
            in_parts.append(f"{ts.arrival_date_type}: {ts.arrival_date}")
        elif ts.arrival_date and ts.arrival_date != "---":
            in_parts.append(f"Arrival: {ts.arrival_date}")
        if in_parts:
            lines.append(f"T/S Port: {' | '.join(in_parts)}\n")

        out_parts = [ts.location] if ts.location and ts.location != "---" else []
        if ts.vessel_voyage_out and ts.vessel_voyage_out != "---":
            out_parts.append(ts.vessel_voyage_out)
        if ts.departure_date_type and ts.departure_date and ts.departure_date != "---":
            out_parts.append(f"{ts.departure_date_type}: {ts.departure_date}")
        elif ts.departure_date and ts.departure_date != "---":
            out_parts.append(f"Departure: {ts.departure_date}")
        if len(out_parts) > 1 or (len(out_parts) == 1 and not in_parts):
            lines.append(f"T/S Port: {' | '.join(out_parts)}\n")

        return "".join(lines)

    @staticmethod
    def format(data: ShipmentData) -> str:
        S = ShipmentFormatter
        parts = []

        # ── Shipment Summary ────────────────────────────────────────────
        parts.append(S.SEP + "\n")
        parts.append(S.SEP + "\n")
        parts.append("SHIPMENT SUMMARY\n")
        parts.append(S.SEP + "\n\n")
        parts.append(f"Bill of Lading number\n{data.tracking_number}\n")
        parts.append(f"B/L Issue Date\n{data.bl_issue_date}\n")
        parts.append(f"B/L Type\n{data.bl_type}\n")
        parts.append(f"Vessel / Voyage\n{data.vessel_name} / {data.voyage}\n")
        parts.append(f"Gate-in Date\n{data.gate_in_date}\n\n")

        # ── Routing ─────────────────────────────────────────────────────
        parts.append("ROUTING\n")
        parts.append(S.DASH + "\n")
        parts.append(S._fmt_routing_point("Place of Receipt", data.place_of_receipt))
        parts.append(S._fmt_routing_point("Port of Loading", data.port_of_loading))
        for ts in data.ts_ports:
            parts.append(S._fmt_ts_port(ts))
        parts.append(S._fmt_routing_point("Port of Discharging", data.port_of_discharging))
        parts.append(S._fmt_routing_point("Place of Delivery", data.place_of_delivery))
        parts.append(S._fmt_routing_point("Final Destination", data.final_destination))
        parts.append(S.DASH + "\n\n")

        if data.totals:
            parts.append(f"{data.totals}\n\n")

        # ── Containers ──────────────────────────────────────────────────
        logger.info(f"Formatting {len(data.containers)} containers")

        for idx, container in enumerate(data.containers, 1):
            parts.append(S.SEP + "\n")
            parts.append(f"CONTAINER {chr(64 + idx)}: {container.container_number}\n")
            parts.append(S.SEP + "\n\n")

            parts.append("CONTAINER DETAILS:\n")
            parts.append(S.DASH + "\n")
            parts.append(f"{container.container_number}|{container.type_size}\n")
            parts.append(f"Seal No: {container.seal_no}\n")
            parts.append(f"Max Gross Weight: {container.max_gross_weight}\n")
            parts.append(f"Max Cargo Weight: {container.max_cargo_weight}\n")
            parts.append(f"Package Cargo Weight: {container.package_cargo_weight}\n")
            parts.append(f"Current Status: {container.current_status} ({container.status_date})\n")
            parts.append(S.DASH + "\n\n")

            parts.append("MILESTONE TRACKING:\n")
            parts.append(S.DASH + "\n")
            for event in container.movement_history:
                line = " | ".join(f"{k}: {v}" for k, v in event.items() if v)
                parts.append(f"{line}\n")
            parts.append(S.DASH + "\n\n")

        parts.append(S.END + "\n")
        return "".join(parts)


# ── Structured output helpers ──────────────────────────────────────────────

def shipment_has_data(shipment: Optional[ShipmentData]) -> bool:
    """True when the shipment carries at least one meaningful field."""
    if shipment is None:
        return False
    return bool(
        shipment.bl_issue_date
        or shipment.vessel_name
        or shipment.voyage
        or shipment.totals
        or shipment.containers
        or shipment.port_of_loading
        or shipment.port_of_discharging
    )


def _routing_rows(shipment: ShipmentData) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []

    def _add(stage: str, pt: Optional[RoutingPoint]):
        if pt:
            rows.append({
                "Stage": stage,
                "Location": pt.location,
                "Vessel/Voyage": pt.vessel_voyage,
                "Date Type": pt.date_type,
                "Date": pt.date,
            })

    _add("Place of Receipt", shipment.place_of_receipt)
    _add("Port of Loading", shipment.port_of_loading)
    for ts in shipment.ts_ports:
        rows.append({
            "Stage": "T/S Port (In)",
            "Location": ts.location,
            "Vessel/Voyage": ts.vessel_voyage_in,
            "Date Type": ts.arrival_date_type,
            "Date": ts.arrival_date,
        })
        rows.append({
            "Stage": "T/S Port (Out)",
            "Location": ts.location,
            "Vessel/Voyage": ts.vessel_voyage_out,
            "Date Type": ts.departure_date_type,
            "Date": ts.departure_date,
        })
    _add("Port of Discharging", shipment.port_of_discharging)
    _add("Place of Delivery", shipment.place_of_delivery)
    _add("Final Destination", shipment.final_destination)
    return rows


def shipment_to_excel(shipment: ShipmentData, path: str) -> None:
    """Write the structured shipment to a multi-sheet .xlsx file."""
    summary = {
        "Bill of Lading Number": shipment.tracking_number,
        "B/L Issue Date": shipment.bl_issue_date,
        "B/L Type": shipment.bl_type,
        "Vessel Name": shipment.vessel_name,
        "Voyage": shipment.voyage,
        "Gate-in Date": shipment.gate_in_date,
        "Totals": shipment.totals,
    }

    container_rows = [{
        "Container Number": c.container_number,
        "Type/Size": c.type_size,
        "Seal No": c.seal_no,
        "Max Gross Weight": c.max_gross_weight,
        "Max Cargo Weight": c.max_cargo_weight,
        "Package Cargo Weight": c.package_cargo_weight,
        "Current Status": c.current_status,
        "Status Date": c.status_date,
    } for c in shipment.containers]

    milestone_rows: List[Dict[str, Any]] = []
    for c in shipment.containers:
        for event in c.movement_history:
            milestone_rows.append({"Container Number": c.container_number, **event})

    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        pd.DataFrame([summary]).to_excel(xl, sheet_name="Summary", index=False)
        pd.DataFrame(_routing_rows(shipment) or [{"Stage": "", "Location": "", "Vessel/Voyage": "", "Date Type": "", "Date": ""}]).to_excel(xl, sheet_name="Routing", index=False)
        pd.DataFrame(container_rows or [{"Container Number": ""}]).to_excel(xl, sheet_name="Containers", index=False)
        if milestone_rows:
            pd.DataFrame(milestone_rows).to_excel(xl, sheet_name="Milestones", index=False)


# ── Public entry point ───────────────────────────────────────────────────

async def scrape_wanhai_bl(bl_number: str) -> Tuple[Optional[str], Optional[bytes]]:
    scraper = WanhaiScraper()
    return await asyncio.to_thread(scraper.scrape, bl_number)


async def scrape_wanhai_bl_single(bl_number: str) -> None:
    """Scrape a single BL number and print the result (dev/debug helper)."""
    result, screenshot_bytes = await scrape_wanhai_bl(bl_number)

    if screenshot_bytes:
        logger.info("Displaying screenshot")
        try:
            import io as _io
            img = Image.open(_io.BytesIO(screenshot_bytes))
            img.show()
        except Exception:
            pass

    if result:
        logger.info("=== SCRAPING SUCCESS ===")
        print(result)
    else:
        logger.warning("=== SCRAPING FAILED - NO DATA ===")
        print("No data found")


# ── Batch runner ─────────────────────────────────────────────────────────

def _safe_filename(bl: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "_", bl).strip() or "unknown"


def _write_csv(csv_path: str, results: list) -> None:
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["BL Number", "Status", "Data Available", "Note"])
        writer.writerows(results)


def run_training_pipeline() -> None:
    """Run dataset builder and trainer after batch completes."""
    logger.info("\n" + "="*60)
    logger.info("TRAINING PIPELINE — Building datasets and training classifiers")
    logger.info("="*60)

    try:
        # Step 1: Build datasets from step logs
        logger.info("\n[TRAIN STEP 1]: Building datasets from step logs…")
        dataset_results = build_datasets()
        if dataset_results:
            logger.info(f"[DATASETS BUILT]: {len(dataset_results)} challenge types")
            for key, count in dataset_results.items():
                logger.info(f"  - '{key}': +{count} samples")
        else:
            logger.warning("[DATASETS]: No new datasets built — not enough step logs collected yet.")
            return

        # Step 2: Train classifiers
        logger.info("\n[TRAIN STEP 2]: Training classifiers…")
        trained_keys = train_all()
        if trained_keys:
            logger.info(f"[CLASSIFIERS TRAINED]: {len(trained_keys)} models")
            for key in trained_keys:
                logger.info(f"  - '{key}'")
            logger.info("\n✓ Training complete! Trained models will be used in next scrape run.")
        else:
            logger.warning("[TRAIN]: No classifiers trained — datasets lack sufficient samples per class.")
            logger.info(f"   (Need >= 10 samples per class; build more step logs by running more scrapes)")

    except Exception as e:
        logger.error(f"[TRAIN ERROR]: {e}")
        logger.warning("Training pipeline failed, but scraping succeeded. Continuing.")


def run_batch(input_path: str = "bl_num.txt", out_dir: str = "output", enable_training: bool = False) -> None:
    if not os.path.exists(input_path):
        logger.error(f"Input file not found: {input_path}")
        return

    bl_numbers = [
        line.strip() for line in open(input_path, encoding="utf-8")
        if line.strip() and not line.startswith("#")
    ]
    if not bl_numbers:
        logger.error(f"No BL numbers found in {input_path}")
        return

    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(out_dir, f"batch_results_{ts}.csv")

    results: list = []
    total = len(bl_numbers)
    logger.info(f"Starting batch: {total} BLs → results in {out_dir}/")

    for idx, bl in enumerate(bl_numbers, 1):
        logger.info(f"\n{'='*60}\n[{idx}/{total}] Scraping BL: {bl}\n{'='*60}")
        status, data_available, note = "Failure", "No", ""
        try:
            scraper = WanhaiScraper()
            shipment, content, _screenshot = scraper.scrape_shipment(bl)

            if content is None:
                status, data_available, note = "Failure", "No", "Did not reach details page"
            elif shipment is None:
                # Site confirmed BL but data explicitly unavailable (e.g. over O/B date)
                status, data_available, note = "Success", "No", content
            elif shipment_has_data(shipment):
                status, data_available = "Success", "Yes"
                excel_path = os.path.join(out_dir, f"{_safe_filename(bl)}.xlsx")
                try:
                    shipment_to_excel(shipment, excel_path)
                    note = f"Excel: {os.path.basename(excel_path)}"
                    logger.info(f"[SAVED EXCEL]: {excel_path}")
                except Exception as e:
                    note = f"Excel write failed: {e}"
                    logger.warning(note)
            else:
                status, data_available, note = "Success", "No", "No data for this BL number"
        except Exception as e:
            status, data_available, note = "Failure", "No", f"Unexpected error: {e}"
            logger.error(f"[{bl}] {note}")

        logger.info(f"[RESULT] {bl}: {status} (data available: {data_available})")
        results.append((bl, status, data_available, note))
        _write_csv(csv_path, results)  # flush after every BL

    succeeded = sum(1 for _, s, _, _ in results if s == "Success")
    with_data  = sum(1 for _, _, d, _ in results if d == "Yes")
    logger.info(
        f"\n{'='*60}\nDONE — {total} BLs | "
        f"Success: {succeeded} | Failure: {total - succeeded} | With data: {with_data}\n"
        f"CSV: {csv_path}\n{'='*60}"
    )

    # Run training pipeline if enabled
    if enable_training:
        run_training_pipeline()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] not in ("batch",):
        # Single BL mode: python wanhai_scraper.py 025G700424
        asyncio.run(scrape_wanhai_bl_single(sys.argv[1]))
    else:
        # Batch mode: python wanhai_scraper.py [batch] [input] [output] [Train=YES]
        # Examples:
        #   python wanhai_scraper.py                    # batch mode, default files
        #   python wanhai_scraper.py batch              # explicit batch
        #   python wanhai_scraper.py batch bl.txt out   # custom input/output
        #   python wanhai_scraper.py batch bl.txt out Train=YES  # batch + train after
        input_file = sys.argv[2] if len(sys.argv) > 2 else "bl_num.txt"
        output_dir = sys.argv[3] if len(sys.argv) > 3 else "output"
        enable_training = any(arg.lower() == "train=yes" for arg in sys.argv[4:])

        if enable_training:
            logger.info("[CLI ARG]: Training enabled after batch completes")

        run_batch(input_file, output_dir, enable_training=enable_training)
