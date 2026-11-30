"""
wanhai_local_model_qwen2.5-1.5b.py

Two-stage local hCaptcha solver — no cloud API, no GPU required.

  Stage 1 — CLIP ViT-B/32 (open_clip, CPU):
      Scores each tile by image-image cosine similarity against the
      challenge reference image.  Falls back to text-image if no reference.
      ~1–2 s for all 9 tiles on AMD Zen 3.

  Stage 2 — Local LLM (qwen2.5:3b via Ollama):
      Receives CLIP scores + challenge text and reasons about which tiles
      match.  Falls back to gap-detection if Ollama is unavailable.

Total per challenge page: ~3–5 s  (vs ~25 s with cloud VLM)

Setup (once):
    pip install open_clip_torch playwright
    python -m playwright install chromium
"""

import os
import sys
import time
import re
import cv2
import numpy as np
from datetime import datetime

# Pre-load System32 C++ runtime DLLs before conda's older msvcp140.dll gets
# pulled in (conda ships v14.27 which crashes on this machine; System32 has a
# newer version that works).
import ctypes as _ctypes
for _dll in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
    try:
        _ctypes.CDLL(f"C:/Windows/System32/{_dll}")
    except OSError:
        pass

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

import torch
import open_clip
from PIL import Image

from playwright.sync_api import sync_playwright, Error as PlaywrightError, TimeoutError as PlaywrightTimeoutError
from playwright._impl._errors import TargetClosedError

# ML pipeline — step logging + trained-classifier inference (optional, falls back gracefully)
try:
    from ml import save_step_log, finalize_step_log, predict_from_embeddings, is_trained
    _ML_AVAILABLE = True
except ImportError:
    _ML_AVAILABLE = False
    def save_step_log(*a, **kw): return None
    def finalize_step_log(*a, **kw): pass
    def predict_from_embeddings(*a, **kw): return None
    def is_trained(*a, **kw): return False

# ── Constants ─────────────────────────────────────────────────────────────────

URL = "https://www.wanhai.com"
SUCCESS_REDIRECT_URL = "https://www.wanhai.com/views/Main.xhtml"

STAGE2_MODEL = "phi3.5:3.8b"
OLLAMA_URL   = "http://localhost:11434/api/generate"
MAX_STEPS    = 10

TEMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp")
os.makedirs(TEMP_DIR, exist_ok=True)

# ── Stage 1: CLIP ViT-B/32 loaded once at startup ────────────────────────────

_clip_model     = None
_clip_preprocess = None
_clip_tokenizer  = None


def _load_clip():
    global _clip_model, _clip_preprocess, _clip_tokenizer
    if _clip_model is None:
        print("[STAGE1]: Loading CLIP ViT-B/32 (first run downloads ~350 MB)…")
        _clip_model, _, _clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32-quickgelu", pretrained="openai"
        )
        _clip_model.eval()
        _clip_tokenizer = open_clip.get_tokenizer("ViT-B-32-quickgelu")
        print("[STAGE1]: CLIP ViT-B/32 ready.")


# ── Curated label datalake (hcaptcha-challenger style) ────────────────────────
# Maps keyword → {positive: [...], negative: [...]}
# Positive = things that ARE the answer; negative = common distractors.
# Add new challenge types here as they appear in the wild.
# ── Label datalake — loaded from disk, updated by feedback ───────────────────

import json as _json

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
        print(f"[FEEDBACK]: Skipped (low confidence spread={score_spread:.4f})")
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
        print(f"[FEEDBACK]: Skipped {skipped_low} low-confidence clicked tiles (below median score)")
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
        print(f"[AUTO-SEED]: New challenge type '{key}' added to labels.json")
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
    _label_key_check = _match_challenge_key(challenge_text)
    if ref_pil is not None and _label_key_check in _TEXT_PREFERRED_KEYS:
        print(f"[CLIP MODE]: overriding to text-image for '{_label_key_check}' (curated labels preferred)")
        ref_pil = None  # drop ref image, fall through to text-image branch

    if ref_pil is not None:
        print("[CLIP MODE]: image-image (reference image found)")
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
        print(f"[CLIP MODE]: curated labels '{label_key}' ({len(pos_labels)}pos / {len(neg_labels)}neg)")
        if not pos_labels:
            # Auto-seeded key with no labels yet — fall through to expanded fallback
            label_key = None
    if not label_key:
        # Unknown challenge type — expand query into several variants and use
        # universal distractors as negatives. Auto-seed for future vote accumulation.
        query = _build_text_query(challenge_text)
        pos_labels = _expand_query_labels(query)
        neg_labels = UNIVERSAL_NEGATIVES
        bare_pos = pos_labels  # keep full "a photo of …" strings as label names
        bare_neg = neg_labels
        label_key = _auto_seed_challenge_key(challenge_text)
        print(f"[CLIP MODE]: fallback expanded '{query}' ({len(pos_labels)}pos / {len(neg_labels)}neg)")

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


def pick_tiles(scores: list, is_image_mode: bool = False, threshold: float = 0.0) -> list:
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
    else:
        # Raw contrastive score > 0 means the tile is closer to a positive label
        # than to every curated distractor. 9/9 positive means the negatives don't
        # cover this grid, so fall back to the largest gap.
        n_pos = sum(1 for _, s in indexed if s > threshold)
        final_cut = max(1, n_pos) if n_pos < 9 else best_cut

    selected = sorted(idx for idx, _ in indexed[:final_cut])
    method = "gap+margin" if is_image_mode else "pos>neg"
    print(f"[SELECT ({method})]: top-{final_cut} tiles (gap={best_gap:.4f}) -> {selected}")
    return selected


# ── Helpers ───────────────────────────────────────────────────────────────────

def check_redirect_success(page) -> bool:
    try:
        if SUCCESS_REDIRECT_URL in page.url:
            print(f"[SUCCESS]: Redirected to {page.url}")
            return True
    except Exception:
        pass
    return False


def _bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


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
        print("[GRID ERROR]: Could not get grid bounding box.")
        return _no_data

    tile_h = int(grid_box["height"] / 3)
    tile_w = int(grid_box["width"]  / 3)
    gx     = int(grid_box["x"])
    gy     = int(grid_box["y"])

    ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(TEMP_DIR, f"{ts}_step{step}_attempt{attempt}.png")
    with open(save_path, "wb") as f:
        f.write(body_bytes)
    print(f"[SAVED]: {save_path}")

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
    print(f"[PROMPT]: {challenge_text!r}")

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
        print("[GRID ERROR]: Could not decode grid screenshot.")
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
                    print(f"[REF IMAGE]: Found via '{ref_sel}' ({ref_bgr.shape[1]}×{ref_bgr.shape[0]})")
                    break
        except Exception:
            continue

    # Classify the reference image so we can tell the LLM what to look for
    ref_label = None
    if ref_pil is not None:
        ref_label, _, ref_top3 = classify_image(ref_pil)
        print(f"[REF CLASSIFY]: {ref_top3}")
    else:
        print("[REF IMAGE]: Not found -- falling back to text-image CLIP mode")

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
            print(f"[ML]: Universal classifier active — scores blended ({challenge_key})")
            scores = [round(s, 4) for s in ml_scores]

    for tid, (s, lbl) in enumerate(zip(scores, tile_labels), 1):
        lbl_str = f" ({lbl})" if lbl else ""
        print(f"[Tile {tid}]: CLIP score={s:.4f}{lbl_str}")

    # ── Stage 2: select tiles ──
    target_tiles = None

    if is_image_mode:
        # Image-image: CLIP scores are highly discriminative (0.6-0.93 range),
        # so the deterministic gap+margin algorithm works well.
        target_tiles = pick_tiles(scores, is_image_mode=True)
        print(f"[SELECT via gap+margin]: Tiles {target_tiles}")
    else:
        target_tiles = pick_tiles(scores, is_image_mode=False,
                                  threshold=_TEXT_THRESHOLDS.get(challenge_key, 0.0))
        print(f"[SELECT via pos>neg]: Tiles {target_tiles}")

    if not target_tiles:
        print("[SELECT]: No tiles selected.")
        return _no_data

    # ── Re-locate grid after inference and click tiles ──
    time.sleep(0.3)
    try:
        grid_el = challenge_context.locator(".task-grid, [class*='task-grid']").first
        grid_el.wait_for(state="visible", timeout=12_000)
    except (TargetClosedError, PlaywrightError) as e:
        print(f"[GRID ERROR]: {e}")
        return _no_data

    click_tile_w = grid_box["width"]  / 3
    click_tile_h = grid_box["height"] / 3

    for tid in sorted(target_tiles):
        row      = (tid - 1) // 3
        col      = (tid - 1) % 3
        center_x = int(col * click_tile_w + click_tile_w / 2)
        center_y = int(row * click_tile_h + click_tile_h / 2)
        lbl_str = f":{tile_labels[tid - 1]}" if tile_labels and tile_labels[tid - 1] else ""
        print(f" -> [CLICK]: Tile #{tid}{lbl_str} (Row {row+1}, Col {col+1})")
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
            print(f"Clicking submit ('{btn_text}')…")
            submit.click()
            time.sleep(2.5)
            return (True, challenge_key, tile_labels, list(target_tiles), challenge_text, scores,
                    _ml_log_id, is_image_mode, is_final_page)
        for btn in challenge_context.locator("button").all():
            try:
                if btn.is_visible() and btn.is_enabled():
                    lbl = btn.inner_text().strip().lower()
                    if any(w in lbl for w in ("submit", "verify", "check", "next")) or lbl == "":
                        print(f"[SUBMIT fallback]: '{lbl}'")
                        btn.click()
                        time.sleep(2.5)
                        return (True, challenge_key, tile_labels, list(target_tiles), challenge_text, scores,
                                _ml_log_id, is_image_mode, "verify" in lbl)
            except (TargetClosedError, PlaywrightError):
                continue
    except (TargetClosedError, PlaywrightError):
        return _no_data
    return _no_data


# ── Iteration runner ──────────────────────────────────────────────────────────

_TRY_AGAIN_RE = re.compile(r"try again", re.I)


def _await_verdict(page, challenge_ctx, timeout: float) -> str | None:
    """
    After a submit, wait for hCaptcha's verdict. The success redirect can take
    well over 6 s, so only fail early on positive evidence ("Please try again").
    Returns "accepted", "rejected", or None (no verdict yet: a non-final page).
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if check_redirect_success(page):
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

def run_single_iteration(p, iteration_num: int) -> tuple[int, int, bool]:
    print(f"\n{'='*55}")
    print(f"  ITERATION {iteration_num} — Starting fresh browser session")
    print(f"{'='*55}")

    browser = p.chromium.launch(headless=False, args=["--start-maximized"])
    context = browser.new_context(
        user_agent=(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/155.0.0.0 Safari/537.36"
        ),
        no_viewport=True,
    )
    page          = context.new_page()
    max_step      = 0
    rejections    = 0
    success       = False

    try:
        print(f"Navigating to {URL}…")
        page.goto(URL, wait_until="domcontentloaded")
    except PlaywrightError as e:
        print(f"[NETWORK ERROR]: {e}")
        context.close()
        browser.close()
        return max_step, rejections, False

    if check_redirect_success(page):
        context.close()
        browser.close()
        return max_step, rejections, True

    try:
        page.wait_for_selector("#main-iframe", timeout=8_000)
    except PlaywrightTimeoutError:
        pass

    if page.locator("#main-iframe").is_visible():
        print("Security challenge detected…")
        outer_frame = page.frame_locator("#main-iframe")

        checkbox_frame = outer_frame.frame_locator(
            "iframe[title='Widget containing checkbox for hCaptcha security challenge']"
        )
        checkbox = checkbox_frame.locator("#checkbox")
        checkbox.wait_for(timeout=15_000)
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
        print("Checkbox toggled.")

        print("Waiting for hCaptcha popup…")
        # The popup can take well over 3.5 s to render; poll instead of a single check.
        active_ctx = None
        deadline = time.time() + 20
        while active_ctx is None and time.time() < deadline:
            time.sleep(1.0)
            if check_redirect_success(page):
                break
            for frame in page.frames:
                if "hcaptcha.com" in frame.url and "box" not in frame.url:
                    try:
                        if frame.locator(".task-grid, [class*='task-grid']").first.is_visible():
                            print("Matched active challenge frame.")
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

        if active_ctx is None and check_redirect_success(page):
            success = True
        elif active_ctx is not None:
            step = 1
            pending_pages: list[tuple] = []  # pages of the current challenge awaiting a verdict
            while True:
                if check_redirect_success(page):
                    success  = True
                    break

                if step > MAX_STEPS:
                    print(f"[STEP LIMIT]: Reached {MAX_STEPS} steps, stopping.")
                    break

                print(f"\n--- Challenge Page Step #{step} ---")

                try:
                    grid_visible = active_ctx.locator(
                        ".task-grid, [class*='task-grid']"
                    ).first.is_visible()
                except (TargetClosedError, PlaywrightError):
                    print("Challenge frame closed.")
                    break

                if not grid_visible:
                    print("Challenge grid closed.")
                    break

                (submitted, c_key, t_labels, clicked, _prompt, t_scores, ml_log_id,
                 is_img_mode, is_final_page) = solve_single_captcha_page(
                    active_ctx, step=step, attempt=iteration_num
                )
                max_step = max(max_step, step)

                if not submitted:
                    print("No interactable puzzle remaining.")
                    break

                spread = round(max(t_scores) - min(t_scores), 4) if t_scores else 0.0
                pending_pages.append((ml_log_id, c_key, t_labels, clicked, t_scores, spread, is_img_mode))

                verdict = _await_verdict(page, active_ctx, timeout=20 if is_final_page else 1)

                if verdict == "accepted" or is_final_page:
                    # Verdict covers every page of this challenge.
                    outcome = "accepted" if verdict == "accepted" else "rejected"
                    if outcome == "accepted":
                        print(f"[CHALLENGE]: Passed ({len(pending_pages)} pages)")
                    else:
                        rejections += 1
                        print(f"[CHALLENGE]: Failed ({len(pending_pages)} pages) [failure #{rejections}]")
                    for (lid, ck, lbls, clk, scs, spr, img) in pending_pages:
                        if outcome == "accepted":
                            record_step_feedback(ck, lbls, clk, step_accepted=True,
                                                 score_spread=spr, scores=scs)
                        if lid:
                            finalize_step_log(lid, scs, lbls, clk, outcome, spr, is_image_mode=img)
                    pending_pages = []
                else:
                    print("[PAGE]: Advanced to next page (no verdict until 'Verify')")

                step += 1
        else:
            print("Could not isolate challenge frame.")

        print("Waiting for final validation…")
        try:
            page.wait_for_load_state("load", timeout=5_000)
        except (PlaywrightTimeoutError, TargetClosedError, PlaywrightError):
            pass

        try:
            if check_redirect_success(page):
                success = True
        except (TargetClosedError, PlaywrightError):
            pass

    context.close()
    browser.close()
    return max_step, rejections, success


def run_iterations(num_iterations: int = 5) -> None:
    # Merge accumulated feedback into label sets before starting
    apply_feedback_to_labels()
    # Warm up Stage 1 model before launching browser
    _load_clip()

    results: list[tuple[int, int, int, str]] = []

    with sync_playwright() as p:
        for i in range(1, num_iterations + 1):
            try:
                max_steps, rejects, success = run_single_iteration(p, i)
            except Exception as exc:
                print(f"\n[ERROR] Iteration {i} crashed: {exc}")
                max_steps, rejects, success = 0, 0, False
            outcome = "Success" if success else "Failure"
            results.append((i, max_steps, rejects, outcome))
            print(f"\n[RESULT] Iteration {i}, steps={max_steps}, rejections={rejects}, {outcome}")

    total     = len(results)
    successes = sum(1 for _, _, _, o in results if o == "Success")

    lines = [
        "=" * 63,
        "  SUMMARY",
        "=" * 63,
        f"  {'Iteration':<12} {'Max Steps':<12} {'Rejections':<12} {'Outcome'}",
        "  " + "-" * 48,
        *[f"  {i:<12} {s:<12} {r:<12} {o}" for i, s, r, o in results],
        "=" * 63,
        f"  Total: {total} | Succeeded: {successes} | Failed: {total - successes}",
        "=" * 63,
    ]
    for line in lines:
        print(line)

    ts          = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(os.getcwd(), f"report_local_{ts}.txt")
    with open(report_path, "w") as f:
        f.write(f"Run started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Stage1      : CLIP ViT-B/32 (open_clip, CPU)\n")
        f.write(f"Stage2      : Gap-detection (deterministic)\n")
        f.write(f"Iterations  : {total}\n\n")
        f.write("\n".join(lines) + "\n")

    print(f"\n[REPORT]: Saved to {report_path}")


if __name__ == "__main__":
    run_iterations(num_iterations=int(sys.argv[1]) if len(sys.argv) > 1 else 10)
