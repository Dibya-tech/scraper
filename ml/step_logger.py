"""
ml/step_logger.py — persist per-step metadata alongside grid screenshots.

Each captured step writes two files into step_logs/:
  {log_id}.png   — raw bytes of the grid element screenshot (3×3 tiles)
  {log_id}.json  — metadata: challenge_key, scores, clicks, outcome, site

The main solver script calls:
  1. log_id = save_step_log(grid_bytes, challenge_key, challenge_text, step, attempt, site)
  2. finalize_step_log(log_id, clip_scores, tile_labels, clicked_tiles, outcome)

This decouples capture (which happens inside the Playwright context) from
outcome labeling (which happens after submit + redirect detection).
"""
import os
import json
from datetime import datetime

from .config import STEP_LOGS_DIR


def save_step_log(
    grid_bytes: bytes,
    challenge_key: str | None,
    challenge_text: str,
    step: int,
    attempt: int,
    site: str = "wanhai",
    ref_img_bytes: bytes | None = None,
) -> str:
    """
    Save the raw grid PNG and an empty-outcome JSON stub.
    If ref_img_bytes is provided, also saves {log_id}_ref.png.
    Returns the log_id (filename stem, no extension).
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]  # ms-level unique
    log_id = f"{site}_{ts}_s{step}_a{attempt}"

    png_path  = os.path.join(STEP_LOGS_DIR, f"{log_id}.png")
    json_path = os.path.join(STEP_LOGS_DIR, f"{log_id}.json")

    with open(png_path, "wb") as f:
        f.write(grid_bytes)

    has_ref = False
    if ref_img_bytes:
        ref_path = os.path.join(STEP_LOGS_DIR, f"{log_id}_ref.png")
        with open(ref_path, "wb") as f:
            f.write(ref_img_bytes)
        has_ref = True

    meta = {
        "log_id":         log_id,
        "site":           site,
        "challenge_key":  challenge_key,
        "challenge_text": challenge_text,
        "step":           step,
        "attempt":        attempt,
        "has_ref_image":  has_ref,
        "is_image_mode":  None,   # filled by finalize_step_log
        "clip_scores":    None,
        "tile_labels":    None,
        "clicked_tiles":  None,
        "outcome":        None,   # "accepted" | "rejected"
        "score_spread":   None,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return log_id


def finalize_step_log(
    log_id: str,
    clip_scores: list[float],
    tile_labels: list[str | None],
    clicked_tiles: list[int],
    outcome: str,
    score_spread: float = 0.0,
    is_image_mode: bool = False,
):
    """
    Fill in the outcome fields after the solver knows whether the step
    was accepted or rejected.  outcome must be 'accepted' or 'rejected'.
    """
    json_path = os.path.join(STEP_LOGS_DIR, f"{log_id}.json")
    if not os.path.exists(json_path):
        return

    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    meta["clip_scores"]   = clip_scores
    meta["tile_labels"]   = tile_labels
    meta["clicked_tiles"] = clicked_tiles
    meta["outcome"]       = outcome
    meta["score_spread"]  = score_spread
    meta["is_image_mode"] = is_image_mode
    # v2: outcome is the challenge-level verdict (hCaptcha judges all pages at "Verify").
    # v1 logs labelled page advances as rejections and are unusable for training.
    meta["label_version"] = 2

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def count_logs(site: str | None = None) -> dict[str, int]:
    """Return counts of finalized logs grouped by challenge_key."""
    counts: dict[str, int] = {}
    for fname in os.listdir(STEP_LOGS_DIR):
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
        if site and meta.get("site") != site:
            continue
        key = meta.get("challenge_key") or "unknown"
        counts[key] = counts.get(key, 0) + 1
    return counts
