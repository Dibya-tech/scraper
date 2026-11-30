"""
label_verifier.py — Post-batch label quality auditor using a local Ollama VLM.

Three verification passes per batch:
  1. VISION TILE CHECK   — VLM looks at each saved grid tile and confirms its label
  2. SEMANTIC AUDIT      — Text model audits labels.json for misclassified entries
  3. STATS ANALYSIS      — Text model flags labels with bad pos/neg ratios in feedback.json

Usage:
    python label_verifier.py                      # audit last 10 runs
    python label_verifier.py --batch 20           # audit last N runs
    python label_verifier.py --apply              # auto-patch labels.json after audit
    python label_verifier.py --vision-model qwen2-vl  --text-model phi3
    python label_verifier.py --skip-vision        # only semantic + stats (faster, no VLM)
"""

import argparse
import json
import os
import sys
import io
import base64
import tempfile
from pathlib import Path
from datetime import datetime
from typing import Optional

import ollama

HERE = Path(__file__).parent
STEP_LOGS_DIR = HERE / "ml" / "step_logs"
LABELS_PATH   = HERE / "labels.json"
FEEDBACK_PATH = HERE / "feedback.json"
REPORTS_DIR   = HERE / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

DEFAULT_VISION_MODEL = "qwen2.5vl:7b"   # alternatives: moondream:latest
DEFAULT_TEXT_MODEL   = "qwen2.5:3b"    # alternatives: phi3.5:3.8b, llama3.2:3b


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

VISION_TILE_PROMPT = """\
You are verifying a single image tile from an hCaptcha challenge.

Challenge instruction: "Click all images that show {challenge_key}"
This tile has been classified as: "{tile_label}"
The tile was {click_status} (tile #{tile_num} of 9).

Look at the image carefully and answer:
1. Does this tile actually contain "{tile_label}"?
2. Should this tile be clicked for the "{challenge_key}" theme?
3. What do you see?

Respond with ONLY valid JSON, no markdown, no extra text:
{{"label_match": true|false|null, "theme_match": true|false|null, "description": "one short sentence"}}

null means you are unsure."""

SEMANTIC_AUDIT_PROMPT = """\
You are auditing a CAPTCHA answer key for the theme "{challenge_key}".

The challenge says "Click all images that show a {challenge_key}".

POSITIVE labels (tiles that SHOULD be clicked):
{positive_list}

NEGATIVE labels (distractor tiles that should NOT be clicked):
{negative_list}

Task: Identify any entries that seem misclassified or borderline.
- A suspicious POSITIVE is something not typically found in a {challenge_key} context.
- A suspicious NEGATIVE is something that COULD reasonably appear in a {challenge_key}.
- Borderline entries are context-dependent (sometimes yes, sometimes no).

Respond with ONLY valid JSON, no markdown, no extra text:
{{"suspicious_positives": [{{"label": "...", "reason": "..."}}], "suspicious_negatives": [{{"label": "...", "reason": "..."}}], "borderline": [{{"label": "...", "reason": "..."}}]}}

If nothing is wrong return: {{"suspicious_positives": [], "suspicious_negatives": [], "borderline": []}}"""

STATS_AUDIT_PROMPT = """\
You are analyzing CAPTCHA label performance data for the "{challenge_key}" theme.

Each label has:
  pos = number of times clicking it contributed to challenge acceptance
  neg = number of times clicking it contributed to challenge rejection

Label statistics:
{stats_table}

Rules:
- A positive label with accuracy below 0.40 (more rejections than acceptances) is unreliable → suggest demoting to negative.
- A negative label that accumulated any pos votes might actually belong → flag for review.
- Labels with fewer than 3 total votes are too sparse to judge → mark as low_data.

Respond with ONLY valid JSON, no markdown, no extra text:
{{"demote_to_negative": [{{"label": "...", "current_list": "positive", "pos": 0, "neg": 0, "accuracy": 0.0, "reason": "..."}}], "flag_for_review": [{{"label": "...", "current_list": "negative", "pos": 0, "neg": 0, "reason": "..."}}], "low_data": [{{"label": "...", "pos": 0, "neg": 0}}]}}

If nothing to flag return: {{"demote_to_negative": [], "flag_for_review": [], "low_data": []}}"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _pil_to_path(tile) -> str:
    """Save a PIL image to a temp file and return the path."""
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tile.save(tmp.name)
    tmp.close()
    return tmp.name


def _call_ollama_text(model: str, prompt: str) -> str:
    """Call a text-only Ollama model and return raw response text."""
    try:
        resp = ollama.generate(
            model=model,
            prompt=prompt,
            format="json",
            options={"temperature": 0, "num_predict": 512, "repeat_penalty": 1.2},
        )
        return resp.get("response", "").strip()
    except Exception as e:
        print(f"  [WARN] Ollama text call failed: {e}")
        return ""


def _call_ollama_vision(model: str, prompt: str, image_path: str) -> str:
    """Call a vision Ollama model with one image and return raw response text."""
    try:
        resp = ollama.generate(
            model=model,
            prompt=prompt,
            images=[image_path],
            format="json",
            options={"temperature": 0, "num_predict": 256, "repeat_penalty": 1.2},
        )
        return resp.get("response", "").strip()
    except Exception as e:
        print(f"  [WARN] Ollama vision call failed: {e}")
        return ""


def _parse_json_response(raw: str, context: str = "") -> Optional[dict]:
    """Extract the first JSON object from a model response."""
    raw = raw.strip()
    start = raw.find("{")
    end   = raw.rfind("}") + 1
    if start == -1 or end == 0:
        print(f"  [WARN] No JSON found in response{' (' + context + ')' if context else ''}: {raw[:120]}")
        return None
    try:
        return json.loads(raw[start:end])
    except json.JSONDecodeError as e:
        print(f"  [WARN] JSON parse error{' (' + context + ')' if context else ''}: {e}")
        return None


# ---------------------------------------------------------------------------
# Pass 1 — Vision tile verification
# ---------------------------------------------------------------------------

def run_vision_pass(logs: list[dict], model: str) -> list[dict]:
    """
    For each step log that has a saved .png, extract tiles and ask the VLM
    whether each tile's label is correct.

    Returns a list of finding dicts.
    """
    from ml.tile_extractor import extract_tiles_from_file

    findings = []
    total_tiles = 0
    mismatch_tiles = 0

    for meta in logs:
        log_id = meta.get("log_id", "")
        png_path = STEP_LOGS_DIR / f"{log_id}.png"
        if not png_path.exists():
            continue

        challenge_key = meta.get("challenge_key", "unknown")
        tile_labels   = meta.get("tile_labels", [])
        clicked_tiles = set(meta.get("clicked_tiles", []))
        outcome       = meta.get("outcome", "unknown")

        tiles = extract_tiles_from_file(str(png_path))
        if not tiles:
            continue

        for tile_idx, (tile_img, tile_label) in enumerate(zip(tiles, tile_labels), start=1):
            if not tile_label:
                continue

            total_tiles += 1
            click_status = "clicked" if tile_idx in clicked_tiles else "not clicked"

            prompt = VISION_TILE_PROMPT.format(
                challenge_key=challenge_key,
                tile_label=tile_label,
                click_status=click_status,
                tile_num=tile_idx,
            )

            tmp_path = _pil_to_path(tile_img)
            try:
                raw = _call_ollama_vision(model, prompt, tmp_path)
                result = _parse_json_response(raw, f"log={log_id} tile={tile_idx}")
            finally:
                os.unlink(tmp_path)

            if result is None:
                continue

            label_match = result.get("label_match")
            theme_match = result.get("theme_match")
            description = result.get("description", "")

            if label_match is False or theme_match is False:
                mismatch_tiles += 1
                findings.append({
                    "type": "vision_mismatch",
                    "log_id": log_id,
                    "tile": tile_idx,
                    "challenge_key": challenge_key,
                    "assigned_label": tile_label,
                    "click_status": click_status,
                    "outcome": outcome,
                    "label_match": label_match,
                    "theme_match": theme_match,
                    "vlm_description": description,
                })

    print(f"  Vision pass: {total_tiles} tiles checked, {mismatch_tiles} mismatches found")
    return findings


# ---------------------------------------------------------------------------
# Pass 2 — Semantic audit of labels.json
# ---------------------------------------------------------------------------

def run_semantic_pass(labels: dict, model: str) -> list[dict]:
    """
    For each challenge category in labels.json, ask the text model to audit
    the positive/negative split.

    Returns a list of finding dicts.
    """
    findings = []

    for challenge_key, entry in labels.items():
        positives = entry.get("positive", [])
        negatives = entry.get("negative", [])

        if not positives and not negatives:
            continue

        prompt = SEMANTIC_AUDIT_PROMPT.format(
            challenge_key=challenge_key,
            positive_list="\n".join(f"  - {p}" for p in positives),
            negative_list="\n".join(f"  - {n}" for n in negatives),
        )

        raw    = _call_ollama_text(model, prompt)
        result = _parse_json_response(raw, f"semantic/{challenge_key}")
        if result is None:
            continue

        for item in result.get("suspicious_positives", []):
            findings.append({
                "type": "suspicious_positive",
                "challenge_key": challenge_key,
                "label": item.get("label", ""),
                "reason": item.get("reason", ""),
            })
        for item in result.get("suspicious_negatives", []):
            findings.append({
                "type": "suspicious_negative",
                "challenge_key": challenge_key,
                "label": item.get("label", ""),
                "reason": item.get("reason", ""),
            })
        for item in result.get("borderline", []):
            findings.append({
                "type": "borderline",
                "challenge_key": challenge_key,
                "label": item.get("label", ""),
                "reason": item.get("reason", ""),
            })

    sem_count = sum(1 for f in findings if f["type"] in ("suspicious_positive", "suspicious_negative"))
    print(f"  Semantic pass: {len(labels)} categories checked, {sem_count} suspect labels found")
    return findings


# ---------------------------------------------------------------------------
# Pass 3 — Feedback stats analysis
# ---------------------------------------------------------------------------

def run_stats_pass(labels: dict, feedback: dict, model: str) -> list[dict]:
    """
    For each challenge in feedback.json, compute accuracy ratios and ask
    the model to flag unreliable or mis-categorised labels.

    Returns a list of finding dicts.
    """
    findings = []

    for challenge_key, label_stats in feedback.items():
        if not label_stats:
            continue

        label_entry = labels.get(challenge_key, {})
        positives   = set(label_entry.get("positive", []))
        negatives   = set(label_entry.get("negative", []))

        rows = []
        for lbl, counts in label_stats.items():
            pos_n = counts.get("pos", 0)
            neg_n = counts.get("neg", 0)
            total = pos_n + neg_n
            acc   = round(pos_n / total, 2) if total > 0 else None
            current_list = "positive" if lbl in positives else ("negative" if lbl in negatives else "unlisted")
            rows.append(f"  {lbl!r:<35} list={current_list:<10} pos={pos_n}  neg={neg_n}  accuracy={acc}")

        if not rows:
            continue

        prompt = STATS_AUDIT_PROMPT.format(
            challenge_key=challenge_key,
            stats_table="\n".join(rows),
        )

        raw    = _call_ollama_text(model, prompt)
        result = _parse_json_response(raw, f"stats/{challenge_key}")
        if result is None:
            continue

        for item in result.get("demote_to_negative", []):
            findings.append({"type": "stats_demote", "challenge_key": challenge_key, **item})
        for item in result.get("flag_for_review", []):
            findings.append({"type": "stats_flag", "challenge_key": challenge_key, **item})
        for item in result.get("low_data", []):
            findings.append({"type": "stats_low_data", "challenge_key": challenge_key, **item})

    demote_count = sum(1 for f in findings if f["type"] == "stats_demote")
    print(f"  Stats pass: {len(feedback)} categories checked, {demote_count} demotion candidates")
    return findings


# ---------------------------------------------------------------------------
# Apply corrections to labels.json
# ---------------------------------------------------------------------------

def apply_corrections(labels: dict, findings: list[dict]) -> dict:
    """
    Auto-patch labels.json based on high-confidence findings.
    Only acts on findings where both semantic and stats passes agree.

    Returns updated labels dict (does NOT write to disk — caller decides).
    """
    import copy
    updated = copy.deepcopy(labels)

    # Build a vote tally: label → {challenge_key → list of "demote"/"promote" signals}
    vote_map: dict[str, dict[str, list[str]]] = {}
    for f in findings:
        ck  = f.get("challenge_key", "")
        lbl = f.get("label", "")
        if not ck or not lbl:
            continue
        vote_map.setdefault(ck, {}).setdefault(lbl, []).append(f["type"])

    changes = []
    for ck, label_votes in vote_map.items():
        if ck not in updated:
            continue
        for lbl, votes in label_votes.items():
            demote_signals = sum(1 for v in votes if v in ("suspicious_positive", "stats_demote"))
            # Require at least 2 independent signals before auto-patching
            if demote_signals >= 2:
                positives = updated[ck].get("positive", [])
                negatives = updated[ck].get("negative", [])
                if lbl in positives:
                    positives.remove(lbl)
                    if lbl not in negatives:
                        negatives.append(lbl)
                    updated[ck]["positive"] = positives
                    updated[ck]["negative"] = negatives
                    changes.append(f"  MOVED {lbl!r} from positive→negative in '{ck}'")

    if changes:
        print("\n[APPLY] Patches applied:")
        for c in changes:
            print(c)
    else:
        print("\n[APPLY] No high-confidence corrections to apply (need ≥2 independent signals).")

    return updated


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def load_recent_logs(n: int) -> list[dict]:
    """Return the most recent N step log JSON files, sorted by mtime."""
    jsons = sorted(
        STEP_LOGS_DIR.glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:n]
    logs = []
    for jp in jsons:
        try:
            logs.append(_load_json(jp))
        except Exception:
            pass
    return logs


def main():
    parser = argparse.ArgumentParser(description="Verify captcha labels after a batch of runs")
    parser.add_argument("--batch",        type=int, default=10,                  help="Number of recent step logs to audit (default: 10)")
    parser.add_argument("--vision-model", type=str, default=DEFAULT_VISION_MODEL, help="Ollama vision model for tile checking")
    parser.add_argument("--text-model",   type=str, default=DEFAULT_TEXT_MODEL,   help="Ollama text model for semantic/stats audit")
    parser.add_argument("--skip-vision",  action="store_true",                    help="Skip vision tile check (faster)")
    parser.add_argument("--apply",        action="store_true",                    help="Auto-patch labels.json for high-confidence corrections")
    parser.add_argument("--out",          type=str, default="",                   help="Custom report output path")
    args = parser.parse_args()

    print(f"\n=== Label Verifier — batch={args.batch} ===")
    print(f"Vision model : {args.vision_model}")
    print(f"Text model   : {args.text_model}\n")

    logs     = load_recent_logs(args.batch)
    labels   = _load_json(LABELS_PATH)   if LABELS_PATH.exists()   else {}
    feedback = _load_json(FEEDBACK_PATH) if FEEDBACK_PATH.exists() else {}

    print(f"Loaded {len(logs)} step logs, {len(labels)} label categories, {len(feedback)} feedback categories\n")

    all_findings: list[dict] = []

    # --- Pass 1: vision ---
    if not args.skip_vision and logs:
        print("[Pass 1] Vision tile verification...")
        all_findings += run_vision_pass(logs, args.vision_model)

    # --- Pass 2: semantic ---
    if labels:
        print("[Pass 2] Semantic audit of labels.json...")
        all_findings += run_semantic_pass(labels, args.text_model)

    # --- Pass 3: stats ---
    if feedback and labels:
        print("[Pass 3] Feedback stats analysis...")
        all_findings += run_stats_pass(labels, feedback, args.text_model)

    # --- Report ---
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = Path(args.out) if args.out else REPORTS_DIR / f"label_audit_{ts}.json"
    report = {
        "generated_at": ts,
        "batch_size":   args.batch,
        "logs_checked": len(logs),
        "vision_model": args.vision_model,
        "text_model":   args.text_model,
        "total_findings": len(all_findings),
        "findings": all_findings,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== Summary ===")
    by_type: dict[str, int] = {}
    for f in all_findings:
        by_type[f["type"]] = by_type.get(f["type"], 0) + 1
    for t, count in sorted(by_type.items()):
        print(f"  {t:<30} {count}")
    print(f"\nTotal findings : {len(all_findings)}")
    print(f"Report saved   : {report_path}")

    # --- Apply corrections ---
    if args.apply and all_findings:
        print("\n[Applying corrections to labels.json]")
        updated_labels = apply_corrections(labels, all_findings)
        backup_path = LABELS_PATH.with_suffix(".json.bak")
        LABELS_PATH.rename(backup_path)
        with open(LABELS_PATH, "w", encoding="utf-8") as f:
            json.dump(updated_labels, f, indent=2)
        print(f"labels.json updated (backup: {backup_path})")

    print("\nDone.")


if __name__ == "__main__":
    main()
