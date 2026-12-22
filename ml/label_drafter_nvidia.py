"""
ml/label_drafter_nvidia.py - draft positive/negative CLIP label lists for an unknown challenge type
using an NVIDIA-hosted LLM. wanhai_scraper.py tries this first and Groq second.

CLIP stays the primary scorer; this module only writes the phrases CLIP compares tiles against.
Drafts are cached in drafted_labels_nvidia.json (never written to labels.json, whose lists are
hand-curated). Any failure (no key, rate limit, network, bad reply) prints the reason and returns
None, so the caller tries Groq next.

.env:
    NVIDIA_API_KEY=nvapi-...
    NVIDIA_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b     (optional override)
"""
import json
import os
import re
import time
from collections import deque
from datetime import date

import requests

_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(_HERE, "drafted_labels_nvidia.json")
USAGE_PATH = os.path.join(_HERE, "nvidia_usage.json")
NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
_MAX_PHRASES = 25
_MAX_LEN = 40

# NVIDIA publishes no per-model limit; the community-reported free tier is about 40 requests/min.
_MAX_CALLS_PER_MIN = 20
_FAIL_COOLDOWN_S = 600
_MAX_TOKENS = 4000          # the model reasons before it answers, so leave room for that

_recent_calls: deque = deque()
_failed_until: dict = {}
_blocked_until = 0.0


def _add_usage(tokens: int) -> None:
    """Record today's call and token totals (informational; there is no hard token cap)."""
    try:
        try:
            with open(USAGE_PATH, "r", encoding="utf-8") as f:
                u = json.load(f)
        except Exception:
            u = {}
        if u.get("date") != str(date.today()):
            u = {"date": str(date.today()), "calls": 0, "tokens": 0}
        u["calls"] += 1
        u["tokens"] += tokens
        with open(USAGE_PATH, "w", encoding="utf-8") as f:
            json.dump(u, f)
    except Exception:
        pass


def _load_cache() -> dict:
    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _clean(items) -> list:
    # The challenge text comes from a website, so only keep short plain-string phrases.
    out = []
    for s in items if isinstance(items, list) else []:
        if isinstance(s, str) and 0 < len(s.strip()) <= _MAX_LEN:
            out.append(s.strip().lower())
    return list(dict.fromkeys(out))[:_MAX_PHRASES]


def _skip(challenge_key: str, reason: str):
    """Print why no draft was made, then return None."""
    print(f"[NVIDIA]: no draft for '{challenge_key[:80]}': {reason}")
    return None


def draft_labels(challenge_key: str):
    """Return (positive_phrases, negative_phrases) for a challenge prompt, or None."""
    cache = _load_cache()
    if challenge_key in cache:
        c = cache[challenge_key]
        return c["positive"], c["negative"]

    global _blocked_until
    api_key = os.getenv("NVIDIA_API_KEY", "").strip()
    now = time.time()
    if not api_key:
        return _skip(challenge_key, "NVIDIA_API_KEY is not set in this environment")
    if now < _blocked_until:
        return _skip(challenge_key, f"rate-limited by NVIDIA for {_blocked_until - now:.0f}s more")
    if now < _failed_until.get(challenge_key, 0):
        return _skip(challenge_key, "cooling down after an earlier failure for this key")
    while _recent_calls and now - _recent_calls[0] > 60:
        _recent_calls.popleft()
    if len(_recent_calls) >= _MAX_CALLS_PER_MIN:
        return _skip(challenge_key, f"per-minute cap of {_MAX_CALLS_PER_MIN} reached")

    prompt = (
        f'An image-grid captcha asks to select tiles matching: "{challenge_key[:120]}". '
        "Tiles show everyday photographed objects. "
        'Return ONLY JSON {"positive": [...], "negative": [...]}. positive: 15 short noun phrases '
        "(with a/an) of objects that satisfy the challenge. negative: 18 short noun phrases of "
        "plausible distractor objects that look similar in a photo grid but do NOT satisfy it."
    )
    _recent_calls.append(now)
    try:
        r = requests.post(
            NVIDIA_URL,
            headers={"Authorization": "Bearer " + api_key, "Accept": "application/json"},
            json={"model": os.getenv("NVIDIA_MODEL", DEFAULT_MODEL), "temperature": 0,
                  "max_tokens": _MAX_TOKENS,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=45,   # a captcha page expires, so leave time for the Groq fallback
        )
        if r.status_code == 429:
            try:
                wait = float(r.headers.get("retry-after", 60))
            except ValueError:
                wait = 60.0
            _blocked_until = time.time() + wait
            return _skip(challenge_key, f"NVIDIA returned HTTP 429, waiting {wait:.0f}s")
        r.raise_for_status()
        body = r.json()
        _add_usage(int(body.get("usage", {}).get("total_tokens", 0)))
        content = body["choices"][0]["message"].get("content") or ""
        if not content.strip():
            _failed_until[challenge_key] = time.time() + _FAIL_COOLDOWN_S
            return _skip(challenge_key, "empty reply (the model used its whole token budget reasoning)")
        m = re.search(r"\{.*\}", content, re.S)
        out = json.loads(m.group(0)) if m else {}
        pos, neg = _clean(out.get("positive")), _clean(out.get("negative"))
    except Exception as e:
        _failed_until[challenge_key] = time.time() + _FAIL_COOLDOWN_S
        return _skip(challenge_key, f"request or parse error ({e.__class__.__name__}: {e})")
    if len(pos) < 3 or len(neg) < 3:
        _failed_until[challenge_key] = time.time() + _FAIL_COOLDOWN_S
        return _skip(challenge_key, f"reply had too few usable phrases ({len(pos)} pos, {len(neg)} neg)")

    cache[challenge_key] = {"positive": pos, "negative": neg}
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)
    return pos, neg
