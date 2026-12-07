"""
ml/label_drafter.py — draft positive/negative CLIP label lists for an unknown challenge type via Groq.

Drafts are cached in drafted_labels.json (never written to labels.json, whose lists are
hand-curated). A draft only needs a human review/promotion into labels.json to become curated.
Any failure (no key, network, bad JSON) returns None so the caller falls back to generic labels.
"""
import os
import json
import time
from collections import deque
from datetime import date

import requests

_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(_HERE, "drafted_labels.json")
USAGE_PATH = os.path.join(_HERE, "groq_usage.json")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"
_MAX_PHRASES = 25
_MAX_LEN = 40

# Groq free tier: 30 req/min, 200k tokens/day. Stay well under both.
_MAX_CALLS_PER_MIN = 20
_DAILY_TOKEN_CAP = 150_000
_FAIL_COOLDOWN_S = 600

_recent_calls: deque = deque()
_failed_until: dict[str, float] = {}
_blocked_until = 0.0


def _tokens_today() -> int:
    try:
        with open(USAGE_PATH, "r", encoding="utf-8") as f:
            u = json.load(f)
        return u["tokens"] if u.get("date") == str(date.today()) else 0
    except Exception:
        return 0


def _add_tokens(n: int) -> None:
    try:
        with open(USAGE_PATH, "w", encoding="utf-8") as f:
            json.dump({"date": str(date.today()), "tokens": _tokens_today() + n}, f)
    except Exception:
        pass


def _load_cache() -> dict:
    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _clean(items) -> list[str]:
    # The challenge text comes from a website, so only keep short plain-string phrases.
    out = []
    for s in items if isinstance(items, list) else []:
        if isinstance(s, str) and 0 < len(s.strip()) <= _MAX_LEN:
            out.append(s.strip().lower())
    return list(dict.fromkeys(out))[:_MAX_PHRASES]


def _skip(challenge_key: str, reason: str):
    """Print why no Groq draft was made, then return None."""
    print(f"[GROQ]: no draft for '{challenge_key[:80]}': {reason}")
    return None


def draft_labels(challenge_key: str) -> tuple[list[str], list[str]] | None:
    cache = _load_cache()
    if challenge_key in cache:
        c = cache[challenge_key]
        return c["positive"], c["negative"]

    global _blocked_until
    api_key = os.getenv("GROQ_API_KEY")
    now = time.time()
    if not api_key:
        return _skip(challenge_key, "GROQ_API_KEY is not set in this environment")
    if now < _blocked_until:
        return _skip(challenge_key, f"rate-limited by Groq for {_blocked_until - now:.0f}s more")
    if now < _failed_until.get(challenge_key, 0):
        return _skip(challenge_key, "cooling down after an earlier failure for this key")
    while _recent_calls and now - _recent_calls[0] > 60:
        _recent_calls.popleft()
    if len(_recent_calls) >= _MAX_CALLS_PER_MIN:
        return _skip(challenge_key, f"per-minute cap of {_MAX_CALLS_PER_MIN} reached")
    if _tokens_today() >= _DAILY_TOKEN_CAP:
        return _skip(challenge_key, f"daily token cap of {_DAILY_TOKEN_CAP} reached")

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
            GROQ_URL,
            headers={"Authorization": "Bearer " + api_key},
            json={"model": GROQ_MODEL, "temperature": 0, "max_tokens": 2000,
                  "response_format": {"type": "json_object"},
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=20,
        )
        if r.status_code == 429:
            try:
                wait = float(r.headers.get("retry-after", 60))
            except ValueError:
                wait = 60.0
            _blocked_until = time.time() + wait
            return _skip(challenge_key, f"Groq returned HTTP 429, waiting {wait:.0f}s")
        r.raise_for_status()
        body = r.json()
        _add_tokens(int(body.get("usage", {}).get("total_tokens", 0)))
        out = json.loads(body["choices"][0]["message"]["content"])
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
