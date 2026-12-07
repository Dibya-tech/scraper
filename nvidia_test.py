"""
nvidia_test.py - try an NVIDIA-hosted Nemotron vision model on a captcha grid image.

Standalone test. It is NOT used by wanhai_scraper.py and changes nothing in the repo.
It sends ONLY the image file you pass on the command line to NVIDIA's hosted API.

Setup (.env, same folder):
    NVIDIA_API_KEY=nvapi-...            # required
    NVIDIA_MODEL=nvidia/nemotron-nano-12b-v2-vl   # optional, overrides the default

Usage:
    python nvidia_test.py --list-models                       # which models your key can see
    python nvidia_test.py --ping                              # text-only check that the key works
    python nvidia_test.py grid.png "Select all common pets kept at home"
    python nvidia_test.py grid.png "Select all common pets kept at home" --expect 1,7,9
    python nvidia_test.py grid.png "..." --model nvidia/llama-3.1-nemotron-nano-vl-8b-v1

The image can be a screenshot of the 3x3 grid (with or without the prompt banner).
Tiles are numbered 1-9, left to right, top to bottom.
"""
import argparse
import base64
import io
import json
import os
import re
import sys
import time

import requests
from PIL import Image

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except Exception:
    pass

BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-nano-12b-v2-vl"
MAX_INLINE_BYTES = 150_000   # hosted endpoints limit inline base64 images; stay well under


def _key() -> str:
    key = os.getenv("NVIDIA_API_KEY", "").strip()
    if not key:
        sys.exit("NVIDIA_API_KEY is not set. Add it to .env (NVIDIA_API_KEY=nvapi-...).")
    return key


def _headers() -> dict:
    return {"Authorization": f"Bearer {_key()}", "Accept": "application/json"}


def _explain(r: requests.Response) -> None:
    if r.status_code == 401:
        sys.exit("HTTP 401: the key was rejected (wrong, expired or not enabled for this model).")
    if r.status_code == 404:
        sys.exit("HTTP 404: model not found for your key. Run --list-models and pass --model <id>.")
    if r.status_code == 429:
        sys.exit("HTTP 429: rate limited. Wait a minute and retry.")
    if not r.ok:
        sys.exit(f"HTTP {r.status_code}: {r.text[:300]}")


def list_models() -> None:
    r = requests.get(f"{BASE_URL}/models", headers=_headers(), timeout=30)
    _explain(r)
    ids = sorted(m["id"] for m in r.json().get("data", []))
    hits = [i for i in ids if "nemotron" in i.lower() or "-vl" in i.lower() or "vision" in i.lower()]
    print(f"{len(ids)} models visible to this key. Nemotron / vision-looking ones:")
    for i in hits:
        print("  ", i)


def ping(model: str) -> None:
    body = {"model": model, "temperature": 0, "max_tokens": 300,
            "messages": [{"role": "user", "content": "Reply with the single word: ok"}]}
    t = time.time()
    r = requests.post(f"{BASE_URL}/chat/completions", headers=_headers(), json=body, timeout=60)
    _explain(r)
    j = r.json()
    print(f"key works. model served: {j.get('model')} | {time.time() - t:.1f}s")
    msg = j["choices"][0]["message"]
    # Reasoning models may spend tokens thinking and leave content empty.
    print("reply:", (msg.get("content") or "").strip()[:100] or "(empty - tokens went to reasoning)")


def _to_data_uri(path: str) -> str:
    """Load the image, shrink and JPEG-compress it until it fits the inline size limit."""
    img = Image.open(path).convert("RGB")
    scale, quality = 1.0, 85
    while True:
        w, h = int(img.width * scale), int(img.height * scale)
        buf = io.BytesIO()
        img.resize((w, h), Image.LANCZOS).save(buf, "JPEG", quality=quality)
        if buf.tell() <= MAX_INLINE_BYTES or (scale < 0.3 and quality <= 50):
            break
        scale *= 0.85
        quality = max(50, quality - 5)
    print(f"image sent as {w}x{h} JPEG, {buf.tell() / 1024:.0f} KB")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def classify(path: str, prompt: str, model: str, think: bool) -> list:
    instructions = (
        "The image is a 3x3 grid captcha (nine photo tiles). Number the tiles 1 to 9 left to right, "
        "top to bottom (tile 1 top-left, tile 3 top-right, tile 7 bottom-left, tile 9 bottom-right).\n"
        f'Task: "{prompt}"\n'
        "Select every tile that matches the task. Reply with ONLY JSON, e.g. {\"tiles\": [1, 4, 8]}."
    )
    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": instructions},
            {"type": "image_url", "image_url": {"url": _to_data_uri(path)}},
        ]},
    ]
    if not think:
        messages.insert(0, {"role": "system", "content": "/no_think"})
    body = {"model": model, "temperature": 0, "max_tokens": 600, "messages": messages}
    t = time.time()
    r = requests.post(f"{BASE_URL}/chat/completions", headers=_headers(), json=body, timeout=120)
    _explain(r)
    j = r.json()
    dt = time.time() - t
    text = j["choices"][0]["message"].get("content") or ""
    usage = j.get("usage", {})
    print(f"model served: {j.get('model')} | {dt:.1f}s | tokens in/out: "
          f"{usage.get('prompt_tokens', '?')}/{usage.get('completion_tokens', '?')}")
    print("raw reply:", text.strip()[:400])
    found = re.findall(r"\{[^{}]*\"tiles\"[^{}]*\}", text)
    if not found:
        sys.exit("could not find a {\"tiles\": [...]} answer in the reply")
    tiles = json.loads(found[-1]).get("tiles", [])
    return sorted({int(t) for t in tiles if 1 <= int(t) <= 9})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", help="path to a grid screenshot")
    ap.add_argument("prompt", nargs="?", help='captcha prompt, e.g. "Select all common pets kept at home"')
    ap.add_argument("--model", default=os.getenv("NVIDIA_MODEL", DEFAULT_MODEL))
    ap.add_argument("--expect", help="correct tiles, e.g. 1,7,9, to score the answer")
    ap.add_argument("--think", action="store_true", help="leave the model's reasoning mode on")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--ping", action="store_true")
    a = ap.parse_args()

    if a.list_models:
        return list_models()
    if a.ping:
        return ping(a.model)
    if not a.image or not a.prompt:
        ap.error("give an image path and a prompt, or use --list-models / --ping")

    picked = classify(a.image, a.prompt, a.model, a.think)
    print("PICKED:", picked)
    if a.expect:
        truth = sorted({int(x) for x in a.expect.split(",")})
        print("EXPECTED:", truth, "->", "RIGHT" if picked == truth else "WRONG")


if __name__ == "__main__":
    main()
