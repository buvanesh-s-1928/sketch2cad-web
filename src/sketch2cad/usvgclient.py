"""Ask an Unlimited-SVG server (Baidu, MIT licence) to redraw a picture as an SVG document.

The server speaks the OpenAI chat protocol. The picture goes in as it was trained: upright, RGB, padded to
a centred 2048 x 2048 square with grey (127) borders (`PIL.ImageOps.pad`), as a PNG data URL, with the
prompt `<image> SVG:` and greedy decoding. The raw answer is cached by a hash of what was sent (the same
idea as the reader's cache in read.py), so the same picture is never asked twice. `svgread` and `svgtrace`
turn the answer into strokes and labels.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

PROMPT = "<image> SVG:"
SIDE = 2048
GREY = (127, 127, 127)


def padded_png(bgr: np.ndarray) -> bytes:
    """The picture as the model wants it: RGB, centred on a grey 2048 x 2048 square, PNG."""
    im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    padded = ImageOps.pad(im, (SIDE, SIDE), method=Image.Resampling.BICUBIC, color=GREY)
    buf = io.BytesIO()
    padded.save(buf, format="PNG")
    return buf.getvalue()


def ink_picture(ink: np.ndarray, H: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Black ink on white (BGR), `size` = (width, height) of the original picture: the restored page's ink
    mask warped back through the inverse of the page homography `H` (picture px -> page px), so every
    coordinate the model draws is in the picture's own frame. A stained, creased or shadowed photo becomes a
    clean drawing for the model to read."""
    page = np.where(ink, 0, 255).astype(np.uint8)
    back = cv2.warpPerspective(page, H, tuple(size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return cv2.cvtColor(np.where(back < 170, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def ask_usvg(bgr: np.ndarray, ucfg: dict[str, Any], cache_dir: Path) -> tuple[str | None, dict[str, Any]]:
    """(raw answer text or None, meta). `meta["error"]` says why there is none; `meta["cached"]` is True for
    an answer read from the cache. The server is not contacted when the answer is cached."""
    import requests

    png = padded_png(bgr)
    model = str(ucfg.get("model", "Unlimited-SVG"))
    key = hashlib.sha256(png + PROMPT.encode() + model.encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cf = cache_dir / f"usvg_{key}.json"
    meta: dict[str, Any] = {"model": model, "url": ucfg.get("base_url"), "cached": False}
    if cf.exists():
        try:
            rec = json.loads(cf.read_text(encoding="utf-8"))
            if "<svg" in rec["content"]:
                meta.update(cached=True, seconds=rec.get("seconds"), usage=rec.get("usage"), finish=rec.get("finish"))
                return rec["content"], meta
        except (OSError, ValueError, KeyError):
            pass  # a damaged cache entry is not an answer: ask again
    body = {"model": model, "temperature": 0, "top_p": 1, "top_k": 0, "repetition_penalty": 1,
            "max_tokens": int(ucfg.get("max_tokens", 30000)),
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
                {"type": "text", "text": PROMPT}]}]}
    url = str(ucfg.get("base_url", "http://127.0.0.1:10000/v1")).rstrip("/") + "/chat/completions"
    timeout = (10.0, float(ucfg.get("timeout_s", 900)))
    started = time.time()
    try:
        r = requests.post(url, json=body, timeout=timeout)
        r.raise_for_status()
        resp = r.json()
        content = resp["choices"][0]["message"]["content"] or ""
        finish = resp["choices"][0].get("finish_reason")
    except requests.exceptions.ReadTimeout:
        meta["error"] = f"no answer within {timeout[1]:.0f} s (the model is busy)"
        return None, meta
    except Exception as e:  # noqa: BLE001 - network or protocol: the caller falls back
        meta["error"] = f"{type(e).__name__}: {e}"[:300]
        return None, meta
    seconds = round(time.time() - started, 1)
    meta.update(seconds=seconds, usage=resp.get("usage"), finish=finish)
    if "<svg" not in content:
        meta["error"] = "the answer holds no SVG"
        return None, meta
    if finish == "length":
        meta["cut_off"] = True
    cf.write_text(json.dumps({"content": content, "seconds": seconds, "usage": resp.get("usage"), "finish": finish},
                             ensure_ascii=False), encoding="utf-8")
    return content, meta


def runaway(meta: dict[str, Any]) -> bool:
    """The answer stopped because it ran out of tokens (a model that loops on a texture or a long path)."""
    return meta.get("finish") == "length" or bool(meta.get("cut_off"))


def has_part_lines(raw: str) -> str | None:
    """None if the answer holds part lines (after svgread's rules and fallback), else the reason it does not."""
    from .svgread import parse_svg

    doc = parse_svg(raw)
    if not doc.geometry:
        return "had no part lines"
    return None


def choose(modes: list[str], ask, accepts=has_part_lines) -> tuple[str | None, dict[str, Any], str | None, list[str]]:
    """`usvg.input: auto`: try the inputs in order until one gives a usable answer.
    `ask(mode)` -> (raw or None, meta); `accepts(raw)` -> None, or why the answer is no use.
    Returns (raw, meta, mode used, one reason per input that was passed over); raw is None if all failed."""
    why: list[str] = []
    meta: dict[str, Any] = {}
    for mode in modes:
        raw, meta = ask(mode)
        if raw is None:
            why.append(f"{mode} request failed ({meta.get('error')})")
        elif runaway(meta):
            why.append(f"{mode} answer ran out of tokens")
        elif (bad := accepts(raw)) is not None:
            why.append(f"{mode} answer {bad}")
        else:
            return raw, meta, mode, why
    return None, meta, None, why
