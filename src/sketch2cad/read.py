"""Read the written dimensions with a vision-language model (OpenAI-compatible endpoint).

The model is asked only to *read* (text, value, kind, where the label is); it never draws or
computes geometry, and no model output is ever executed. Answers are checked with a strict
grammar here, and against the drawing itself (scale consistency) in `bind`. Responses are cached on
disk by a hash of image + prompt + model. Client adapted from the earlier probe
(`tools/vlm_probe.py`); endpoint and model come from config so another model can be swapped in.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROMPT = """This is a photo or scan of a HAND-DRAWN 2D engineering sketch of one mechanical part.
Read every dimension label written on it and return ONLY a JSON object, no prose:
{{
 "dimensions": [
   {{"text": "exactly as written, e.g. 4x Ø10, R15, 120, 5x45°, PCD 100",
    "value": <number>,
    "kind": "linear | diameter | radius | chamfer | pcd | angle",
    "count": <multiplier written before x, else 1>,
    "direction": "horizontal | vertical | aligned | none (for linear: direction of the measured distance)",
    "measures": "what it measures, e.g. overall width, hole diameter, slot length",
    "bbox": [x_min, y_min, x_max, y_max]}}
 ],
 "part_type": "short name",
 "hole_count": <number of round holes drawn>,
 "unreadable": ["anything you could not read"]
}}
bbox is the label text's bounding box in coordinates normalised to 0-1000 (0,0 = top-left corner of the image, 1000,1000 = bottom-right corner).
List every dimension written on the sketch exactly once. Do not invent dimensions that are not written."""

_NUM = r"(\d+(?:\.\d+)?)"
_TOL = r"(?:\s*(?:±|\+/-)\s*\d+(?:\.\d+)?|\s*[+-]\d+(?:\.\d+)?(?:\s*/?\s*[+-]\d+(?:\.\d+)?)?)?"
GRAMMAR = [
    ("chamfer", re.compile(rf"^{_NUM}\s*[xX×]\s*45\s*°?$")),
    ("pcd", re.compile(rf"^(?:PCD|P\.C\.D\.?|BCD)\s*Ø?\s*{_NUM}{_TOL}$", re.I)),
    ("diameter", re.compile(rf"^(?:(\d+)\s*[xX×]\s*)?(?:Ø|DIA\.?\s*){_NUM}{_TOL}$", re.I)),
    ("radius", re.compile(rf"^(?:(\d+)\s*[xX×]\s*)?R\s*{_NUM}{_TOL}$")),
    ("angle", re.compile(rf"^{_NUM}\s*°$")),
    ("linear", re.compile(rf"^{_NUM}{_TOL}$")),
]


@dataclass
class Dim:
    text: str
    value: float
    kind: str
    count: int = 1
    direction: str = "none"
    measures: str = ""
    bbox: tuple[float, float, float, float] | None = None  # page px (x0, y0, x1, y1)
    status: str = "read"  # read | rejected | bound | unbound | outlier
    reason: str = ""
    bound: list[str] = field(default_factory=list)  # entity ids
    measured_px: float | None = None
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["bbox"] = [round(v, 1) for v in self.bbox] if self.bbox else None
        return d


def normalize_text(text: str) -> str:
    t = text.strip()
    for a in ("∅", "⌀", "Φ", "φ", "ø"):
        t = t.replace(a, "Ø")
    t = t.replace(",", ".")
    return re.sub(r"\s+", " ", t)


# Drafting notation around the core label (ISO 129 / ASME Y14.5 habits): qualifiers that do not
# change the value, hole counts written several ways, and units written after the number.
_QUAL = re.compile(r"\s*\b(?:TYP(?:ICAL)?\.?|THRU(?:\s+ALL)?|REF\.?|EQ\.?\s*SP\.?|EQUI-?SPACED)\s*$", re.I)
_COUNT_LEAD = re.compile(r"^(\d+)\s*(?:[xX×]|-|HOLES?\b|PLC?S\.?|PLACES\b)\s*(?=[ØR]|DIA|\d)", re.I)
_COUNT_TAIL = re.compile(r"\s*\(?\s*(\d+)\s*(?:[xX×]|HOLES?|PLC?S\.?|PLACES)\s*\)?\s*$", re.I)
_UNIT = re.compile(r"(?<=\d)\s*(mm|cm|inch(?:es)?|in|\")(?![A-Za-z])", re.I)
_TO_MM = {"mm": 1.0, "cm": 10.0, "in": 25.4}


def _unit_key(u: str) -> str:
    u = u.lower()
    return "in" if u in ('"', "in", "inch", "inches") else u


def _fractions(t: str) -> str:
    """1 1/2 -> 1.5 and 3/8 -> 0.375 (inch drawings); signed tolerances like +0.1/-0.0 are left alone."""
    def mixed(m: re.Match) -> str:
        return f"{int(m[1]) + int(m[2]) / int(m[3]):g}"
    t = re.sub(r"(?<![\d.+\-])(\d+)\s+(\d+)/(\d+)(?![\d.])", mixed, t)
    return re.sub(r"(?<![\d.+\-/])(\d+)/(\d+)(?![\d./])", lambda m: f"{int(m[1]) / int(m[2]):g}", t)


def _core(t: str) -> tuple[str, float, int] | None:
    for kind, rx in GRAMMAR:
        m = rx.match(t)
        if not m:
            continue
        g = m.groups()
        if kind in ("diameter", "radius"):
            return kind, float(g[1]), int(g[0]) if g[0] else 1
        return kind, float(g[0]), 1
    return None


def parse_label_full(text: str) -> dict | None:
    """Parse one label: kind, value in mm, count, the unit it was written in and the written number.
    None for anything that is not a dimension label (a note, a title, a scale)."""
    t = normalize_text(text)
    if t.startswith("(") and t.endswith(")"):  # reference dimension: same value
        t = t[1:-1].strip()
    while True:
        t2 = _QUAL.sub("", t).strip()
        if t2 == t:
            break
        t = t2
    units = {_unit_key(u) for u in _UNIT.findall(t)}
    if len(units) > 1:
        return None
    unit = units.pop() if units else "mm"
    t = _UNIT.sub("", t).strip()
    if unit == "in":
        t = _fractions(t)
    core = _core(t) if GRAMMAR[0][1].match(t) else None  # "5 x 45°" is a chamfer, not a count
    if core is None:
        count = None
        m = _COUNT_TAIL.search(t)
        if m and m.start() > 0:
            count, t = int(m[1]), _QUAL.sub("", t[: m.start()]).strip()  # "Ø10 THRU 4X"
        m = _COUNT_LEAD.match(t)
        if m:
            count, t = int(m[1]), t[m.end():].strip()
        # number-first spellings: "12 DIA", "100 PCD", "Ø100 PCD", "PCD Ø100"
        t = re.sub(rf"^{_NUM}\s*DIA\.?$", r"Ø\1", t, flags=re.I)
        t = re.sub(rf"^Ø?\s*{_NUM}\s*(?:PCD|P\.C\.D\.?|BCD)$", r"PCD \1", t, flags=re.I)
        core = _core(t)
        if core is None:
            return None
        if count is not None:
            if core[0] in ("diameter", "radius"):
                core = (core[0], core[1], count)
            elif core[0] != "linear":
                return None  # "4X 30°" and the like: not a form we know
    kind, written, n = core
    scale = 1.0 if kind == "angle" else _TO_MM[unit]
    return {"kind": kind, "value": written * scale, "count": n,
            "unit": "deg" if kind == "angle" else unit, "written": written}


def parse_label(text: str) -> tuple[str, float, int] | None:
    """(kind, value in mm, count) or None for anything that is not a dimension label."""
    p = parse_label_full(text)
    return None if p is None else (p["kind"], p["value"], p["count"])


def _encode(img: np.ndarray, long_side: int) -> tuple[str, float]:
    """JPEG for the model, longest side exactly `long_side`. Small images must be enlarged too: the
    model places labels badly on them (tens of pixels off), which breaks sizing."""
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if abs(s - 1) > 1e-3:
        if s < 1:  # unchanged from before, so answers already cached for large images stay valid
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        else:
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return base64.b64encode(buf.tobytes()).decode(), s


def _json(msg: str) -> dict | None:
    m = re.search(r"\{.*\}", msg, re.S)
    if not m:
        return None
    for s in (m.group(0), re.sub(r",\s*([}\]])", r"\1", m.group(0))):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            continue
    return None


def _salvage(content: str) -> dict | None:
    """The complete labels of an answer that was cut off part-way through its list."""
    i = content.find('"dimensions"')
    j = content.find("[", i) if i >= 0 else -1
    if j < 0:
        return None
    dec, pos, items = json.JSONDecoder(), j + 1, []
    while True:
        while pos < len(content) and (content[pos].isspace() or content[pos] == ","):
            pos += 1
        if pos >= len(content) or content[pos] != "{":
            break
        try:
            item, pos = dec.raw_decode(content, pos)
        except json.JSONDecodeError:
            break
        items.append(item)
    return {"dimensions": items} if items else None


def post_chat(mcfg: dict, payload: dict) -> tuple[dict | None, str | None]:
    """POST a chat completion: ({"content", "seconds"}, None) or (None, reason)."""
    import requests

    # (connect, read): a dead tunnel is noticed quickly; a busy model is waited for
    timeout = (10.0, float(mcfg["timeout_s"]))
    headers = {}
    if mcfg.get("api_key_env"):  # hosted APIs: the key comes from the environment, never from a file
        key = os.environ.get(str(mcfg["api_key_env"]), "")
        if not key:
            return None, f"no API key: set the environment variable {mcfg['api_key_env']}"
        headers["Authorization"] = f"Bearer {key}"
    last = None
    for attempt in range(int(mcfg["retries"])):
        try:
            t = time.time()
            extra = {"headers": headers} if headers else {}
            r = requests.post(mcfg["url"], json=payload, timeout=timeout, **extra)
            if getattr(r, "status_code", 200) == 429:  # rate limited: wait and try again, within the retry budget
                last = "rate limited (429)"
                time.sleep(15 * (attempt + 1))
                continue
            r.raise_for_status()
            return {"content": r.json()["choices"][0]["message"]["content"] or "",
                    "seconds": round(time.time() - t, 1)}, None
        except requests.exceptions.ReadTimeout:
            # the request was queued or being answered: asking again would drop our place in the
            # model's queue and add to its load
            return None, f"no answer within {timeout[1]:.0f} s (the model is busy)"
        except Exception as e:  # noqa: BLE001 - network: retry, then report
            last = f"{type(e).__name__}: {e}"[:300]
            time.sleep(2 * (attempt + 1))
    return None, last


def pick_model(name: str, listed: list[str]) -> str:
    """`name` if the server lists it; the one model it lists if there is exactly one; else `name`."""
    return name if name in listed or len(listed) != 1 else str(listed[0])


def served_model(vcfg: dict, timeout: float = 3.0) -> str:
    """The model name to send. The configured one when the server lists it, or cannot be reached (so
    offline runs and cached answers keep working); when it does not list it and lists exactly one,
    that one: the server's name for its model changes between runs."""
    import requests

    name = str(vcfg["model"])
    try:
        r = requests.get(re.sub(r"/chat/completions/?$", "/models", str(vcfg["url"])), timeout=timeout)
        ids = [m.get("id") for m in r.json().get("data", []) if m.get("id")]
    except Exception:  # noqa: BLE001 - offline is a normal state
        return name
    return pick_model(name, ids)


def _cache_file(cache_dir: Path, vcfg: dict, key_of) -> tuple[Path, str]:
    """(cache file, model name to send). Looks under the configured name first; the server is asked
    only on a miss."""
    configured = str(vcfg["model"])
    cf = cache_dir / f"{key_of(configured)}.json"
    if cf.exists():
        return cf, configured
    name = served_model(vcfg)
    return (cache_dir / f"{key_of(name)}.json" if name != configured else cf), name


def ask_vlm(img: np.ndarray, vcfg: dict, cache_dir: Path) -> tuple[dict | None, dict]:
    """Ask the model; returns (parsed JSON or None, meta)."""
    b64, s = _encode(img, int(vcfg["long_side"]))
    h, w = img.shape[:2]
    prompt = PROMPT.replace("{{", "{").replace("}}", "}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cf, model = _cache_file(cache_dir, vcfg, lambda m: hashlib.sha256((b64 + prompt + m).encode()).hexdigest())
    rec = json.loads(cf.read_text(encoding="utf-8")) if cf.exists() else None
    if rec is not None and _json(rec["content"]) is None:
        rec = None  # an unusable answer is not an answer: ask again
    meta: dict[str, Any] = {"model": model, "url": vcfg["url"], "sent_scale": s,
                            "cached": rec is not None}
    if rec is None:
        payload = {"model": model, "temperature": 0.0, "max_tokens": int(vcfg.get("max_tokens", 12000)),
                   "messages": [{"role": "user", "content": [
                       {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                       {"type": "text", "text": prompt}]}]}
        if vcfg.get("no_thinking", True):  # Qwen-style switch; other servers may reject it
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        rec, error = post_chat(vcfg, payload)
        if rec is None:
            meta["error"] = error
            return None, meta
        if _json(rec["content"]) is not None:
            cf.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    meta["seconds"] = rec.get("seconds")
    meta["raw"] = rec["content"][:4000]
    parsed = _json(rec["content"])
    if parsed is None:
        parsed = _salvage(rec["content"])
        if parsed is not None:
            meta["cut_off"] = True
    return parsed, meta


def _box_numbers(bb: Any) -> list | None:
    """The four numbers of a label box. Models also answer [[x0,y0,x1,y1]] or [[x0,y0],[x1,y1]]."""
    flat: list = []
    stack = [bb]
    while stack:
        v = stack.pop(0)
        if isinstance(v, (list, tuple)):
            stack = list(v) + stack
        else:
            flat.append(v)
    return flat if len(flat) == 4 else None


def read_dimensions(img: np.ndarray, vcfg: dict, cache_dir: Path,
                    H: np.ndarray | None = None) -> tuple[list[Dim], dict]:
    """img: the photo as given (so cached answers stay valid when the restoration changes);
    H: photo -> page homography, applied to the label boxes."""
    parsed, meta = ask_vlm(img, vcfg, cache_dir)
    dims: list[Dim] = []
    if parsed is None:
        meta.setdefault("error", "no JSON in the model's answer")
        return dims, meta
    Hh, W = img.shape[:2]
    for d in parsed.get("dimensions", []) or []:
        if not isinstance(d, dict):
            continue
        text = normalize_text(str(d.get("text", "")))
        bbox = None
        bb = _box_numbers(d.get("bbox"))
        if bb is not None:
            try:
                x0, x1 = (float(bb[i]) * W / 1000.0 for i in (0, 2))
                y0, y1 = (float(bb[i]) * Hh / 1000.0 for i in (1, 3))
                if H is not None:
                    q = cv2.perspectiveTransform(
                        np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), H)[0]
                    x0, y0 = q.min(axis=0)
                    x1, y1 = q.max(axis=0)
                bbox = (float(min(x0, x1)), float(min(y0, y1)), float(max(x0, x1)), float(max(y0, y1)))
            except (TypeError, ValueError):
                bbox = None
        p = parse_label_full(text)
        if p is None:
            try:
                val = float(d.get("value"))
            except (TypeError, ValueError):
                val = float("nan")
            dims.append(Dim(text, val, str(d.get("kind", "unknown")).lower(), status="rejected",
                            reason="text does not match the dimension grammar", bbox=bbox))
            continue
        kind, value, count = p["kind"], p["value"], p["count"]
        dim = Dim(text, value, kind, count, str(d.get("direction", "none")).lower(),
                  str(d.get("measures", "")), bbox)
        if p["unit"] not in ("mm", "deg"):
            dim.reason = f"written in {p['unit']}; converted to mm"
        try:
            if abs(float(d.get("value")) - p["written"]) > 1e-6 and abs(float(d.get("value")) - value) > 1e-6:
                dim.reason = f"model value {d.get('value')} differs from its text; text used"
        except (TypeError, ValueError):
            pass
        dims.append(dim)
    meta["part_type"] = parsed.get("part_type")
    meta["hole_count"] = parsed.get("hole_count")
    meta["unreadable"] = parsed.get("unreadable")
    return dims, meta
