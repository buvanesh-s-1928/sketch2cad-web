"""Which traced strokes are part edges? Ask the vision model that already reads the labels.

The strokes are drawn in colour on the page with a number each, and the model sorts the numbers into
part edges and everything else (dimension, extension, leader, centre lines, frame, text). The model
only chooses between strokes that were traced from the image: it cannot add or move geometry, and
its answer is read as lists of numbers, never executed.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .read import _json, post_chat
from .vectorize import Prim

PROMPT = """You are checking the tracing of an engineering sketch.
Image 1 is the original sketch. Image 2 is the same sketch with every traced stroke painted in a colour and labelled with a number of the same colour.
Sort every number into one of two lists:
"P": the stroke is a visible edge of the part itself: its outline, or a step, corner, chamfer, fillet or slot edge of the part.
"A": anything else: a dimension line, an extension line running from the part to a dimension line, an arrowhead, a leader to a note or label, a centre line (dash-dot), a hidden line (dashed), lettering, a border or title block, or part of a 3D pictorial view.
Hints: dimension lines end in arrowheads or ticks and carry a number beside them; the part outline normally forms closed loops; extension lines continue past the dimension line they serve.
Go through the numbers in order and write one short line for each: the number, what it is (for example: dimension line of 35, extension line, leader, part outline), then P or A. On the last line give the JSON object: {"P":[numbers],"A":[numbers]}"""

COLOURS = [(0, 0, 220), (220, 80, 0), (0, 140, 0), (190, 0, 190), (0, 120, 230), (150, 120, 0)]  # BGR
MAX_STROKES = 220
LONG_SIDE = 1600


def _path(p: Prim) -> np.ndarray:
    if p.kind == "line":
        return np.array([p.p1, p.p2], float)
    return p.support.astype(float)  # arcs: the pixels they were fitted to, in order


def _midpoint(p: Prim) -> np.ndarray:
    if p.kind == "line":
        return (np.asarray(p.p1) + np.asarray(p.p2)) / 2
    return np.asarray(p.pm, float)


def render(page: np.ndarray, prims: list[Prim], numbered: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """(original crop, numbered overlay), both scaled to LONG_SIDE."""
    base = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR) if page.ndim == 2 else page.copy()
    pts = np.concatenate([_path(prims[i]) for i in numbered])
    pad = 0.06 * max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) + 30
    x0, y0 = np.maximum(pts.min(0) - pad, 0).astype(int)
    x1, y1 = np.minimum(pts.max(0) + pad, [base.shape[1], base.shape[0]]).astype(int)
    crop = base[y0:y1, x0:x1]
    s = LONG_SIDE / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    over = cv2.addWeighted(crop, 0.45, np.full_like(crop, 255), 0.55, 0)
    taken: list[tuple[float, float, float, float]] = []
    labels = []
    for n, i in enumerate(numbered, 1):
        p = prims[i]
        col = COLOURS[n % len(COLOURS)]
        path = ((_path(p) - [x0, y0]) * s).astype(np.int32)
        cv2.polylines(over, [path.reshape(-1, 1, 2)], False, col, 3, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(str(n), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        m = (_midpoint(p) - [x0, y0]) * s
        a, b = path[0], path[-1]
        d = (b - a) / max(math.dist(a, b), 1e-9)
        nrm = np.array([-d[1], d[0]])
        spot = None
        for off, along in ((14, 0), (-14, 0), (14, 30), (-14, 30), (14, -30), (-14, -30), (30, 0), (-30, 0)):
            c = m + nrm * off + d * along
            box = (c[0] - tw / 2 - 2, c[1] - th / 2 - 2, c[0] + tw / 2 + 2, c[1] + th / 2 + 2)
            if all(box[2] < t[0] or box[0] > t[2] or box[3] < t[1] or box[1] > t[3] for t in taken):
                spot = box
                break
        spot = spot or (m[0] - tw / 2, m[1] - th / 2, m[0] + tw / 2, m[1] + th / 2)
        taken.append(spot)
        labels.append((n, spot, col))
    for n, (bx0, by0, bx1, by1), col in labels:  # labels last, on top of every stroke
        cv2.rectangle(over, (int(bx0), int(by0)), (int(bx1), int(by1)), (255, 255, 255), -1)
        cv2.putText(over, str(n), (int(bx0) + 2, int(by1) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
    return crop, over


def _url(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _lists(content: str) -> dict | None:
    """The last flat JSON object with an "A" list (models sometimes explain first)."""
    for m in reversed(re.findall(r"\{[^{}]*\}", content or "")):
        data = _json(m)
        if isinstance(data, dict) and isinstance(data.get("A"), list):
            return data
    return None


def ask(images: list[np.ndarray], vcfg: dict, cache_dir: Path) -> tuple[dict | None, str | None]:
    urls = [_url(i) for i in images]
    key = hashlib.sha256(("".join(urls) + PROMPT + vcfg["model"]).encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cf = cache_dir / f"judge-{key}.json"
    if cf.exists():
        rec = json.loads(cf.read_text(encoding="utf-8"))
    else:
        content = [{"type": "image_url", "image_url": {"url": u}} for u in urls]
        content.append({"type": "text", "text": PROMPT})
        payload = {"model": vcfg["model"], "temperature": 0.0, "max_tokens": 8000,  # one short line per stroke, then the lists
                   "messages": [{"role": "user", "content": content}],
                   "chat_template_kwargs": {"enable_thinking": False}}
        rec, error = post_chat(vcfg, payload)
        if rec is None:
            return None, error
    data = _lists(rec["content"])
    if data is None:
        return None, "the answer was not the two lists"
    cf.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    return data, None


def _numbers(v: Any, n: int) -> set[int]:
    return {int(x) for x in v if isinstance(x, (int, float)) and not isinstance(x, bool) and 1 <= x <= n} \
        if isinstance(v, list) else set()


def annotation_mask(page: np.ndarray, prims: list[Prim], ch: float, vcfg: dict, cache_dir: Path,
                    notes: list[str]) -> np.ndarray | None:
    """True for strokes the model calls annotation; None (keep the usual rule) if it cannot say.
    Circles are never judged (holes). Specks shorter than a character are not shown: they count as
    part only where they join two part strokes."""
    ch = float(ch or 20.0)
    numbered = [i for i, p in enumerate(prims) if p.kind != "circle" and p.length >= ch]
    if not numbered:
        return None
    numbered = sorted(numbered, key=lambda i: -prims[i].length)[:MAX_STROKES]
    numbered.sort(key=lambda i: (round(_midpoint(prims[i])[1] / (3 * ch)), _midpoint(prims[i])[0]))
    data, error = ask(list(render(page, prims, numbered)), vcfg, cache_dir)
    if data is None:
        notes.append(f"stroke check by the vision model failed ({error}); kept the usual rule")
        return None
    a, part = _numbers(data.get("A"), len(numbered)), _numbers(data.get("P"), len(numbered))
    mask = np.zeros(len(prims), bool)
    for n, i in enumerate(numbered, 1):
        mask[i] = n in a and n not in part
    edges = [prims[i] for i in numbered if not mask[i]]
    for i, p in enumerate(prims):
        if p.kind == "circle" or i in numbered:
            continue
        joined = sum(any(min(math.dist(e, q.p1), math.dist(e, q.p2)) <= 0.6 * ch for q in edges)
                     for e in (p.p1, p.p2))
        mask[i] = joined < 2
    notes.append(f"vision model judged {len(numbered)} strokes: {int(mask.sum())} annotation strokes removed")
    return mask
