"""What the web app's live view draws while a drawing is converted.

Each function turns one stage's own intermediate result (page outline, label boxes, traced strokes,
cleaned geometry, matched sizes) into small JSON for the browser, plus two preview pictures. Nothing
here feeds back into the conversion, and nothing is made up for show.

Coordinates are rectified-page pixels (y down). Cleaned and sized geometry is in the straightened
frame; "turn" in the cleaned event is the SVG rotation that puts it back over the page.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .restore import flatten_paper
from .vectorize import Prim

MAX_STROKES = 600  # the longest ones; a dense sheet has thousands of crumbs nobody would see
MAX_LABELS = 200
PHOTO_SIDE, PAGE_SIDE = 1400, 1600
# for the page preview only: pale pencil reads better darker, while white paper stays white
DARKEN = (np.linspace(0.0, 1.0, 256) ** 1.8 * 255).round().astype(np.uint8)

log = logging.getLogger(__name__)


def observer(observe: Callable[[str, dict], None] | None) -> Callable[[str, Callable[[], dict]], None]:
    """`show(kind, build)`: builds and sends one event. The view is a courtesy, so a fault in it is
    logged and never stops the conversion; with nobody watching nothing is even built."""
    def show(kind: str, build: Callable[[], dict]) -> None:
        if observe is None:
            return
        try:
            observe(kind, build())
        except Exception:  # noqa: BLE001
            log.warning("live view event %r failed", kind, exc_info=True)

    return show


def _num(v: Any) -> float:
    f = float(v)
    return round(f, 1) if math.isfinite(f) else 0.0


def _pt(p: Any) -> list[float]:
    return [_num(p[0]), _num(p[1])]


def _save(img: np.ndarray, out: Path, side: int) -> None:
    s = side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if ok:  # written in one go, so a browser never fetches half a picture
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(buf.tobytes())
        tmp.replace(out)


# ---------------------------------------------------------------- the page
def page_event(photo: np.ndarray, page: np.ndarray, H: np.ndarray, notes: list[str], out_dir: Path,
               name: str) -> dict[str, Any]:
    """Previews of the photo as loaded and of the straightened, evenly lit page; and where the
    page's corners were on the photo (shares of its width and height), if an outline was found."""
    _save(photo, out_dir / f"{name}.photo.jpg", PHOTO_SIDE)
    _save(cv2.LUT(flatten_paper(page), DARKEN), out_dir / f"{name}.page.jpg", PAGE_SIDE)
    ph, pw = photo.shape[:2]
    h, w = page.shape[:2]
    quad = None
    if any(n.startswith("page found") for n in notes):
        corners = np.float32([[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]])
        back = cv2.perspectiveTransform(corners, np.linalg.inv(H))[0]
        quad = [[round(float(x) / pw, 4), round(float(y) / ph, 4)] for x, y in back]
    return {"photo": [pw, ph], "page": [w, h], "quad": quad}


# ---------------------------------------------------------------- the labels
def labels_event(dims: list, asked: bool, error: str | None) -> dict[str, Any]:
    labels = [{"i": i, "text": d.text[:40], "ok": d.status != "rejected",
               "box": [_num(v) for v in d.bbox] if d.bbox else None}
              for i, d in enumerate(dims[:MAX_LABELS])]
    return {"asked": asked, "failed": bool(error), "labels": labels}


# ---------------------------------------------------------------- strokes as traced
def _sweep(p: Prim) -> tuple[float, float]:
    """(start angle, signed sweep) of an arc running from p1 through pm to p2, in page coordinates."""
    a1 = math.atan2(p.p1[1] - p.c[1], p.p1[0] - p.c[0])
    a2 = math.atan2(p.p2[1] - p.c[1], p.p2[0] - p.c[0])
    am = math.atan2(p.pm[1] - p.c[1], p.pm[0] - p.c[0])
    sweep = (a2 - a1) % (2 * math.pi)
    if (am - a1) % (2 * math.pi) > sweep:
        sweep -= 2 * math.pi
    return a1, sweep


def _radius(p: Prim) -> float:
    return p.r if p.r > 0 else math.dist(p.c, p.p1)


def _fitted(p: Prim, n: int) -> np.ndarray:
    """n points along the fitted line, arc or circle."""
    if p.kind == "line":
        t = np.linspace(0.0, 1.0, n)[:, None]
        return (1 - t) * np.array(p.p1, float) + t * np.array(p.p2, float)
    a0, sweep = (0.0, 2 * math.pi) if p.kind == "circle" else _sweep(p)
    a = a0 + np.linspace(0.0, sweep, n)
    return np.c_[p.c[0] + _radius(p) * np.cos(a), p.c[1] + _radius(p) * np.sin(a)]


def _inked(p: Prim, fit: np.ndarray) -> np.ndarray:
    """The pixels the primitive was fitted to, as a path with one point per point of `fit`, so the
    browser can show the drawn stroke becoming the fitted one."""
    n = len(fit)
    pts = np.asarray(p.support, float)
    if len(pts) < 2:
        return fit
    if p.kind == "circle":  # unordered rim pixels: average them by angle
        ang = np.arctan2(pts[:, 1] - p.c[1], pts[:, 0] - p.c[0]) % (2 * math.pi)
        step = 2 * math.pi / (n - 1)
        which = np.round(ang / step).astype(int) % (n - 1)
        out = fit.copy()
        for i in range(n - 1):
            sel = which == i
            if sel.any():
                out[i] = pts[sel].mean(axis=0)
        out[-1] = out[0]
        return out
    if np.linalg.norm(pts[-1] - fit[0]) < np.linalg.norm(pts[0] - fit[0]):
        pts = pts[::-1]  # chain order may run the other way
    return pts[np.round(np.linspace(0, len(pts) - 1, n)).astype(int)]


def strokes_event(prims: list[Prim]) -> dict[str, Any]:
    keep = [p for p in prims if p.support is not None and len(p.support) > 1]
    keep = sorted(keep, key=lambda p: -p.length)[:MAX_STROKES]
    out = []
    for p in keep:
        n = int(min(48, max(6, p.length / 12))) if p.kind == "line" else int(min(64, max(24, p.length / 10)))
        fit = _fitted(p, n)
        out.append({"kind": p.kind, "ink": [_pt(q) for q in _inked(p, fit)], "fit": [_pt(q) for q in fit]})
    return {"strokes": out, "total": len(prims)}


# ---------------------------------------------------------------- after clean-up
def _path(p: Prim) -> str:
    """SVG path of one primitive (numbers only)."""
    if p.kind == "line":
        return "M{} {}L{} {}".format(*_pt(p.p1), *_pt(p.p2))
    r = _num(_radius(p))
    cx, cy = _pt(p.c)
    if p.kind == "circle":
        left, right = _num(cx - r), _num(cx + r)
        return f"M{right} {cy}A{r} {r} 0 1 1 {left} {cy}A{r} {r} 0 1 1 {right} {cy}Z"
    a0, sweep = _sweep(p)
    s = _pt((p.c[0] + r * math.cos(a0), p.c[1] + r * math.sin(a0)))
    e = _pt((p.c[0] + r * math.cos(a0 + sweep), p.c[1] + r * math.sin(a0 + sweep)))
    return f"M{s[0]} {s[1]}A{r} {r} 0 {int(abs(sweep) > math.pi)} {int(sweep > 0)} {e[0]} {e[1]}"


def cleaned_event(cl: Any) -> dict[str, Any]:
    ann = sorted(cl.annotation, key=lambda p: -p.length)[:MAX_STROKES]
    return {
        "turn": [round(-float(cl.rotation_deg), 3), *_pt(cl.pivot)],
        "outline": [_path(p) for p in cl.outline[:MAX_STROKES]],  # same order as the matched sizes use
        "annotation": [{"d": _path(p), "centre": p.layer == "CENTER"} for p in ann],
    }


# ---------------------------------------------------------------- matched sizes
def _across(p: Prim, coord: float, axis: int) -> float:
    """The other coordinate of the feature at `coord` on a primitive (where its extension line starts)."""
    if p.kind == "line":
        q = p.p1 if abs(p.p1[axis] - coord) <= abs(p.p2[axis] - coord) else p.p2
    else:
        q = p.c
    return q[1 - axis]


def sized_event(dims: list, good: list, outline: list[Prim], scale: Any, units: str) -> dict[str, Any]:
    index = {id(d): i for i, d in enumerate(dims[:MAX_LABELS])}
    matches = []
    for b in good:
        i = index.get(id(b.dim))
        if i is None or not b.prims:
            continue
        m: dict[str, Any] = {"i": i, "kind": b.kind, "prims": [int(k) for k in b.prims if k < MAX_STROKES],
                             "anchor": _pt(b.anchor)}
        if b.kind in ("span_x", "span_y") and len(b.prims) > 1:
            axis = 0 if b.kind == "span_x" else 1
            m["a"], m["b"] = _num(b.a), _num(b.b)
            m["from"] = [_num(_across(outline[b.prims[0]], b.a, axis)),
                         _num(_across(outline[b.prims[1]], b.b, axis))]
        elif b.kind in ("circle", "arc"):  # the leader goes to the nearest of the features it sizes
            p = min((outline[k] for k in b.prims), key=lambda q: math.dist(q.c, b.anchor))
            m["c"], m["r"] = _pt(p.c), _num(_radius(p))
        elif b.kind == "pcd":  # the pitch circle: centred on the largest other circle, as in the drawing
            others = [q for k, q in enumerate(outline) if q.kind == "circle" and k not in b.prims]
            if others:
                centre = max(others, key=lambda q: q.r).c
                radii = [math.dist(outline[k].c, centre) for k in b.prims]
                m["ring"] = [*_pt(centre), _num(np.median(radii))]
        matches.append(m)
    return _sized(matches, dims, scale, units)


def solved_event(dims: list, scale: Any, units: str) -> dict[str, Any]:
    """The "sized" event for a drawing the constraint solver sized. No matches: the solver does not say
    which traced strokes each size was measured between, so no dimension lines are animated."""
    return _sized([], dims, scale, units)


def _sized(matches: list, dims: list, scale: Any, units: str) -> dict[str, Any]:
    """Every field the view reads, whichever way the drawing was sized."""
    return {
        "matches": matches,
        "status": [d.status for d in dims[:MAX_LABELS]],
        "units": units,
        "scale": {"x": float(scale.sx), "y": float(scale.sy), "used": int(scale.n_used),
                  "given": scale.method.startswith("given")},
    }
