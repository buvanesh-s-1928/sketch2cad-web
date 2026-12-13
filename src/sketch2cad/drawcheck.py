"""Check a model's drawing against the sketch it came from, with no ground truth.

The drawing is in millimetres and a sketch is not drawn to scale, so the drawing is first laid over
the page: a scale and shift per axis found by template matching, then each distinct x and y of the
drawing is nudged onto the ink without changing their order, which absorbs uneven proportions.
Then four things are measured:

* support: how much of the drawing has ink under it (invented geometry does not);
* explained: how much of the ink, lettering left out, the drawing covers;
* sizes: how many of the written sizes the geometry really contains;
* closed: how many line and arc ends meet something (part outlines are closed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .export import Drawing
from .geometry import Arc, Circle, Line, sample_points
from .geometry_model import check_sizes

WORK = 800  # long side of the page the fit works on
NEAR = 5.0  # px at that size: this close to ink counts as on it
FAR = 16.0  # px: distances are cut off here while fitting
SUPPORTED = 0.7  # an edge with less of its length on ink is reported


@dataclass
class Check:
    support: float
    explained: float
    sizes: float
    closed: float
    score: float
    unsupported: list[str] = field(default_factory=list)
    missing_sizes: list[str] = field(default_factory=list)
    open_ends: list[tuple[float, float]] = field(default_factory=list)
    overlay: np.ndarray | None = None


# ------------------------------------------------------------------ the drawing in page pixels


class _Warp:
    """mm -> work px: monotone piecewise-linear in x and in y, so that edges stay straight and rounded
    corners stay joined to them. A circle has a width and height of its own: nobody draws one to scale
    or quite round."""

    def __init__(self, ents: list, sx: float, sy: float, ox: float, oy: float, x0: float, y1: float):
        diag = _diag(ents)
        self.kx, self.ky = _levels(ents, 0, 0.004 * diag), _levels(ents, 1, 0.004 * diag)
        self.vx = ox + sx * (self.kx - x0)
        self.vy = oy + sy * (y1 - self.ky)  # y grows downwards on the page
        self.sx, self.sy = sx, sy
        self.grow: dict = {}  # circle -> (x, y): how much bigger or smaller than scale it was drawn

    @staticmethod
    def _axis(v: np.ndarray, knots: np.ndarray, vals: np.ndarray, slope: float) -> np.ndarray:
        out = np.interp(v, knots, vals)
        out = np.where(v < knots[0], vals[0] + slope * (v - knots[0]), out)
        return np.where(v > knots[-1], vals[-1] + slope * (v - knots[-1]), out)

    def map(self, pts: np.ndarray) -> np.ndarray:
        return np.c_[self._axis(pts[:, 0], self.kx, self.vx, self.sx),
                     self._axis(pts[:, 1], self.ky, self.vy, -self.sy)]

    def points(self, e, step: float = 2.0) -> np.ndarray:
        """Points along the entity on the page, about `step` px apart."""
        scale = math.sqrt(self.sx * self.sy)
        if isinstance(e, Line):
            a, b = self.map(np.array([e.start, e.end], float))
            n = max(2, int(math.dist(a, b) / step) + 1)
            return a + (b - a) * np.linspace(0, 1, n)[:, None]
        if isinstance(e, Arc):
            return self.map(sample_points(e, step / scale))
        r = e.radius * scale
        gx, gy = self.grow.get(e, (1.0, 1.0))
        a = np.linspace(0, 2 * math.pi, max(8, int(2 * math.pi * r / step) + 1))
        return self.map(np.array([e.center], float))[0] + r * np.c_[gx * np.cos(a), -gy * np.sin(a)]


def _ends(e) -> list[tuple[float, float]]:
    if isinstance(e, Line):
        return [e.start, e.end]
    return [e.start_point, e.end_point] if isinstance(e, Arc) else []


def _keys(e) -> list[tuple[float, float]]:
    return _ends(e) if isinstance(e, Line) else [e.center, *_ends(e)]


def _levels(ents: list, axis: int, tol: float) -> np.ndarray:
    vals = sorted(p[axis] for e in ents for p in _keys(e))
    out = [vals[0]]
    for v in vals[1:]:
        if v - out[-1] > tol:
            out.append(v)
    return np.array(out, float)


def _diag(ents: list) -> float:
    pts = np.concatenate([sample_points(e, 5.0) for e in ents])
    return float(max(np.hypot(*np.ptp(pts, axis=0)), 1e-6))


# ------------------------------------------------------------------ laying it over the page


def _first_fit(ents: list, ink: np.ndarray, reward: np.ndarray) -> _Warp:
    """One scale and shift per axis: try a range of sizes, each at its best position."""
    pts = np.concatenate([sample_points(e, _diag(ents) / 600) for e in ents])
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    w, h = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
    ys, xs = np.nonzero(ink)
    bw, bh = np.percentile(xs, 99.5) - np.percentile(xs, 0.5), np.percentile(ys, 99.5) - np.percentile(ys, 0.5)
    pad = 24
    board = cv2.copyMakeBorder(reward, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    ink_len = float(ink.sum()) / 3.0  # strokes are about three pixels wide at this size
    best = None
    for kx in np.linspace(0.3, 1.04, 20):
        for ratio in (0.7, 0.8, 0.9, 1.0, 1.12, 1.25, 1.42):  # sketch proportions are not exact
            sx = kx * bw / w
            sy = sx * ratio
            tw, th = int(sx * w) + 3, int(sy * h) + 3
            if tw >= board.shape[1] or th >= board.shape[0] or th > 1.08 * bh or min(tw, th) < 12:
                continue
            tmpl = np.zeros((th, tw), np.float32)
            for e in ents:
                q = (sample_points(e, _diag(ents) / 300) - [x0, y0]) * [sx, -sy] + [1, th - 2]
                cv2.polylines(tmpl, [np.round(q).astype(np.int32)], False, 1.0, 1)
            res = cv2.matchTemplate(board, tmpl, cv2.TM_CCORR)
            _, top, _, loc = cv2.minMaxLoc(res)
            value = 2.0 * top / (float(tmpl.sum()) + ink_len)  # on ink, and explaining much of it
            if best is None or value > best[0]:
                best = (value, sx, sy, loc[0] - pad + 1, loc[1] - pad + 1)
    if best is None:  # the drawing has no usable extent: lay it over the ink's box
        s = min(bw / w, bh / h)
        best = (0.0, s, s, float(xs.min()), float(ys.min()))
    _, sx, sy, ox, oy = best
    return _Warp(ents, sx, sy, ox, oy, x0, y1)


def _size_circle(warp: _Warp, e: Circle, cost) -> None:
    """The size it was drawn at, then a little out of round. Stays to scale unless the ink says otherwise."""
    tried = {}
    for f in (0.8, 0.86, 0.91, 0.95, 1.0, 1.05, 1.1, 1.17, 1.25):
        warp.grow[e] = (f, f)
        tried[f] = cost([e]) + 0.3 * abs(f - 1)
    f = min(tried, key=tried.get)
    tried = {}
    for gx in (f - 0.05, f - 0.025, f, f + 0.025, f + 0.05):
        for gy in (f - 0.05, f - 0.025, f, f + 0.025, f + 0.05):
            warp.grow[e] = (gx, gy)
            tried[gx, gy] = cost([e]) + 0.3 * (abs(gx - 1) + abs(gy - 1)) / 2
    warp.grow[e] = min(tried, key=tried.get)


def _nudge(warp: _Warp, ents: list, dist: np.ndarray, sweeps: int = 3) -> None:
    """Move one x or y level at a time to where the edges using it sit best on ink."""
    H, W = dist.shape
    cut = np.minimum(dist, FAR)

    def cost(group: list) -> float:
        total, n = 0.0, 0
        for e in group:
            q = np.round(warp.points(e, 3.0)).astype(int)
            inside = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
            total += float(cut[q[inside, 1], q[inside, 0]].sum()) + FAR * int((~inside).sum())
            n += len(q)
        return total / max(n, 1)

    reach = [36, 16, 6]
    circles = [e for e in ents if isinstance(e, Circle)]
    for sweep in range(sweeps):
        for e in circles:
            _size_circle(warp, e, cost)
        for axis, knots, values in ((0, warp.kx, warp.vx), (1, warp.ky, warp.vy)):
            falls = axis == 1  # page y decreases as drawing y grows
            for i, k in enumerate(knots):
                tol = 0.004 * _diag(ents)
                group = [e for e in ents if any(abs(p[axis] - k) <= tol for p in _keys(e))]
                if not group:
                    continue
                start = values[i]
                lo, hi = -math.inf, math.inf
                if i:
                    lo, hi = (lo, values[i - 1] - 2) if falls else (values[i - 1] + 2, hi)
                if i + 1 < len(knots):
                    lo, hi = (max(lo, values[i + 1] + 2), hi) if falls else (lo, min(hi, values[i + 1] - 2))
                best, best_cost = start, cost(group)
                for d in range(-reach[sweep], reach[sweep] + 1, 2):
                    v = start + d
                    if not lo <= v <= hi:
                        continue
                    values[i] = v
                    c = cost(group) + 0.002 * abs(d)  # stay put unless moving helps
                    if c < best_cost:
                        best, best_cost = v, c
                values[i] = best


# ------------------------------------------------------------------ the checks


def _distance_to(p: tuple[float, float], e) -> float:
    if isinstance(e, Line):
        a, b = np.asarray(e.start), np.asarray(e.end)
        t = float(np.clip((np.asarray(p) - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1))
        return float(np.linalg.norm(np.asarray(p) - (a + t * (b - a))))
    ring = abs(math.dist(p, e.center) - e.radius)
    if isinstance(e, Circle):
        return ring
    angle = math.degrees(math.atan2(p[1] - e.center[1], p[0] - e.center[0]))
    if (angle - e.start_angle) % 360 <= e.sweep:
        return ring
    return min(math.dist(p, e.start_point), math.dist(p, e.end_point))


def open_ends(ents: list) -> tuple[list[tuple[float, float]], int]:
    """(ends that meet nothing, number of ends)."""
    if not ents:
        return [], 0
    tol = 0.005 * _diag(ents)
    loose, total = [], 0
    for e in ents:
        for p in _ends(e):
            total += 1
            if not any(o is not e and _distance_to(p, o) <= tol for o in ents):
                loose.append(p)
    return loose, total


def _sizes(dims: list, dr: Drawing, ents: list) -> tuple[float, list[str]]:
    records = [{"text": d.text, "kind": d.kind, "value": d.value, "count": d.count, "status": "read",
                "reason": "", "bound": []} for d in dims
               if d.kind in ("linear", "diameter", "radius") and d.status != "rejected" and d.value > 0]
    if not records:
        return 1.0, []
    scratch = Drawing(entities=list(dr.entities))  # the check adds dimension entities to its copy
    check_sizes(records, [ents], scratch)
    missing = [r["text"] for r in records if r["status"] != "bound"]
    return 1.0 - len(missing) / len(records), missing


def describe(e) -> str:
    if isinstance(e, Line):
        return "line({:g}, {:g}, {:g}, {:g})".format(*(round(v, 1) for v in (*e.start, *e.end)))
    if isinstance(e, Circle):
        return "circle({:g}, {:g}, {:g})".format(*(round(v, 1) for v in (*e.center, e.radius)))
    return "arc({:g}, {:g}, {:g}, {:g}, {:g})".format(*(round(v, 1) for v in (
        *e.center, e.radius, e.start_angle, e.end_angle)))


def check(dr: Drawing, ink: np.ndarray, gray: np.ndarray, dims: list, overlay: bool = True) -> Check:
    """`ink` and `gray`: the page; `dims`: the written sizes the reader found, boxes in page px."""
    ents = [e for _, e in dr.entities if e.layer == "OUTLINE" and isinstance(e, Line | Arc | Circle)]
    s = WORK / max(ink.shape)
    small = cv2.resize(ink.astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_AREA) > 0.2
    for d in dims:  # lettering is not geometry
        if d.bbox:
            x0, y0, x1, y1 = (int(v * s) for v in d.bbox)
            small[max(y0 - 2, 0):y1 + 3, max(x0 - 2, 0):x1 + 3] = False
    if not ents or not small.any():
        return Check(0.0, 0.0, 0.0, 0.0, 0.0)
    dist = cv2.distanceTransform((~small).astype(np.uint8), cv2.DIST_L2, 3)
    reward = (dist <= NEAR).astype(np.float32)
    warp = _first_fit(ents, small, reward)
    _nudge(warp, ents, dist)

    H, W = dist.shape
    on, length, per = 0.0, 0.0, []
    drawn = np.zeros((H, W), np.uint8)
    for e in ents:
        q = warp.points(e)
        qi = np.round(q).astype(int)
        inside = (qi[:, 0] >= 0) & (qi[:, 0] < W) & (qi[:, 1] >= 0) & (qi[:, 1] < H)
        hit = np.zeros(len(qi), bool)
        hit[inside] = dist[qi[inside, 1], qi[inside, 0]] <= NEAR
        share = float(hit.mean())
        L = float(np.sum(np.hypot(*np.diff(q, axis=0).T)))
        on, length = on + share * L, length + L
        per.append(share)
        cv2.polylines(drawn, [qi.reshape(-1, 1, 2)], False, 1, int(2 * NEAR))
    support = on / max(length, 1e-9)
    explained = float((small & (drawn > 0)).sum()) / max(float(small.sum()), 1.0)
    sizes, missing = _sizes(dims, dr, ents)
    loose, total = open_ends(ents)
    closed = 1.0 - len(loose) / total if total else 1.0
    score = support * (0.4 + 0.6 * sizes) * (0.6 + 0.4 * closed) * (0.5 + 0.5 * explained)

    out = Check(support, explained, sizes, closed, score,
                [describe(e) for e, v in zip(ents, per) if v < SUPPORTED], missing, loose)
    if overlay:
        k = 1600 / max(gray.shape)
        page = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(cv2.addWeighted(page, 0.65, np.full_like(page, 255), 0.35, 0), cv2.COLOR_GRAY2BGR)
        for e, v in zip(ents, per):
            q = np.round(warp.points(e) * (k / s)).astype(np.int32)
            colour = (0, 150, 0) if v >= SUPPORTED else (0, 0, 230)
            cv2.polylines(img, [q.reshape(-1, 1, 2)], False, colour, 3, cv2.LINE_AA)
        out.overlay = img
    return out


def summary(c: Check) -> dict[str, Any]:
    return {"support": round(c.support, 3), "explained": round(c.explained, 3), "sizes": round(c.sizes, 3),
            "closed": round(c.closed, 3), "score": round(c.score, 3)}
