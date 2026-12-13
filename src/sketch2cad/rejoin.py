"""Join part strokes again before fitting shapes to them.

The tracer ends a stroke at every junction, including where a leader or centre line merely touches a
part edge, and fits each piece by itself: half of a large curve bulges too little to look curved, so it
comes out as straight pieces. Once the annotation is known, the part strokes that carry on into each
other across such a junction are put end to end and fitted as one path, with as few lines and arcs as
stay within the stroke's own width of the ink.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from .gtools import fit_circle_taubin, fit_line
from .vectorize import Prim, _arc_from, _dp, _line_from

MAX_BEND = 40.0  # degrees: ends that turn more than this at a junction are a corner, not one edge
MAX_BREAKS = 150  # candidate places along a path where one shape may end and the next begin
# A fit's cost: a price for each shape, plus its squared error counted in units of the pen's own jitter.
LINE_PRICE, ARC_PRICE = 25.0, 30.0  # an arc has one more thing to choose than a line
OUTLIER = 9.0  # a pixel counts for no more than this, however far off (crossings leave bumps)
JITTER_OF_WIDTH = 0.35  # the pen's own jitter, as a share of its width
MIN_BULGE = 2.0  # an arc must stand off its chord by this many tolerances, or it is a wavy straight line


# ------------------------------------------------------------------ which strokes carry on into which


def _arclength(pts: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])


def _outward(pts: np.ndarray, skip: float, span: float) -> np.ndarray:
    """Direction in which a stroke leaves its first point, measured a little way in from it."""
    s = _arclength(pts)
    window = pts[(s >= min(skip, s[-1] / 4)) & (s <= skip + span)]
    if len(window) < 3:
        window = pts[: max(3, len(pts) // 2)]
    if len(window) < 3:
        d = pts[0] - pts[-1]
    else:
        d = fit_line(window)[1]
        if d @ (window[0] - window[-1]) < 0:
            d = -d
    return d / max(float(np.hypot(*d)), 1e-9)


def _pairs(items: list[Prim], removed: cKDTree | None, width: float) -> tuple[dict, set]:
    """({(stroke, end): (stroke, end)} for ends that carry on into each other, the touched ones)."""
    reach = max(5.0, 1.8 * width)
    ends = np.array([p.support[k] for p in items for k in (0, -1)], float)
    keys = [(i, e) for i in range(len(items)) for e in (0, 1)]
    out = [_outward(p.support if e == 0 else p.support[::-1], width, max(12.0, 4 * width))
           for p in items for e in (0, 1)]
    candidates = []
    for a, b in cKDTree(ends).query_pairs(reach):
        (i, _), (j, _) = keys[a], keys[b]
        if i == j:
            continue
        bend = math.degrees(math.acos(float(np.clip(-out[a] @ out[b], -1.0, 1.0))))
        if bend <= MAX_BEND:
            candidates.append((bend + 0.5 * math.dist(ends[a], ends[b]), a, b))
    link: dict = {}
    touched: set = set()
    for _, a, b in sorted(candidates):
        if keys[a] in link or keys[b] in link:
            continue
        link[keys[a]], link[keys[b]] = keys[b], keys[a]
        if removed is not None and any(removed.query_ball_point(ends[k], reach) for k in (a, b)):
            touched |= {keys[a], keys[b]}
    return link, touched


def _runs(n: int, link: dict) -> list[tuple[list[tuple[int, int]], bool]]:
    """Chains of strokes: ([(stroke, end it is entered by)], closed)."""
    seen: set[int] = set()
    runs = []
    starts = [(i, e) for i in range(n) for e in (0, 1) if (i, e) not in link]
    starts += [(i, 0) for i in range(n)]  # what is left are loops
    for i, e in starts:
        if i in seen:
            continue
        run, closed = [], False
        while True:
            seen.add(i)
            run.append((i, e))
            nxt = link.get((i, 1 - e))
            if nxt is None:
                break
            if nxt[0] in seen:
                closed = nxt == run[0]
                break
            i, e = nxt
        runs.append((run, closed))
    return runs


def _path(items: list[Prim], run: list, closed: bool, trim: float) -> np.ndarray:
    """The pixels of a run in order, leaving out what lies right at each junction (it is bent by the crossing)."""
    parts = []
    for k, (i, e) in enumerate(run):
        pts = items[i].support if e == 0 else items[i].support[::-1]
        s = _arclength(pts)
        lo = trim if (k or closed) else -1.0
        hi = s[-1] - trim if (k < len(run) - 1 or closed) else s[-1] + 1.0
        kept = pts[(s >= lo) & (s <= hi)]
        parts.append(kept if len(kept) >= 2 else pts[len(pts) // 2 : len(pts) // 2 + 1])
    return np.concatenate(parts).astype(float)


# ------------------------------------------------------------------ fewest lines and arcs along a path


def _within(off: np.ndarray, tol: float) -> bool:
    drop = max(0, len(off) // 50)  # a couple of stray pixels do not decide
    return float(np.partition(off, len(off) - 1 - drop)[len(off) - 1 - drop]) <= tol


def _error(off: np.ndarray, jitter: float) -> float:
    return float(np.minimum((off / jitter) ** 2, OUTLIER).sum())


def _fit(pts: np.ndarray, tol: float, size: float, jitter: float) -> tuple[float, str, tuple | None] | None:
    """(cost, "line" | "arc", circle) of the better shape for these pixels, or None if neither stays within `tol`."""
    best = None
    c, d, _, _ = fit_line(pts)
    off = np.abs((pts - c) @ np.array([-d[1], d[0]]))
    if _within(off, tol):
        best = (LINE_PRICE + _error(off, jitter), "line", None)
        if best[0] <= ARC_PRICE:
            return best
    circle = fit_circle_taubin(pts)
    if circle is None:
        return best
    cx, cy, r, _ = circle
    off = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
    if r > 4 * size or not _within(off, tol):
        return best
    cost = ARC_PRICE + _error(off, jitter)
    if best is not None and best[0] <= cost:
        return best
    turn = np.diff(np.unwrap(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)))
    total = abs(float(turn.sum()))
    if total > math.radians(345) or float(np.abs(turn).sum()) > 1.6 * total + 0.3:
        return best  # nearly closed, or going back and forth: not one arc
    if total < math.pi and r * (1 - math.cos(total / 2)) < MIN_BULGE * tol:
        return best
    return cost, "arc", circle


def _breaks(pts: np.ndarray, step: float, tol: float) -> list[int]:
    s = _arclength(pts)
    step = max(step, s[-1] / MAX_BREAKS)
    even = np.searchsorted(s, np.arange(0.0, s[-1], step))
    return sorted({0, len(pts) - 1, *even.tolist(), *_dp(pts, 1.5 * tol)})


def segment(pts: np.ndarray, tol: float, size: float, step: float,
            jitter: float) -> list[tuple[int, int, str, tuple | None]]:
    """[(first, last, kind, circle)] covering the path at the least cost, no shape straying beyond `tol`."""
    cuts = _breaks(pts, step, tol)
    best = [0.0] + [math.inf] * (len(cuts) - 1)
    back: list = [None] * len(cuts)
    for j in range(1, len(cuts)):
        misses = 0
        for i in range(j - 1, -1, -1):
            piece = pts[cuts[i] : cuts[j] + 1]
            if len(piece) < 4:
                fit = (LINE_PRICE, "line", None)
            else:
                fit = _fit(piece, tol, size, jitter)
            if fit is None:
                misses += 1
                if misses > 8:  # reaching still further back will not fit either
                    break
                continue
            misses = 0
            if best[i] + fit[0] < best[j]:
                best[j], back[j] = best[i] + fit[0], (i, fit[1], fit[2])
    out, j = [], len(cuts) - 1
    while j > 0:
        i, kind, circle = back[j]
        out.append((cuts[i], cuts[j], kind, circle))
        j = i
    return out[::-1]


def _on(shape: Prim, q: np.ndarray) -> np.ndarray:
    """The point of the shape's line or circle nearest to q."""
    if shape.kind == "line":
        a, d = np.asarray(shape.p1), np.subtract(shape.p2, shape.p1)
        return a + d * float((q - a) @ d / max(d @ d, 1e-9))
    v = q - np.asarray(shape.c)
    return np.asarray(shape.c) + v * shape.r / max(float(np.hypot(*v)), 1e-9)


def _shapes(pts: np.ndarray, closed: bool, tol: float, size: float, step: float, jitter: float) -> list[Prim]:
    if closed:  # start where one shape really ends, not wherever the loop happened to be opened
        first = segment(pts, tol, size, step, jitter)
        if len(first) > 1:
            pts = np.roll(pts, -first[len(first) // 2][0], axis=0)
        pts = np.concatenate([pts, pts[:1]])
    out = []
    for a, b, kind, circle in segment(pts, tol, size, step, jitter):
        piece = pts[a : b + 1]
        if math.dist(piece[0], piece[-1]) <= 2 and kind == "line":
            continue
        out.append(_arc_from(piece, circle) if kind == "arc" else _line_from(piece))
    n = len(out)
    for k in range(n if closed else n - 1):  # neighbours meet
        a, b = out[k], out[(k + 1) % n]
        q = (np.asarray(a.p2) + np.asarray(b.p1)) / 2
        meet = tuple((_on(a, q) + _on(b, q)) / 2)
        if n > 1:
            a.p2, b.p1 = meet, meet
    return out


def rejoin(part: list[Prim], removed: list[Prim], size: float, notes: list[str], tol_of_width: float = 0.8,
           min_tol: float = 2.5, only_touched: bool = True) -> list[Prim]:
    """`part`: the strokes kept as part edges; `removed`: the other traced strokes. Returns the part
    strokes with every run that was cut by removed ink fitted afresh."""
    items = [p for p in part if p.kind in ("line", "arc") and p.support is not None and len(p.support) >= 2]
    if len(items) < 2:
        return part
    width = float(np.median([p.width for p in items])) or 3.0
    ink = [p.support for p in removed if p.support is not None]
    link, touched = _pairs(items, cKDTree(np.concatenate(ink)) if ink else None, width)
    tol = max(min_tol, tol_of_width * width)
    jitter = max(0.8, JITTER_OF_WIDTH * width)
    replaced: set[int] = set()
    made: list[Prim] = []
    for run, closed in _runs(len(items), link):
        if len(run) < 2 or (only_touched and not any((i, e) in touched for i, _ in run for e in (0, 1))):
            continue
        pts = _path(items, run, closed, width)
        if len(pts) < 8:
            continue
        shapes = _shapes(pts, closed, tol, size, max(4.0, 1.5 * width), jitter)
        if not shapes:
            continue
        pieces = [items[i] for i, _ in run]
        for s in shapes:
            s.width = float(np.median([p.width for p in pieces]))
            s.dark = float(np.median([p.dark for p in pieces]))
            s.flags = ["joined across crossing lines"]
        replaced |= {id(p) for p in pieces}
        made += shapes
    if made:
        notes.append(f"{len(replaced)} stroke pieces cut by crossing lines joined into {len(made)} shapes")
    return [p for p in part if id(p) not in replaced] + made
