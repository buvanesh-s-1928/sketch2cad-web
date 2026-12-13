"""Choose one drawing per sheet from several candidates (a fitted script, the tracing), with no model.

Every candidate is laid on the same ink the same way (a turn, scale and shift found by matching, then a
least-squares polish: no stretching, so wrong proportions cost something) and measured:

* support    how much of its length lies on ink (invented geometry does not);
* explained  how much of the part's ink it covers (dimension lines and lettering are left out of that ink);
* sizes      how many written sizes its geometry really contains;
* closed     how many line and arc ends meet something;
* shapes     how many it needs. A drawing that traces dimension lines explains more ink with more shapes, so the
             score is multiplied by (fewest shapes / its shapes) ** SHAPE_POWER.

The preferred candidate (the script) is kept unless another one scores more than MARGIN better.
Each appraisal also lists the doubtful places: shapes with no ink under them, part ink nothing explains and
written sizes the geometry lacks, worst first; the app can ask the user about the top few.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .drawcheck import describe, open_ends
from .export import Drawing
from .geometry_model import check_sizes
from .scriptfit import CAPS, CLOSE, NEAR, STEP, WORK, _length, _outline, _Page, _sample, _to_page

SHAPE_POWER = 0.3  # tuned on DEV: how hard a candidate with more shapes than the leanest one is marked down
MARGIN = 0.5  # tuned on DEV: how much better another candidate must score to replace the preferred one
SUPPORTED = 0.7  # a shape with less of its length on ink is doubtful
MIN_BLOB = 25  # work px: smaller unexplained ink is specks
TURNS = tuple(range(-40, 41, 5))
KEEP = 3  # starting poses polished


@dataclass
class Doubt:
    kind: str  # "shape", "ink" or "size"
    what: str  # the shape as a call, or the size as written, or the ink as a place
    where: tuple[float, float] | None  # page px of the sheet (None for a size)
    weight: float  # share of the drawing or of the ink this concerns; sizes count 1 / number of sizes


@dataclass
class Appraisal:
    name: str
    support: float = 0.0
    explained: float = 0.0
    sizes: float = 1.0
    closed: float = 1.0
    shapes: int = 0
    base: float = 0.0  # before the shape count is taken into account
    score: float = 0.0
    doubts: list[Doubt] = field(default_factory=list)
    pose: np.ndarray | None = None  # turn (rad), shift x, shift y, scale on the work page


@dataclass
class Verdict:
    chosen: str | None
    appraisals: dict[str, Appraisal]
    reason: str = ""


# ------------------------------------------------------------------ laying a candidate on the page
def _residual(p: np.ndarray, dense: np.ndarray, page: _Page, cap: float) -> np.ndarray:
    q = _to_page(dense, p)
    d = map_coordinates(page.dist, [q[:, 1], q[:, 0]], order=1, mode="constant", cval=cap)
    near = cKDTree(q).query(page.sparse)[0]
    # support counts per drawn point, explanation per ink point; both capped so strays do not dominate
    return np.concatenate([np.minimum(d, cap) / np.sqrt(len(d)), np.minimum(near, cap) / np.sqrt(len(near))])


def _coarse(pts: list[np.ndarray], page: _Page) -> list[np.ndarray]:
    cuts = np.cumsum([len(p) for p in pts])[:-1]  # each shape is drawn on its own, not joined to the next
    dense = np.concatenate(pts)
    ys, xs = np.nonzero(page.ink)
    bw, bh = np.ptp(np.percentile(xs, [0.5, 99.5])), np.ptp(np.percentile(ys, [0.5, 99.5]))
    pad = 24
    board = cv2.copyMakeBorder(page.reward(), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    ink_len = float(page.ink.sum()) / 3.0
    found = []
    for turn in TURNS:
        th = math.radians(turn)
        q0 = _to_page(dense, np.array([th, 0.0, 0.0, 1.0]))
        w, h = max(np.ptp(q0[:, 0]), 1e-6), max(np.ptp(q0[:, 1]), 1e-6)
        for k in np.linspace(0.3, 1.04, 16):
            sc = k * min(bw / w, bh / h) if w > 0 and h > 0 else 1.0
            sc = min(sc, 1.04 * max(bw / w, bh / h))
            qs = q0 * sc
            lo = qs.min(0)
            tw, th_ = int(np.ptp(qs[:, 0])) + 3, int(np.ptp(qs[:, 1])) + 3
            if tw >= board.shape[1] or th_ >= board.shape[0] or min(tw, th_) < 12:
                continue
            tmpl = np.zeros((th_, tw), np.float32)
            for q in np.split(np.round(qs - lo + 1).astype(np.int32), cuts):
                cv2.polylines(tmpl, [q.reshape(-1, 1, 2)], False, 1.0, 1)
            res = cv2.matchTemplate(board, tmpl, cv2.TM_CCORR)
            _, top, _, loc = cv2.minMaxLoc(res)
            value = 2.0 * top / (float(tmpl.sum()) + ink_len)
            t = np.array([loc[0] - pad + 1, loc[1] - pad + 1], float) - lo
            found.append((value, np.array([th, t[0], t[1], sc])))
    found.sort(key=lambda f: -f[0])
    return [p for _, p in found[:KEEP]]


def _place(ents: list, page: _Page) -> np.ndarray | None:
    pts = [_sample(e, max(3, int(_length(e) / STEP) + 1)) for e in ents]
    dense = np.concatenate(pts)
    if len(dense) < 3 or not len(page.points):
        return None
    best, best_cost = None, math.inf
    for p in _coarse(pts, page):
        for cap in CAPS:
            r = least_squares(_residual, p, args=(dense, page, cap), loss="soft_l1", f_scale=cap / 3, max_nfev=40)
            p = r.x
        cost = float(np.sum(_residual(p, dense, page, CAPS[-1]) ** 2))
        if cost < best_cost:
            best, best_cost = p, cost
    return best


# ------------------------------------------------------------------ measuring
def _sizes(dims: list, dr: Drawing, ents: list) -> tuple[float, list[str]]:
    """(share of the written sizes the geometry contains, the texts of those it lacks)."""
    records = [{"text": d.text, "kind": d.kind, "value": d.value, "count": getattr(d, "count", 1), "status": "read",
                "reason": "", "bound": []} for d in dims
               if d.kind in ("linear", "diameter", "radius") and d.status != "rejected" and d.value > 0]
    if not records:
        return 1.0, []
    check_sizes(records, [ents], Drawing(entities=list(dr.entities)))  # the check adds dimensions to its copy
    missing = [r["text"] for r in records if r["status"] != "bound"]
    return 1.0 - len(missing) / len(records), missing


def appraise(name: str, dr: Drawing, page: _Page, dims: list, ink_shape: tuple[int, int]) -> Appraisal:
    """One candidate against the page. `ink_shape`: the full sheet's (h, w), to give doubts in sheet px."""
    ents = _outline(dr)
    out = Appraisal(name, shapes=len(ents))
    pose = _place(ents, page) if ents else None
    if pose is None:
        return out
    out.pose = pose
    H, W = page.dist.shape
    drawn = np.zeros((H, W), np.uint8)
    on = total = 0.0
    per: list[float] = []
    for e in ents:
        q = _to_page(_sample(e, max(3, int(_length(e) * pose[3] / STEP) + 1)), pose)
        qi = np.round(q).astype(int)
        inside = (qi[:, 0] >= 0) & (qi[:, 0] < W) & (qi[:, 1] >= 0) & (qi[:, 1] < H)
        hit = np.zeros(len(qi), bool)
        hit[inside] = page.dist[qi[inside, 1], qi[inside, 0]] <= NEAR
        length = float(np.hypot(*np.diff(q, axis=0).T).sum())
        on, total = on + float(hit.mean()) * length, total + length
        per.append(float(hit.mean()))
        cv2.polylines(drawn, [qi.reshape(-1, 1, 2)], False, 1, int(2 * CLOSE))
    out.support = on / max(total, 1e-9)
    unexplained = page.ink & (drawn == 0)
    out.explained = 1.0 - float(unexplained.sum()) / max(float(page.ink.sum()), 1.0)
    out.sizes, missing = _sizes(dims, dr, ents)
    loose, n_ends = open_ends(ents)
    out.closed = 1.0 - len(loose) / n_ends if n_ends else 1.0
    out.base = out.support * out.explained * (0.5 + 0.5 * out.sizes) * (0.7 + 0.3 * out.closed)

    k = 1.0 / page.s
    lengths = [_length(e) for e in ents]
    for e, v, ln in zip(ents, per, lengths):
        if v < SUPPORTED:
            mid = _to_page(_sample(e, 3)[1:2], pose)[0] * k
            out.doubts.append(Doubt("shape", describe(e), (float(mid[0]), float(mid[1])), (1 - v) * ln / sum(lengths)))
    n, lab, stats, cen = cv2.connectedComponentsWithStats(unexplained.astype(np.uint8), connectivity=8)
    area_all = max(float(page.ink.sum()), 1.0)
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a >= MIN_BLOB:
            where = (float(cen[i, 0] * k), float(cen[i, 1] * k))
            out.doubts.append(Doubt("ink", "part ink that no shape explains", where, a / area_all))
    for t in missing:
        out.doubts.append(Doubt("size", t, None, 1.0 / max(len(dims), 1)))
    out.doubts.sort(key=lambda d: -d.weight)
    return out


def choose(apps: dict[str, Appraisal], prefer: str, power: float = SHAPE_POWER, margin: float = MARGIN) -> Verdict:
    """The preferred candidate, unless another scores more than `margin` (a share) better."""
    live = {k: a for k, a in apps.items() if a.shapes and a.pose is not None}
    if not live:
        return Verdict(None, apps, "no candidate could be laid on the page")
    lean = min(a.shapes for a in live.values())
    for a in live.values():
        a.score = a.base * (lean / a.shapes) ** power
    if prefer not in live:
        top = max(live, key=lambda k: live[k].score)
        return Verdict(top, apps, f"{prefer} missing")
    top = max(live, key=lambda k: live[k].score)
    if top != prefer and live[top].score > (1 + margin) * live[prefer].score:
        return Verdict(top, apps, f"{top} scores {live[top].score:.2f} against {live[prefer].score:.2f}")
    return Verdict(prefer, apps, "preferred kept")


def referee(candidates: dict[str, Drawing | None], ink: np.ndarray, part: list[np.ndarray],
            annotation: list[np.ndarray], dims: list, prefer: str = "script") -> Verdict:
    """`ink`, `part`, `annotation`, `dims` as the fit takes them (page px). Candidates that are None are skipped."""
    page = _Page(ink, part, annotation, dims)
    apps = {k: appraise(k, d, page, dims, ink.shape) for k, d in candidates.items() if d is not None}
    return choose(apps, prefer)


def worst(a: Appraisal, n: int = 3) -> list[Doubt]:
    """The places to ask the user about."""
    return a.doubts[:n]


__all__ = ["Appraisal", "Doubt", "Verdict", "appraise", "choose", "referee", "worst", "WORK"]
