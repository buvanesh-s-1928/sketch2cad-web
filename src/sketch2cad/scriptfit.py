"""Put a model's drawing script on the ink: keep its shapes, measure the numbers it guessed.

A model that reads a sketch writes a script whose lines, arcs and circles are usually right, but the
sizes that are not written on the sketch are guesses (`W = 100  # estimated`). The ink says where things
are. The numbers typed in the script are the knobs (`drawscript.literals`); this finds the pose that lays
the drawing on the page (a turn, a scale and a shift) and the knob settings that put the drawn shapes on
the part's ink and the traced part strokes on the drawn shapes, with a weak pull towards what the model
wrote. Then it goes back to millimetres: sizes written on the sketch stay exact, the rest are measured.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .drawscript import BadScript, Literal, Script
from .export import Drawing
from .geometry import Arc, Circle, Line

WORK = 800  # long side of the page the fit works on, px
STEP = 2.5  # px between samples along a drawn shape while fitting
CAPS = (30.0, 12.0, 5.0)  # capture range per round: wide first, then narrower
TURNS = tuple(range(-30, 31, 5))  # start rotations, degrees
SCALES = (0.7, 0.8, 0.9, 1.0, 1.12, 1.25, 1.4)
NEAR = 4.0  # px: this close to ink counts as on it (quality)
CLOSE = 5.0  # px: this close to a drawn shape counts as explained (quality)
KEEP_NEAR = 0.25  # a written size this near what the ink says is taken as right and kept exact
NOISE = 0.05  # how far a measurement from the ink is off, as a share
RELEASE = 0.9  # a written size is let go if that brings the cost below this share
DEAD = 1.5  # a guess within this many noise widths of the measurement stays
SNAP = 0.05  # a measured size this near an unused written size takes it
WEIGHT_INK = 0.7  # weight of the ink that the drawing leaves unexplained
PRIOR = 0.03  # weight of the pull towards the model's own numbers
PRIOR_WRITTEN = 0.15  # the same for a number that is written on the sketch
BETTER = 0.02  # the fit must raise the quality at least this much to replace the original
MIN_QUALITY = 0.2


@dataclass
class Change:
    place: str
    old: float
    new: float
    how: str  # "written" or "measured"


@dataclass
class FitResult:
    drawing: Drawing
    changes: list[Change] = field(default_factory=list)
    quality: float = 0.0  # support x explained of the returned drawing at its best pose, 0..1
    original_quality: float = 0.0
    fitted: bool = False  # False: the original is returned
    note: str = ""
    seconds: float = 0.0
    candidate: Drawing | None = None  # what the fit made, whether or not it was good enough to return
    pose: np.ndarray | None = None  # turn, shift, scale on the work page of the returned drawing


# ------------------------------------------------------------------ the page
class _Page:
    def __init__(self, ink: np.ndarray, part: list[np.ndarray], annotation: list[np.ndarray], dims: list):
        self.s = WORK / max(ink.shape)
        small = cv2.resize(ink.astype(np.float32), None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA) > 0.2
        for d in dims:  # lettering is not geometry
            if getattr(d, "bbox", None) and getattr(d, "status", "") != "rejected":
                x0, y0, x1, y1 = (int(v * self.s) for v in d.bbox)
                small[max(y0 - 2, 0):y1 + 3, max(x0 - 2, 0):x1 + 3] = False
        mask = np.zeros(small.shape, np.uint8)
        for a in annotation:
            if len(a) > 1:
                cv2.polylines(mask, [np.round(a * self.s).astype(np.int32).reshape(-1, 1, 2)], False, 1, 5)
        self.ink = small & (mask == 0)
        self.dist = cv2.distanceTransform((~self.ink).astype(np.uint8), cv2.DIST_L2, 3)
        ys, xs = np.nonzero(self.ink)
        self.points = np.c_[xs, ys].astype(float)
        if len(self.points) > 3000:
            self.points = self.points[np.linspace(0, len(self.points) - 1, 3000).astype(int)]
        pts = [p * self.s for p in part if len(p)]
        self.traced = np.concatenate(pts) if pts else np.zeros((0, 2))
        if len(self.traced) > 300:
            self.traced = self.traced[np.linspace(0, len(self.traced) - 1, 300).astype(int)]

        self.sparse = self.points[np.linspace(0, len(self.points) - 1, min(len(self.points), 1200)).astype(int)]

    def reward(self) -> np.ndarray:
        return (self.dist <= 3.0).astype(np.float32)


# ------------------------------------------------------------------ the drawing as points
def _outline(dr: Drawing) -> list:
    return [e for _, e in dr.entities if e.layer == "OUTLINE" and isinstance(e, Line | Arc | Circle)]


def _length(e) -> float:
    if isinstance(e, Line):
        return math.dist(e.start, e.end)
    if isinstance(e, Circle):
        return 2 * math.pi * e.radius
    return math.radians(e.sweep) * e.radius


def _sample(e, n: int) -> np.ndarray:
    if isinstance(e, Line):
        t = np.linspace(0, 1, n)[:, None]
        return np.array(e.start) + (np.array(e.end) - np.array(e.start)) * t
    if isinstance(e, Circle):
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    else:
        a = math.radians(e.start_angle) + math.radians(e.sweep) * np.linspace(0, 1, n)
    return np.array(e.center) + e.radius * np.c_[np.cos(a), np.sin(a)]


def _to_page(pts: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """script mm (y up) -> work px (y down). pose: turn (radians), shift x, shift y, scale."""
    th, tx, ty, sc = pose
    c, s = math.cos(th), math.sin(th)
    x, y = pts[:, 0], -pts[:, 1]
    return np.c_[tx + sc * (c * x - s * y), ty + sc * (s * x + c * y)]


class _Model:
    """A script, its knobs (one per group of numbers that move together) and the page it is fitted to."""

    def __init__(self, script: Script, page: _Page):
        self.script, self.page = script, page
        self.lits: list[Literal] = script.literals
        self.groups = sorted({lit.group for lit in self.lits})
        self.v0 = np.array([next(lit.value for lit in self.lits if lit.group == g) for g in self.groups])
        self.cache: dict[tuple, list | None] = {}
        self.counts: list[int] | None = None
        self.kinds: list[type] | None = None
        self.weight = np.full(len(self.v0), PRIOR)  # pull of each knob towards the model's own number

    def ents(self, vals: np.ndarray) -> list | None:
        key = tuple(np.round(vals, 9))
        if key not in self.cache:
            if len(self.cache) > 4000:
                self.cache.clear()
            over = {(lit.line, lit.col): float(vals[self.groups.index(lit.group)]) for lit in self.lits}
            try:
                self.cache[key] = _outline(self.script.run(over))
            except BadScript:
                self.cache[key] = None
        return self.cache[key]

    def template(self, ents: list, sc: float) -> None:
        self.counts = [max(3, int(_length(e) * sc / STEP) + 1) for e in ents]
        self.kinds = [type(e) for e in ents]

    def points(self, ents: list) -> np.ndarray | None:
        if self.counts is None or len(ents) != len(self.counts) or [type(e) for e in ents] != self.kinds:
            return None
        return np.concatenate([_sample(e, n) for e, n in zip(ents, self.counts)])

    # ---- the residuals
    def residual(self, pose: np.ndarray, vals: np.ndarray, cap: float) -> np.ndarray:
        ents = self.ents(vals)
        pts = None if ents is None else self.points(ents)
        n_a = sum(self.counts or [1])
        n_b = max(len(self.page.traced), 1)
        n_c = max(len(self.page.sparse), 1)
        size = n_a + n_b + n_c + len(vals)
        if pts is None or not np.isfinite(pts).all():
            return np.full(size, 3.0)
        q = _to_page(pts, pose)
        h, w = self.page.dist.shape
        d = map_coordinates(self.page.dist, [q[:, 1], q[:, 0]], order=1, mode="constant", cval=3 * cap)
        a = d / cap / math.sqrt(n_a)
        if len(self.page.traced):
            near = cKDTree(q).query(self.page.traced)[0]
            b = 0.7 * np.minimum(near, 4 * cap) / cap / math.sqrt(n_b)
        else:
            b = np.zeros(0)
        tree = cKDTree(q)
        c = WEIGHT_INK * np.minimum(tree.query(self.page.sparse)[0], 4 * cap) / cap / math.sqrt(n_c)
        prior = self.weight * (vals / self.v0 - 1.0)
        return np.concatenate([a, b, c, prior])

    def solve(self, pose: np.ndarray, vals: np.ndarray, free: np.ndarray | bool, free_scale: bool,
              caps: tuple[float, ...] = CAPS, max_nfev: int = 30) -> tuple[np.ndarray, np.ndarray]:
        """Least squares over the pose (the scale only if `free_scale`) and the knobs marked in `free`."""
        mask = np.full(len(vals), bool(free)) if isinstance(free, bool) else np.asarray(free, bool)
        scale = pose[3]

        def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            v = vals.copy()
            v[mask] = x[3 + free_scale:]
            return np.array([x[0], x[1], x[2], math.exp(x[3]) if free_scale else scale]), v

        x0 = np.r_[pose[0], pose[1], pose[2], [math.log(scale)] if free_scale else [], vals[mask]]
        lo = np.r_[[-np.inf] * (3 + free_scale), 0.25 * self.v0[mask]]
        hi = np.r_[[np.inf] * (3 + free_scale), 4.0 * self.v0[mask]]
        xs = np.r_[[0.05, 20.0, 20.0], [0.05] if free_scale else [], 0.05 * np.abs(self.v0[mask])]
        x = np.clip(x0, lo + 1e-9, hi - 1e-9)
        for cap in caps:
            res = least_squares(lambda z, cap=cap: self.residual(*unpack(z), cap), x, bounds=(lo, hi), loss="soft_l1",
                                f_scale=1.0, x_scale=xs, diff_step=1e-4, max_nfev=max_nfev)
            x = res.x
        return unpack(x)

    # ---- the first pose: a turn, a scale and a shift by template matching
    def starts(self, ents: list, keep: int = 2) -> list[np.ndarray]:
        h, w = self.page.dist.shape
        reward = self.page.reward()
        pad = 24
        board = cv2.copyMakeBorder(reward, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        ink_len = float(self.page.ink.sum()) / 3.0
        raw = np.concatenate([_sample(e, max(3, int(_length(e) / 1.0))) for e in ents])
        ext = float(np.ptp(raw, axis=0).max()) or 1.0
        dense = [_sample(e, max(3, int(_length(e) / (ext / 300)) + 1)) for e in ents]
        found = []
        for deg in TURNS:
            for k in SCALES:
                sc = k * 0.8 * min(w, h) / ext
                pts = [_to_page(p, np.array([math.radians(deg), 0.0, 0.0, sc])) for p in dense]
                allp = np.concatenate(pts)
                lo = allp.min(0)
                tw, th = (np.ceil(allp.max(0) - lo) + 3).astype(int)
                if tw >= board.shape[1] or th >= board.shape[0] or min(tw, th) < 12:
                    continue
                tmpl = np.zeros((th, tw), np.float32)
                for p in pts:
                    cv2.polylines(tmpl, [np.round(p - lo + 1).astype(np.int32).reshape(-1, 1, 2)], False, 1.0, 1)
                res = cv2.matchTemplate(board, tmpl, cv2.TM_CCORR)
                _, top, _, loc = cv2.minMaxLoc(res)
                value = 2.0 * top / (float(tmpl.sum()) + ink_len)
                shift = np.array([loc[0] - pad + 1, loc[1] - pad + 1]) - lo
                found.append((value, np.array([math.radians(deg), shift[0], shift[1], sc])))
        found.sort(key=lambda f: -f[0])
        out: list[np.ndarray] = []
        for _, p in found:
            if all(abs(p[0] - o[0]) > 0.1 for o in out):
                out.append(p)
            if len(out) >= keep:
                break
        return out or [np.array([0.0, 0.0, 0.0, 0.8 * min(w, h) / ext])]

    # ---- how well a drawing explains the ink
    def quality(self, ents: list, pose: np.ndarray) -> float:
        if not ents or not len(self.page.points):
            return 0.0
        dense = np.concatenate([_sample(e, max(3, int(_length(e) * pose[3]) + 1)) for e in ents])
        q = _to_page(dense, pose)
        h, w = self.page.dist.shape
        d = map_coordinates(self.page.dist, [q[:, 1], q[:, 0]], order=1, mode="constant", cval=1e3)
        support = float((d <= NEAR).mean())
        explained = float((cKDTree(q).query(self.page.points)[0] <= CLOSE).mean())
        return support * explained


def _round(model: _Model, v0: np.ndarray, free: np.ndarray, free_scale: bool, start: np.ndarray) -> tuple:
    ents = model.ents(v0)
    best = None
    for st in [start, *model.starts(ents)]:
        model.template(ents, st[3])
        pose, vals = model.solve(st, v0, free, free_scale)
        r = model.residual(pose, vals, CAPS[-1])
        c = float((r * r).sum())
        if best is None or c < best[0]:
            best = (c, pose, vals)
    model.template(model.ents(best[2]), best[1][3])
    return best[1], best[2]


def _cost(model: _Model, pose: np.ndarray, vals: np.ndarray) -> float:
    r = model.residual(pose, vals, CAPS[-1])
    return float(r @ r)


def _anchored(model: _Model, v0: np.ndarray, written: np.ndarray, start: np.ndarray) -> tuple:
    """Written sizes held at what is written, the others and the scale fitted to the ink; then written
    sizes the ink contradicts are let go one at a time, while that clearly lowers the cost."""
    free = ~written
    pose, vals = _round(model, v0, free, True, start)
    released = np.zeros(len(v0), bool)
    base = _cost(model, pose, vals)
    for _ in range(len(v0)):
        best = None
        for g in np.nonzero(written & ~released)[0]:
            f = free | released
            f[g] = True
            p, v = model.solve(pose, vals, f, False, caps=CAPS[1:], max_nfev=15)
            c = _cost(model, p, v)
            if abs(v[g] / v0[g] - 1) > KEEP_NEAR and (best is None or c < best[0]):
                best = (c, p, v, g)
        if best is None or best[0] > RELEASE * base:
            break
        base, pose, vals = best[0], best[1], best[2]
        released[best[3]] = True
    return pose, vals, released


def _best_pose(model: _Model, vals: np.ndarray, start: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """The pose (turn, shift, scale all free) at which these numbers draw best on the ink, and its quality."""
    ents = model.ents(vals)
    if not ents:
        return np.array([0.0, 0.0, 0.0, 1.0]), 0.0
    starts = model.starts(ents) if start is None else [start]
    best = (np.array([0.0, 0.0, 0.0, 1.0]), -1.0)
    for st in starts:
        model.template(ents, st[3])
        pose, _ = model.solve(st, vals, free=False, free_scale=True, max_nfev=20)
        ents2 = model.ents(vals)
        qv = model.quality(ents2, pose)
        if qv > best[1]:
            best = (pose, qv)
    return best


# ------------------------------------------------------------------ millimetres again
def _written_values(dims: list, inches: bool) -> list[float]:
    out: list[float] = []
    for d in dims:
        kind = getattr(d, "kind", "")
        if getattr(d, "status", "") == "rejected" or not getattr(d, "value", 0) or d.value <= 0 or kind == "angle":
            continue  # an angle is not a length: a 45 degree chamfer must not hold some 45 mm in place
        v = float(d.value)
        for b in [v] + ([v / 2] if kind == "diameter" else [2 * v] if kind == "radius" else []):
            out.append(b / 25.4 if inches else b)
    return out


def _near(v: float, c: float) -> bool:
    return abs(v - c) <= max(0.01 * c, 0.05)


def _is_written(v: float, pool: list[float]) -> bool:
    return any(_near(v, c) for c in pool)


def _extent(ents: list) -> float:
    pts = np.concatenate([_sample(e, max(3, int(_length(e)) + 1)) for e in ents])
    return float(np.hypot(*np.ptp(pts, axis=0))) or 1.0


def fit_script(content: str, ink: np.ndarray, part: list[np.ndarray], annotation: list[np.ndarray],
               dims: list) -> FitResult:
    """`ink`: the page ink (any size); `part`, `annotation`: the traced strokes as polylines in the same
    page pixels; `dims`: the written sizes (value, kind, status, bbox in page px)."""
    started = time.time()
    script = Script(content)
    original = script.run()
    out = FitResult(original)

    def done(note: str) -> FitResult:
        out.note, out.seconds = note, time.time() - started
        return out

    if not script.literals:
        return done("no numbers to adjust")
    try:
        page = _Page(ink, part, annotation, dims)
        if not len(page.points):
            return done("no ink")
        model = _Model(script, page)
        v0 = model.v0
        pose0, q0 = _best_pose(model, v0)
        out.original_quality = out.quality = q0
        ents0 = model.ents(v0)
        model.template(ents0, pose0[3])
        hits = {inch: sum(_is_written(v, _written_values(dims, inch)) for v in v0) for inch in (False, True)}
        pool = _written_values(dims, hits[True] > hits[False])
        written = np.array([_is_written(v, pool) for v in v0])
        model.weight = np.where(written, PRIOR_WRITTEN, PRIOR)
        groups = model.groups
        if written.any():  # the written sizes fix the scale; the rest follow the ink
            pose, vals, released = _anchored(model, v0, written, pose0)
            kappa = 1.0
        else:
            pose, vals = model.solve(pose0, v0, True, False)
            released = np.zeros(len(groups), bool)
            ents_fit = model.ents(vals)
            kappa = _extent(ents_fit) / _extent(ents0) if ents_fit else 1.0
        if not model.ents(vals):
            return done("the fitted script does not draw")

        # back to millimetres (or the inches the script works in)
        measured = vals / kappa
        final = measured.copy()
        how = ["measured"] * len(groups)
        used: list[float] = []
        for i in range(len(groups)):
            at_bound = vals[i] <= 0.26 * v0[i] or vals[i] >= 3.9 * v0[i]
            if written[i] and not released[i]:
                final[i], how[i] = v0[i], "written"  # exactly as written
                used.append(v0[i])
            elif at_bound or (not written[i] and abs(measured[i] / v0[i] - 1) <= DEAD * NOISE):
                final[i], how[i] = v0[i], "kept"  # the ink does not clearly say otherwise
        free = [v for v in pool if not any(_near(v, u) for u in used)]
        for i in range(len(groups)):
            if how[i] != "measured":
                continue
            near = [c for c in free if abs(measured[i] / c - 1) <= SNAP]
            if near:
                c = min(near, key=lambda c: abs(measured[i] - c))
                final[i], how[i] = c, "written"
                free.remove(c)
        ents_final = model.ents(final)
        if not ents_final:
            return done("the measured numbers do not draw")
        start = np.array([pose[0], pose[1], pose[2], pose[3] * kappa])
        model.template(ents_final, start[3])
        pose_f, q_f = _best_pose(model, final, start)
        out.quality = q_f
        out.pose = pose_f
        out.candidate = script.run({(lit.line, lit.col): float(final[groups.index(lit.group)]) for lit in model.lits})
        if q_f < MIN_QUALITY or q_f < q0 + BETTER:
            out.quality = q0
            return done(f"not better than the original ({q_f:.2f} against {q0:.2f})")
        over = {(lit.line, lit.col): float(final[groups.index(lit.group)]) for lit in model.lits}
        out.drawing = script.run(over)
        out.fitted = True
        for i, g in enumerate(groups):
            if abs(final[i] - v0[i]) > 1e-6:
                first = next(lit for lit in model.lits if lit.group == g)
                out.changes.append(Change(f"{first.name} (line {first.line})", float(v0[i]), float(final[i]), how[i]))
        return done("")
    except BadScript as e:
        return done(f"unreadable: {e}")


def changes_text(changes: list[Change]) -> str:
    return "; ".join(f"{c.place}: {c.old:g} -> {c.new:g} ({c.how})" for c in changes) or "nothing changed"
