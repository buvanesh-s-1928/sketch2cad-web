"""Which strokes are part edges, and which are dimension / extension / leader / centre lines?

When the sheet is drawn with one pen, width and darkness cannot tell them apart; the drawing
conventions can: dimension lines end in arrowheads (or ticks / dots), carry a label beside them,
meet extension lines that run past them, and sit outside the part. Each stroke is described by
those geometric cues and a small neural network (NumPy, CPU) decides. It is trained only
on generated sheets (`tools/train_strokes.py`), never on real or evaluation drawings.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .vectorize import Prim

MODEL_PATH = Path(__file__).parent / "models" / "strokes.npz"

NAMES = [
    "len_ch", "len_size", "width_rel", "dark_rel", "is_arc", "rmse_ch", "axis_deg",
    # arrowheads / ticks / dots at the two ends (weaker end, stronger end)
    "bulge_lo", "bulge_hi", "barb_lo", "barb_hi", "tick_lo", "tick_hi", "blob_lo", "blob_hi",
    # how the ends connect
    "ends_deg_lo", "ends_deg_hi", "cross_lo", "cross_hi", "tee_lo", "tee_hi", "gap_lo", "gap_hi",
    "beyond_lo", "beyond_hi", "perp_arrow_lo", "perp_arrow_hi", "mid_junctions",
    # labels
    "label_off", "label_along", "label_parallel", "label_count",
    # position among the other strokes
    "side_min", "par_near", "par_far", "centroid_dist",
    # leaders: an end at a label, an end on a circle
    "end_label_lo", "end_label_hi", "end_circle_lo", "end_circle_hi",
    # whose label is it: the closest parallel stroke owns it
    "owns_label", "rival_off",
    # the whole straight run this piece belongs to (a dimension line broken by its own text)
    "chain_arrow_lo", "chain_arrow_hi", "chain_tick_lo", "chain_len_rel",
]


def _ink_at(ink: np.ndarray, pts: np.ndarray) -> np.ndarray:
    x = np.clip(np.round(pts[..., 0]).astype(int), 0, ink.shape[1] - 1)
    y = np.clip(np.round(pts[..., 1]).astype(int), 0, ink.shape[0] - 1)
    return ink[y, x]


def _profile(ink: np.ndarray, p0: np.ndarray, u: np.ndarray, s: np.ndarray, reach: int) -> np.ndarray:
    """Ink run length across the stroke at distances s from p0 along u (contiguous from the centre,
    tolerating a 1 px hollow so open arrowheads count)."""
    n = np.array([-u[1], u[0]])
    t = np.arange(-reach, reach + 1)
    P = p0 + s[:, None, None] * u + t[None, :, None] * n
    v = _ink_at(ink, P)
    out = np.zeros(len(s))
    for i, row in enumerate(v):
        idx = np.nonzero(row)[0] - reach
        if idx.size and np.abs(idx).min() <= max(3, reach // 3):
            out[i] = idx.max() - idx.min() + 1
    return out


def _ray_frac(ink: np.ndarray, p0: np.ndarray, ang: float, r0: float, r1: float) -> float:
    d = np.array([math.cos(ang), math.sin(ang)])
    r = np.arange(r0, r1, 1.0)
    if r.size == 0:
        return 0.0
    n = np.array([-d[1], d[0]])
    P = p0 + r[:, None, None] * d + np.array([-1.0, 0.0, 1.0])[None, :, None] * n
    return float(_ink_at(ink, P).any(axis=1).mean())


def _end_marks(ink: np.ndarray, e: np.ndarray, u: np.ndarray, ch: float, mid_w: float) -> tuple[float, ...]:
    """(bulge, barbs, tick, blob) at the end e of a stroke; u points from e into the stroke."""
    reach = max(4, int(0.6 * ch))
    s = np.arange(-0.5 * ch, 1.2 * ch, 1.0)
    prof = _profile(ink, e, u, s, reach)
    bulge = float(np.percentile(prof, 90) / max(mid_w, 1.0))
    base = math.atan2(u[1], u[0])
    barbs = ticks = 0.0
    # the vectorised end can stop short of, or overrun, the drawn tip: try a few tip positions
    for shift in (-0.4 * ch, -0.2 * ch, 0.0, 0.2 * ch):
        tip = e + shift * u
        for deg in (16, 24, 32):
            a = math.radians(deg)
            left = _ray_frac(ink, tip, base + a, 0.2 * ch, 0.8 * ch)
            right = _ray_frac(ink, tip, base - a, 0.2 * ch, 0.8 * ch)
            barbs = max(barbs, min(left, right))
    for deg in (45, 135):
        a = base + math.radians(deg)
        t1 = _ray_frac(ink, e, a, 2.0, 0.55 * ch)
        t2 = _ray_frac(ink, e, a + math.pi, 2.0, 0.55 * ch)
        ticks = max(ticks, min(t1, t2))
    r = max(2, int(0.25 * ch))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (xx**2 + yy**2) <= r * r
    blob = float(_ink_at(ink, e + np.stack([xx[disk], yy[disk]], axis=1)).mean())
    return bulge, barbs, ticks, blob


def features(prims: list[Prim], ink: np.ndarray, boxes: list, ch: float) -> np.ndarray:
    """One row per primitive. `ink` is the page ink mask, `boxes` the label boxes (x, y, w, h)."""
    n = len(prims)
    X = np.zeros((n, len(NAMES)), np.float32)
    if n == 0:
        return X
    ch = float(ch or 20.0)
    ink = ink.astype(bool)
    P1 = np.array([p.p1 if p.kind != "circle" else (p.c[0] - p.r, p.c[1]) for p in prims], float)
    P2 = np.array([p.p2 if p.kind != "circle" else (p.c[0] + p.r, p.c[1]) for p in prims], float)
    V = P2 - P1
    chord = np.hypot(*V.T)
    U = V / np.maximum(chord, 1e-9)[:, None]
    M = (P1 + P2) / 2
    L = np.array([p.length for p in prims])
    W = np.array([p.width for p in prims])
    D = np.array([p.dark for p in prims])
    pts = np.concatenate([p.support for p in prims])
    size = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]), 1.0))
    centroid = pts.mean(axis=0)
    big = L >= np.percentile(L, 60)
    ref_w = float(np.median(W[big])) or 1.0
    ref_d = float(np.median(D[big])) or 1.0
    ang = np.degrees(np.arctan2(U[:, 1], U[:, 0])) % 180
    tol = 0.6 * ch

    ends = np.zeros((n, 2, 4), np.float32)
    for i, p in enumerate(prims):
        mid_w = max(float(p.width), 1.0)
        into1 = U[i] if p.kind == "line" else _tangent(p, 0)
        into2 = -U[i] if p.kind == "line" else _tangent(p, -1)
        ends[i, 0] = _end_marks(ink, P1[i], into1, ch, mid_w)
        ends[i, 1] = _end_marks(ink, P2[i], into2, ch, mid_w)
    arrowness = np.maximum(ends[:, :, 1], np.clip((ends[:, :, 0] - 1.6) / 2.0, 0, 1)).max(axis=1)

    owner, rival = _label_owners(P1, V, chord, U, boxes, ch)
    chains = _chain_cues(P1, P2, U, chord, ends, arrowness, ch)
    circ = [(np.array(p.c), p.r) for p in prims if p.kind == "circle"]

    # distance from every stroke end to every other stroke
    E = np.stack([P1, P2], axis=1)  # n x 2 x 2
    for i, p in enumerate(prims):
        u, m = U[i], M[i]
        nrm = np.array([-u[1], u[0]])
        others = np.arange(n) != i
        per_end = []
        for k in range(2):
            e = E[i, k]
            into = u if k == 0 else -u
            d_end = np.hypot(*(E[others] - e).reshape(-1, 2).T) if others.any() else np.array([1e9])
            deg = float((d_end <= tol).sum())
            tee = cross = 0.0
            beyond = 0.0
            perp_arrow = 0.0
            gap = float(d_end.min()) if d_end.size else 1e9
            # distance from this end to every stroke body
            t = np.clip(((e - P1) * V).sum(axis=1) / np.maximum(chord**2, 1e-9), 0, 1)
            dist = np.hypot(*(e - (P1 + t[:, None] * V)).T)
            if others.any():
                gap = min(gap, float(dist[others].min()))
            crossing = others & (dist <= tol) & (np.abs(np.cos(np.radians(ang[i] - ang))) <= 0.5)
            along = ((e - P1) * U).sum(axis=1)
            inside = crossing & (along > tol) & (along < chord - tol)
            if inside.any():
                # the crossing stroke runs on past our end on both sides: an extension line
                tee = float(inside.sum())
                cross = float(np.minimum(along, chord - along)[inside].max()) / ch
            if crossing.any():
                perp_arrow = float(arrowness[crossing].max())
            # does ink continue past this end in our own direction (a tail beyond the crossing)?
            beyond = _ray_frac(ink, e, math.atan2(-into[1], -into[0]), 0.2 * ch, 1.0 * ch)
            per_end.append((deg, min(cross, 5.0), tee, min(gap / ch, 10.0), beyond, perp_arrow))
        pe = np.array(per_end)

        # strokes ending somewhere along our body (extension lines meeting a dimension line)
        q = (E[others].reshape(-1, 2)) if others.any() else np.zeros((0, 2))
        mid_j = 0.0
        if len(q):
            t = (q - P1[i]) @ u
            off = np.abs((q - P1[i]) @ nrm)
            mid_j = float(((off <= 0.5 * ch) & (t > tol) & (t < chord[i] - tol)).sum())

        # nearest label beside this stroke
        label_off, label_along, label_par, label_cnt = 10.0, 0.0, 0.0, 0.0
        for bx, by, bw, bh in boxes or []:
            c = np.array([bx + bw / 2, by + bh / 2])
            t = float((c - P1[i]) @ u) / max(chord[i], 1e-9)
            off = abs(float((c - P1[i]) @ nrm))
            half = 0.5 * (abs(nrm[0]) * bw + abs(nrm[1]) * bh)  # box half size across the stroke
            o = max(0.0, off - half) / ch
            if -0.15 <= t <= 1.15 and o < 4:
                label_cnt += 1 if o < 1.2 else 0
                if o < label_off:
                    label_off, label_along = o, min(abs(t - 0.5), 1.0)
                    long_x = bw >= bh
                    horiz = abs(u[0]) >= abs(u[1])
                    label_par = float(long_x == horiz)

        # share of the other strokes' points on the less populated side: 0 = on the outside
        s = (pts - m) @ nrm
        far = np.abs(s) > 0.8 * ch
        side_min = float(min((s[far] > 0).mean(), (s[far] < 0).mean())) if far.any() else 0.0
        # nearest parallel strokes with overlap, on either side
        par = [10.0, 10.0]
        for j in np.nonzero(others)[0]:
            if abs(math.sin(math.radians(ang[i] - ang[j]))) > 0.14:
                continue
            ta, tb = sorted(((P1[j] - P1[i]) @ u, (P2[j] - P1[i]) @ u))
            if min(tb, chord[i]) - max(ta, 0) < 0.3 * min(chord[i], chord[j]):
                continue
            off = float((M[j] - P1[i]) @ nrm)
            if abs(off) > 0.35 * ch:
                k = 0 if off > 0 else 1
                par[k] = min(par[k], abs(off) / ch)

        at_label = sorted(min((_box_dist(E[i, k], b) for b in boxes or []), default=10 * ch) / ch for k in (0, 1))
        at_circle = sorted(min((abs(float(np.hypot(*(E[i, k] - c))) - r) for c, r in circ), default=10 * ch) / ch
                           for k in (0, 1))

        e_lo, e_hi = np.minimum(ends[i, 0], ends[i, 1]), np.maximum(ends[i, 0], ends[i, 1])
        lo, hi = pe.min(axis=0), pe.max(axis=0)
        axis_dev = min(ang[i] % 90, 90 - ang[i] % 90)
        X[i] = [
            L[i] / ch, L[i] / size, W[i] / ref_w, D[i] / ref_d, float(p.kind != "line"), p.rmse / ch, axis_dev,
            e_lo[0], e_hi[0], e_lo[1], e_hi[1], e_lo[2], e_hi[2], e_lo[3], e_hi[3],
            lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3], hi[3],
            lo[4], hi[4], lo[5], hi[5], mid_j,
            label_off, label_along, label_par, label_cnt,
            side_min, min(par), max(par), float(np.hypot(*(m - centroid))) / size,
            min(at_label[0], 10), min(at_label[1], 10), min(at_circle[0], 10), min(at_circle[1], 10),
            owner[i], rival[i], *chains[i],
        ]
    return X


def _box_dist(p: np.ndarray, box) -> float:
    x, y, w, h = box
    return math.hypot(max(x - p[0], 0, p[0] - x - w), max(y - p[1], 0, p[1] - y - h))


def _label_owners(P1: np.ndarray, V: np.ndarray, chord: np.ndarray, U: np.ndarray, boxes: list,
                  ch: float) -> tuple[np.ndarray, np.ndarray]:
    """A label sits beside the one dimension line it belongs to. For each stroke: does it come
    closest of all parallel strokes to some label, and how near is the next candidate (in ch)?"""
    n = len(P1)
    owns, rival = np.zeros(n), np.full(n, 10.0)
    for bx, by, bw, bh in boxes or []:
        c = np.array([bx + bw / 2, by + bh / 2])
        along = np.abs(U[:, 0]) >= np.abs(U[:, 1]) if bw >= bh else np.abs(U[:, 1]) > np.abs(U[:, 0])
        t = ((c - P1) * U).sum(axis=1)
        off = np.abs((c[0] - P1[:, 0]) * -U[:, 1] + (c[1] - P1[:, 1]) * U[:, 0]) / ch
        # a line broken by its own text ends just short of the label
        reach = (t >= -0.6 * max(bw, bh) - ch) & (t <= chord + 0.6 * max(bw, bh) + ch)
        cand = np.nonzero(along & reach & (off < 4))[0]
        if not cand.size:
            continue
        order = cand[np.argsort(off[cand])]
        first = order[0]
        owns[order[off[order] <= off[first] + 0.3]] = 1
        for i in order:
            others = [off[j] for j in order if j != i]
            rival[i] = min(rival[i], others[0] if others else 10.0)
    return owns, rival


def _chain_cues(P1: np.ndarray, P2: np.ndarray, U: np.ndarray, chord: np.ndarray, ends: np.ndarray,
                arrowness: np.ndarray, ch: float) -> np.ndarray:
    """Join pieces that lie on one straight line (gaps up to 7 characters, enough to hold a label)
    and look for arrowheads / ticks at the two far ends of the whole run."""
    n = len(P1)
    E = np.stack([P1, P2], axis=1)
    mark = np.maximum(ends[:, :, 1], np.clip((ends[:, :, 0] - 1.6) / 2.0, 0, 1))
    adj = np.zeros((n, n), bool)
    for i in range(n):
        nrm = np.array([-U[i, 1], U[i, 0]])
        ta, tb = (P1 - P1[i]) @ U[i], (P2 - P1[i]) @ U[i]
        gap = np.maximum(np.minimum(ta, tb) - chord[i], -np.maximum(ta, tb))
        adj[i] = ((np.abs(U @ nrm) < 0.1) & (np.abs((P1 - P1[i]) @ nrm) < 0.45 * ch)
                  & (np.abs((P2 - P1[i]) @ nrm) < 0.45 * ch) & (gap < 7 * ch))
    out = np.zeros((n, 4))
    for i in range(n):
        seen = {i}
        stack = [i]
        while stack:
            a = stack.pop()
            for j in np.nonzero(adj[a])[0]:
                if j not in seen:
                    seen.add(int(j))
                    stack.append(int(j))
        g = np.array(sorted(seen))
        t = (E[g] - P1[i]) @ U[i]
        lo = np.unravel_index(np.argmin(t), t.shape)
        hi = np.unravel_index(np.argmax(t), t.shape)
        a, b = mark[g[lo[0]], lo[1]], mark[g[hi[0]], hi[1]]
        ta, tb = ends[g[lo[0]], lo[1], 2], ends[g[hi[0]], hi[1], 2]
        span = float(t[hi] - t[lo])
        out[i] = [min(a, b), max(a, b), min(ta, tb), min(span / max(chord[i], 1.0), 10.0)]
    return out


def _tangent(p: Prim, which: int) -> np.ndarray:
    """Unit direction from an arc end (0 = p1, -1 = p2) into the arc; support runs p1 -> p2."""
    sp = p.support
    k = min(6, len(sp) - 1)
    v = sp[k] - sp[0] if which == 0 else sp[-1 - k] - sp[-1]
    return v / max(float(np.hypot(*v)), 1e-9)


def relations(prims: list[Prim], ch: float) -> np.ndarray:
    """(i, j, r) rows: stroke j meets i end-to-end (r=0), forms a T with it (r=1) or continues it
    in a straight line (r=2)."""
    n = len(prims)
    ch = float(ch or 20.0)
    tol = 0.6 * ch
    if n < 2:
        return np.zeros((0, 3), np.int32)
    P1 = np.array([p.p1 for p in prims], float)
    P2 = np.array([p.p2 for p in prims], float)
    V = P2 - P1
    L = np.maximum(np.hypot(*V.T), 1e-9)
    U = V / L[:, None]
    out = []
    for i in range(n):
        nrm = np.array([-U[i, 1], U[i, 0]])
        corner = np.zeros(n, bool)
        tee = np.zeros(n, bool)
        for e in (P1[i], P2[i]):
            corner |= (np.hypot(*(P1 - e).T) <= tol) | (np.hypot(*(P2 - e).T) <= tol)
            t = np.clip(((e - P1) * U).sum(1), 0, L)  # my end on their body
            tee |= np.hypot(*(e - (P1 + t[:, None] * U)).T) <= tol
        for E in (P1, P2):  # their end on my body
            t = np.clip((E - P1[i]) @ U[i], 0, L[i])
            tee |= np.hypot(*(E - (P1[i] + t[:, None] * U[i])).T) <= tol
        ta, tb = (P1 - P1[i]) @ U[i], (P2 - P1[i]) @ U[i]
        gap = np.maximum(np.minimum(ta, tb) - L[i], -np.maximum(ta, tb))
        straight = ((np.abs(U @ nrm) < 0.1) & (np.abs((P1 - P1[i]) @ nrm) < 0.4 * ch)
                    & (np.abs((P2 - P1[i]) @ nrm) < 0.4 * ch) & (gap < 4 * ch))
        for r, hit in enumerate((corner, tee & ~corner, straight)):
            out += [(i, int(j), r) for j in np.nonzero(hit)[0] if j != i]
    return np.array(out, np.int32).reshape(-1, 3)


def context(prob: np.ndarray, rel: np.ndarray, length: np.ndarray) -> np.ndarray:
    """What the first pass said about each stroke and its neighbours (count, max, min, mean per
    relation)."""
    n = len(prob)
    C = np.full((n, 13), 0.5, np.float32)
    C[:, 0] = prob
    for r in range(3):
        sel = rel[rel[:, 2] == r]
        i, j = sel[:, 0], sel[:, 1]
        cnt = np.bincount(i, minlength=n).astype(np.float32)
        hi, lo = np.full(n, -1.0), np.full(n, 2.0)
        np.maximum.at(hi, i, prob[j])
        np.minimum.at(lo, i, prob[j])
        wsum = np.bincount(i, weights=length[j], minlength=n)
        mean = np.bincount(i, weights=prob[j] * length[j], minlength=n) / np.maximum(wsum, 1e-9)
        has = cnt > 0
        C[:, 1 + 4 * r] = cnt
        C[has, 2 + 4 * r] = hi[has]
        C[has, 3 + 4 * r] = lo[has]
        C[has, 4 + 4 * r] = mean[has]
    return C


class Net:
    """An ensemble of two-layer neural networks, stored as plain arrays (no ML library)."""

    def __init__(self, z, prefix: str):
        self.mean, self.std = z[f"{prefix}mean"], z[f"{prefix}std"]
        self.layers = [[(z[f"{prefix}W{m}_{k}"], z[f"{prefix}b{m}_{k}"]) for k in range(3)]
                       for m in range(int(z[f"{prefix}members"]))]

    def __call__(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0)
        A = np.clip((X - self.mean) / self.std, -5, 5).astype(np.float32)
        total = np.zeros(len(X))
        for layers in self.layers:
            h = A
            for W, b in layers[:-1]:
                h = np.maximum(h @ W + b, 0)
            z = (h @ layers[-1][0] + layers[-1][1]).ravel()
            total += 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        return total / len(self.layers)


class StrokeModel:
    """Two passes: each stroke on its own cues, then again knowing what its neighbours were called."""

    def __init__(self, path: Path = MODEL_PATH):
        with np.load(path, allow_pickle=False) as z:
            if list(z["names"]) != NAMES:
                raise ValueError(f"{path.name} was trained on a different feature set: retrain it")
            self.first, self.second = Net(z, "a_"), Net(z, "b_")

    def prob_annotation(self, X: np.ndarray, rel: np.ndarray, length: np.ndarray) -> np.ndarray:
        """Probability that each stroke is not a part edge."""
        if len(X) == 0:
            return np.zeros(0)
        C = context(self.first(X), rel, length)
        return self.second(np.concatenate([X, C], axis=1))


_CACHE: dict[str, StrokeModel | None] = {}


def load_model(path: Path = MODEL_PATH) -> StrokeModel | None:
    key = str(path)
    if key not in _CACHE:
        _CACHE[key] = StrokeModel(path) if path.exists() else None
    return _CACHE[key]


def annotation_mask(prims: list[Prim], ink: np.ndarray, boxes: list, ch: float,
                    threshold: float = 0.5) -> np.ndarray | None:
    """True for primitives that are annotation rather than part edges; None without a model.
    Circles are never reclassified (holes are drawn as closed loops)."""
    model = load_model()
    if model is None:
        return None
    p = model.prob_annotation(features(prims, ink, boxes, ch), relations(prims, ch),
                              np.array([q.length for q in prims]))
    return (p > threshold) & np.array([q.kind != "circle" for q in prims])
