"""Centre-line vectoriser: ink mask -> lines, arcs and circles in page pixels (y down).

Ideas from test_dev `core/geometry/centerline_vectorizer.py` (skeleton -> pixel chains -> line /
Taubin arc fits, leaf-only spur pruning), rewritten to fix two problems the audit saw: junctions
are found by crossing number (no false T-junctions on staircase pixels), and chains are split into
several primitives (Douglas-Peucker corners, then consecutive pieces with a consistent turn are
merged into arcs) instead of one primitive or a polyline per chain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from skimage.morphology import skeletonize

from .gtools import fit_circle_taubin, fit_line

_NB = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]  # (dy, dx), clockwise


@dataclass
class Prim:
    """A primitive in page pixels (y down)."""

    kind: str  # line | arc | circle
    p1: tuple[float, float] = (0.0, 0.0)  # line start / arc start point
    p2: tuple[float, float] = (0.0, 0.0)  # line end / arc end point
    c: tuple[float, float] = (0.0, 0.0)  # arc / circle centre
    r: float = 0.0
    pm: tuple[float, float] = (0.0, 0.0)  # a point on the arc between p1 and p2
    rmse: float = 0.0
    layer: str = "OUTLINE"
    flags: list[str] = field(default_factory=list)
    support: np.ndarray | None = None  # the pixels it was fitted to
    width: float = 0.0  # median stroke width (px) along the support
    dark: float = 0.0  # median darkness (255 - grey) along the support
    rim: tuple[float, float, float] | None = None  # a shallow arc flattened to a line: its circle (x, y, r)

    @property
    def length(self) -> float:
        if self.kind == "line":
            return math.dist(self.p1, self.p2)
        if self.kind == "circle":
            return 2 * math.pi * self.r
        return self.r * math.radians(self.sweep_px())

    def sweep_px(self) -> float:
        """Sweep (degrees) of an arc from p1 through pm to p2."""
        a1 = math.atan2(self.p1[1] - self.c[1], self.p1[0] - self.c[0])
        a2 = math.atan2(self.p2[1] - self.c[1], self.p2[0] - self.c[0])
        am = math.atan2(self.pm[1] - self.c[1], self.pm[0] - self.c[0])
        s = math.degrees((a2 - a1) % (2 * math.pi))
        m = math.degrees((am - a1) % (2 * math.pi))
        return s if m <= s else 360 - s


# ---------------------------------------------------------------- skeleton graph


def _crossing(sk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Crossing number (0->1 transitions around the 8-neighbourhood) and neighbour count."""
    p = np.pad(sk.astype(np.uint8), 1)
    ring = [p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx] for dy, dx in _NB]
    cn = np.zeros(sk.shape, np.int32)
    for k in range(8):
        cn += (ring[k] == 0) & (ring[(k + 1) % 8] == 1)
    cnt = sum(r.astype(np.int32) for r in ring)
    return cn * sk, cnt * sk


def trace_chains(sk: np.ndarray) -> list[tuple[np.ndarray, bool]]:
    """Ordered pixel chains (x, y) between nodes; (chain, closed)."""
    sk = sk.astype(bool)
    cn, cnt = _crossing(sk)
    node = sk & ((cn != 2) | (cnt > 3) & (cn >= 3))
    node |= sk & (cnt == 1)
    H, W = sk.shape
    visited = np.zeros_like(sk)
    chains: list[tuple[np.ndarray, bool]] = []

    def nbrs(y: int, x: int):
        for dy, dx in _NB:
            yy, xx = y + dy, x + dx
            if 0 <= yy < H and 0 <= xx < W and sk[yy, xx]:
                yield yy, xx

    def walk(y0: int, x0: int, y1: int, x1: int) -> list[tuple[int, int]]:
        path = [(y0, x0), (y1, x1)]
        if node[y1, x1]:
            return path
        visited[y1, x1] = True
        py, px, cy, cx = y0, x0, y1, x1
        while True:
            nxt = None
            best = -9.0
            for yy, xx in nbrs(cy, cx):
                if (yy, xx) == (py, px):
                    continue
                if visited[yy, xx] and not node[yy, xx]:
                    continue
                if node[yy, xx] and (yy, xx) == (y0, x0) and len(path) < 4:
                    continue
                # prefer straight continuation; nodes win ties so chains end cleanly
                score = (yy - cy) * (cy - py) + (xx - cx) * (cx - px) + (0.5 if node[yy, xx] else 0)
                if score > best:
                    best, nxt = score, (yy, xx)
            if nxt is None:
                return path
            path.append(nxt)
            if node[nxt]:
                return path
            visited[nxt] = True
            py, px, cy, cx = cy, cx, nxt[0], nxt[1]

    ys, xs = np.nonzero(node)
    for y, x in zip(ys.tolist(), xs.tolist()):
        for yy, xx in nbrs(y, x):
            if node[yy, xx]:
                # direct node-node link: keep once
                if (y, x) < (yy, xx):
                    chains.append((np.array([[x, y], [xx, yy]], float), False))
                continue
            if visited[yy, xx]:
                continue
            p = walk(y, x, yy, xx)
            closed = len(p) > 8 and p[-1] == p[0]
            chains.append((np.array([[q[1], q[0]] for q in p], float), closed))
    # pure loops (no node at all): e.g. a cleanly closed circle
    ys, xs = np.nonzero(sk & ~visited & ~node)
    for y, x in zip(ys.tolist(), xs.tolist()):
        if visited[y, x]:
            continue
        visited[y, x] = True
        nb = [q for q in nbrs(y, x) if not visited[q]]
        if not nb:
            continue
        p = walk(y, x, nb[0][0], nb[0][1])
        if len(p) > 8:
            chains.append((np.array([[q[1], q[0]] for q in p], float), True))
    return chains


def prune_spurs(sk: np.ndarray, max_len: float, rounds: int = 3) -> np.ndarray:
    """Remove short branches that end in a free endpoint (arrowheads on geometry, overshoots,
    pen hooks). Isolated short chains are left for the length filter."""
    sk = sk.copy()
    for _ in range(rounds):
        _, cnt = _crossing(sk)
        changed = False
        for chain, _closed in trace_chains(sk):
            if len(chain) >= max_len or len(chain) < 2:
                continue
            (xa, ya), (xb, yb) = chain[0].astype(int), chain[-1].astype(int)
            end_a, end_b = cnt[ya, xa] == 1, cnt[yb, xb] == 1
            if end_a != end_b:  # exactly one free end: a spur
                inner = chain[:-1] if end_a else chain[1:]
                sk[inner[:, 1].astype(int), inner[:, 0].astype(int)] = False
                changed = True
        if not changed:
            break
        sk = skeletonize(sk)
    return sk


# ---------------------------------------------------------------- fitting


def _dp(pts: np.ndarray, eps: float) -> list[int]:
    """Douglas-Peucker on an open chain: indices of kept vertices."""
    keep = [0, len(pts) - 1]
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        d = b - a
        L = np.hypot(*d)
        seg = pts[i + 1:j] - a
        dist = np.abs(seg[:, 0] * d[1] - seg[:, 1] * d[0]) / L if L > 1e-9 else np.hypot(seg[:, 0], seg[:, 1])
        k = int(np.argmax(dist))
        if dist[k] > eps:
            m = i + 1 + k
            keep.append(m)
            stack += [(i, m), (m, j)]
    return sorted(set(keep))


def _turn(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Signed turn angle (degrees) at b going a -> b -> c."""
    v1, v2 = b - a, c - b
    return math.degrees(math.atan2(v1[0] * v2[1] - v1[1] * v2[0], v1 @ v2))


def _arc_from(pts: np.ndarray, fit: tuple[float, float, float, float]) -> Prim:
    cx, cy, r, rmse = fit
    return Prim("arc", tuple(pts[0]), tuple(pts[-1]), (cx, cy), r, tuple(pts[len(pts) // 2]), rmse,
                support=pts)


def _line_from(pts: np.ndarray) -> Prim:
    c, d, _mx, rms = fit_line(pts)
    t0, t1 = (pts[0] - c) @ d, (pts[-1] - c) @ d
    return Prim("line", tuple(c + d * t0), tuple(c + d * t1), rmse=rms, support=pts)


def dp_eps(cfg: dict, size: float) -> float:
    """How far (px) a hand-drawn stroke may stray from a straight piece before the tracer cuts it there.
    It grows with the drawing, so a later fit is no stricter than this about the pen's wobble."""
    return max(cfg.get("dp_eps_px", 3.5), cfg.get("dp_eps_frac", 0.007) * size)


def fit_chain(pts: np.ndarray, closed: bool, cfg: dict, size: float) -> list[Prim]:
    """One pixel chain -> primitives."""
    if len(pts) < 3:
        return [_line_from(pts)] if len(pts) == 2 and math.dist(pts[0], pts[1]) > 3 else []
    arc_tol = cfg["arc_rmse_px"]
    if closed or math.dist(pts[0], pts[-1]) < 3:
        fit = fit_circle_taubin(pts)
        # a chain that comes back to its start is a circle only if it goes round it: a tiny loop on a
        # straight stretch (an arrow head on a leader) also fits a huge circle, of which it is a sliver
        goes_round = fit is not None and float(np.sum(np.hypot(*np.diff(pts, axis=0).T))) >= 5.2 * fit[2]
        if fit and goes_round and fit[3] <= max(arc_tol * 1.8, 0.05 * fit[2]) and fit[2] < 0.6 * size:
            cx, cy, r, rmse = fit
            return [Prim("circle", c=(cx, cy), r=r, rmse=rmse, support=pts)]
        # closed polygon: split at the point farthest from the start so DP works on two halves
        k = int(np.argmax(np.hypot(*(pts - pts[0]).T)))
        return fit_chain(pts[:k + 1], False, cfg, size) + fit_chain(pts[k:], False, cfg, size)

    idx = _dp(pts, dp_eps(cfg, size))
    segs = [pts[idx[i]:idx[i + 1] + 1] for i in range(len(idx) - 1)]
    out: list[Prim] = []
    i = 0
    while i < len(segs):
        # grow an arc over consecutive pieces turning the same way by moderate angles
        best_j, best_fit = None, None
        j = i + 1
        sign = 0
        while j < len(segs):
            t = _turn(pts[idx[j - 1]], pts[idx[j]], pts[idx[j + 1]])
            s = 1 if t > 0 else -1
            if abs(t) > 60 or (sign and s != sign):
                break
            sign = s
            union = pts[idx[i]:idx[j + 1] + 1]
            fit = fit_circle_taubin(union)
            if fit is None:
                break
            cx, cy, r, rmse = fit
            sag = r - math.sqrt(max(0.0, r * r - (math.dist(union[0], union[-1]) / 2) ** 2))
            line_rms = fit_line(union)[3]
            arc_len = float(np.sum(np.hypot(*np.diff(union, axis=0).T)))
            sweep = math.degrees(arc_len / max(r, 1e-6))
            if rmse > max(arc_tol, 0.03 * r) or r >= 0.6 * size:
                break
            if sag >= 2.5 and rmse <= 0.5 * line_rms and sweep >= 35:
                best_j, best_fit = j, fit
            j += 1  # keep growing: a short start may not qualify yet
        if best_j is not None:
            out.append(_arc_from(pts[idx[i]:idx[best_j + 1] + 1], best_fit))
            i = best_j + 1
        else:
            seg = segs[i]
            if math.dist(seg[0], seg[-1]) > 2:
                out.append(_line_from(seg))
            i += 1
    return out


def find_circles(sk: np.ndarray, size: float) -> tuple[list[Prim], np.ndarray]:
    """Circle-first: every skeleton piece proposes a circle (Taubin); proposals are clustered and
    verified against *all* skeleton pixels near the rim (>= 300 deg coverage). Verified circles
    are emitted and their pixels removed, so crossing centre lines, leaders or arrowheads that
    split a drawn circle into pieces do not turn it into a polygon."""
    import cv2

    cands = []
    for chain, _closed in trace_chains(sk):
        if len(chain) < 10:
            continue
        fit = fit_circle_taubin(chain)
        if fit is None:
            continue
        cx, cy, r, rmse = fit
        L = float(np.sum(np.hypot(*np.diff(chain, axis=0).T)))
        if 4 <= r <= 0.6 * size and rmse <= max(1.5, 0.06 * r) and math.degrees(L / r) >= 40:
            cands.append((cx, cy, r))
        # a ring that shares its chain with a centre mark or a leader does not fit as a whole: let short
        # windows of the chain propose circles as well (the rim check below still wants 300 degrees of ink)
        if len(chain) >= 24:
            for s0 in range(0, len(chain) - 23, 6):
                w = chain[s0:s0 + 30]
                f2 = fit_circle_taubin(w)
                if f2 is None:
                    continue
                cx2, cy2, r2, rm2 = f2
                L2 = float(np.sum(np.hypot(*np.diff(w, axis=0).T)))
                if 4 <= r2 <= 0.6 * size and rm2 <= max(1.0, 0.05 * r2) and math.degrees(L2 / r2) >= 35:
                    cands.append((cx2, cy2, r2))
    ys, xs = np.nonzero(sk)
    P = np.c_[xs, ys].astype(float)
    out: list[Prim] = []
    taken = np.zeros(len(P), bool)
    # smallest first: a circle's search band grows with its radius, so a large rim checked first would
    # claim the holes lying near it. A small circle still needs its own near-complete ring of pixels.
    cands.sort(key=lambda t: t[2])
    done: list[tuple[float, float, float]] = []
    for cx, cy, r in cands:
        if any(math.dist((cx, cy), (a, b)) < max(3, 0.12 * r) and abs(r - rr) < max(3, 0.12 * r) for a, b, rr in done):
            continue
        band = max(2.5, 0.08 * r)
        for _ in range(2):  # refit on all rim pixels
            d = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r)
            near = (d <= band) & ~taken
            if near.sum() < 12:
                break
            fit = fit_circle_taubin(P[near])
            if fit is None:
                break
            cx, cy, r, rmse = fit
        d = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r)
        near = (d <= band) & ~taken
        if near.sum() < 12:
            continue
        ang = np.degrees(np.arctan2(P[near, 1] - cy, P[near, 0] - cx)) % 360
        cover = np.unique((ang // 6).astype(int)).size * 6
        if cover < 300:
            continue
        done.append((cx, cy, r))
        taken |= near
        out.append(Prim("circle", c=(cx, cy), r=r, rmse=float(np.sqrt(np.mean(d[near] ** 2))),
                        support=P[near]))
    sk2 = sk.copy()
    if out:
        kill = np.zeros_like(sk2, np.uint8)
        for p in out:
            cv2.circle(kill, (int(round(p.c[0])), int(round(p.c[1]))), int(round(p.r)), 1,
                       int(max(3, 2 * max(2.5, 0.08 * p.r) + 1)))
        sk2 = sk2 & (kill == 0)
    return out, sk2


def vectorize(mask: np.ndarray, cfg: dict, char_height: float = 0.0,
              gray: np.ndarray | None = None) -> tuple[list[Prim], np.ndarray]:
    """Geometry mask -> primitives (page px, y down) and the pruned skeleton. Each primitive also
    carries its stroke width and darkness (used to tell outline from thin dimension lines)."""
    vcfg = cfg["vectorize"]
    sk = skeletonize(mask)
    spur = max(vcfg["spur_px"], 0.9 * char_height)
    sk = prune_spurs(sk, spur)
    ys, xs = np.nonzero(mask)
    size = float(max(xs.max() - xs.min(), ys.max() - ys.min())) if len(xs) else 1.0
    prims, sk = find_circles(sk, size)
    for chain, closed in trace_chains(sk):
        if len(chain) < vcfg["min_chain_px"] and not closed:
            continue
        prims += fit_chain(chain, closed, vcfg, size)
    import cv2

    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    for p in prims:
        sp = p.support.astype(int)
        p.width = float(2 * np.median(dt[sp[:, 1], sp[:, 0]]))
        if gray is not None:
            p.dark = float(255 - np.median(gray[sp[:, 1], sp[:, 0]]))
    return prims, sk
