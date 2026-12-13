"""Take whole dimension sets out of the part.

Drafting practice (ISO 129) draws a linear dimension as one set: the written value, a dimension line
beside it, and two extension lines at right angles that lead from the ends of that line to the
feature measured. A diameter or radius has a leader from the value to the circle or arc.

Line width and darkness cannot separate these from part edges when a drawing was made with one pen.
Their arrangement can:

* the dimension line runs beside its value and ends on two lines at right angles to it, both
  leading the same way;
* taking the set away leaves no other stroke hanging: wherever it touched the part, the outline
  carries on. Taking real part edges away would leave an end hanging, so such a set is refused.

Strokes come from the tracer, which already cuts them at every junction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .strokes import _ray_frac
from .vectorize import Prim

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 (page px)


@dataclass
class _Set:
    line: set[int]  # the dimension line (or the leader) and its arrowheads
    other: set[int]  # extension lines
    ends: tuple[tuple[int, int], ...] = ()  # (junction, first stroke) of each extension line


class _Strokes:
    """The traced strokes as a graph: ends that meet share a node."""

    def __init__(self, prims: list[Prim], ch: float):
        self.prims, self.ch = prims, ch
        self.tol = max(4.0, 0.35 * ch)
        ends = [(i, k, np.array(q, float)) for i, p in enumerate(prims) if p.kind != "circle"
                for k, q in enumerate((p.p1, p.p2))]
        parent = list(range(len(ends)))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        P = np.array([e[2] for e in ends]) if ends else np.zeros((0, 2))
        for a in range(len(ends)):
            near = np.nonzero(np.hypot(*(P[a + 1:] - P[a]).T) <= self.tol)[0] + a + 1
            for b in near:
                if ends[a][0] != ends[b][0]:
                    parent[find(a)] = find(int(b))
        # An arrowhead breaks into a knot of strokes shorter than a character, which would put the
        # end of a dimension line and its extension line on different junctions. Such a knot is one
        # junction; its strokes lie inside it and are listed apart.
        members_of: dict[int, list[int]] = {}
        for a in range(len(ends)):
            members_of.setdefault(find(a), []).append(a)
        short = sorted((prims[ends[a][0]].length, a) for a in range(len(ends) - 1)
                       if ends[a][0] == ends[a + 1][0] and prims[ends[a][0]].length < 0.9 * ch)
        for _length, a in short:
            ra, rb = find(a), find(a + 1)
            if ra == rb:
                continue
            pts = P[members_of[ra] + members_of[rb]]
            if np.ptp(pts, axis=0).max() <= 1.4 * ch:
                parent[ra] = rb
                members_of[rb] += members_of.pop(ra)
        index: dict[int, int] = {}
        self.at: dict[int, list[int]] = {}  # stroke -> [node of p1, node of p2]
        members: list[list[np.ndarray]] = []
        self.inc: list[list[int]] = []  # node -> strokes ending there
        for a, (i, _k, q) in enumerate(ends):
            root = find(a)
            if root not in index:
                index[root] = len(members)
                members.append([])
                self.inc.append([])
            n = index[root]
            members[n].append(q)
            self.inc[n].append(i)
            self.at.setdefault(i, []).append(n)
        self.pos = np.array([np.mean(m, axis=0) for m in members]) if members else np.zeros((0, 2))
        self.inside: list[list[int]] = [[] for _ in members]  # node -> short strokes lying within it
        for i, (a, b) in self.at.items():
            if a == b and prims[i].length < 1.4 * ch:
                self.inside[a].append(i)
                self.inc[a] = [j for j in self.inc[a] if j != i]
        # strokes running through a node without ending there (a crossing the tracer did not cut)
        self.through: list[list[int]] = [[] for _ in members]
        for i, p in enumerate(prims):
            if p.kind != "line" or p.length < 2 * self.tol:
                continue
            a, b = np.array(p.p1, float), np.array(p.p2, float)
            u = (b - a) / p.length
            v = self.pos - a
            t = v @ u
            off = np.abs(v[:, 0] * u[1] - v[:, 1] * u[0])
            for n in np.nonzero((off <= 0.6 * self.tol) & (t > self.tol) & (t < p.length - self.tol))[0]:
                if i not in self.inc[n]:
                    self.through[n].append(i)
        self.near: list[np.ndarray] = [np.nonzero(np.hypot(*(self.pos - q).T) <= 0.9 * ch)[0] for q in self.pos]
        self._reach: dict[tuple[int, int], float] = {}
        # every end of every line long enough to carry a straight run across a break
        long_ = [(i, m) for i, p in enumerate(prims) if p.kind == "line" and p.length >= 0.8 * ch
                 for m in self.at[i]]
        self.gap_ends = np.array(long_, int).reshape(-1, 2)
        self.gap_pos = self.pos[self.gap_ends[:, 1]] if len(long_) else np.zeros((0, 2))
        self.gap_head = np.array([self.heading(i, m) for i, m in long_]).reshape(-1, 2)

    def stub(self, i: int) -> bool:
        """A short stroke with a loose end: an arrow barb, an overshoot, a crumb."""
        p = self.prims[i]
        if p.kind == "circle" or p.length >= 0.9 * self.ch:
            return False
        return any(len(self.inc[n]) + len(self.through[n]) <= 1 for n in self.at[i])

    def other_node(self, i: int, n: int) -> int:
        a, b = self.at[i]
        return b if a == n else a

    def heading(self, i: int, n: int) -> np.ndarray:
        """Unit vector from node n along stroke i towards its other end."""
        p = self.prims[i]
        a, b = np.array(p.p1, float), np.array(p.p2, float)
        v = b - a if self.at[i][0] == n else a - b
        return v / max(float(np.hypot(*v)), 1e-9)

    def straight_on(self, n: int, d: np.ndarray, skip: set[int]) -> int | None:
        """The line leaving node n that carries on most nearly in direction d. A short hand-drawn
        piece has an unreliable angle, so it counts while its far end stays near the line."""
        best, score = None, 1e9
        for i in self.inc[n]:
            if i in skip or self.prims[i].kind != "line":
                continue
            m = self.other_node(i, n)
            v = self.pos[m] - self.pos[n]
            along = float(v @ d)
            aside = abs(float(v[0] * d[1] - v[1] * d[0]))
            if m == n or along <= 0 or aside > max(0.4 * self.ch, 0.27 * along) or aside > along:
                continue
            if aside / along < score:
                best, score = i, aside / along
        return best

    def across_gap(self, n: int, d: np.ndarray, labels: list[Box], skip: set[int]) -> tuple[int, int] | None:
        """A line continuing past a break: a small one, or one filled by a written value (the
        dimension line broken for its own text). Returns (stroke, its nearer node)."""
        if not len(self.gap_ends):
            return None
        here = self.pos[n]
        v = self.gap_pos - here
        along = v @ d
        ok = ((self.gap_ends[:, 1] != n) & (along > 0) & (np.abs(v[:, 0] * d[1] - v[:, 1] * d[0]) <= 0.4 * self.ch)
              & (self.gap_head @ d >= math.cos(math.radians(12))))
        for k in sorted(np.nonzero(ok)[0], key=lambda k: along[k]):
            i, m = int(self.gap_ends[k, 0]), int(self.gap_ends[k, 1])
            if i in skip:
                continue
            mid = here + v[k] / 2
            if along[k] <= 0.8 * self.ch or any(
                    x0 - self.ch <= mid[0] <= x1 + self.ch and y0 - self.ch <= mid[1] <= y1 + self.ch
                    and along[k] <= max(x1 - x0, y1 - y0) + 1.5 * self.ch for x0, y0, x1, y1 in labels):
                return i, m
        return None

    def straight_path(self, seed: int, labels: list[Box]) -> tuple[list[int], list[int]]:
        """The longest straight run through `seed`: (strokes, nodes passed)."""
        strokes, nodes = [seed], list(self.at[seed])
        used = {seed}
        for start, other in (self.at[seed], self.at[seed][::-1]):
            n = start
            d = self.pos[start] - self.pos[other]
            d = d / max(float(np.hypot(*d)), 1e-9)
            while True:
                i = self.straight_on(n, d, used)
                if i is None:
                    jump = self.across_gap(n, d, labels, used)
                    if jump is None:
                        break
                    i, n = jump
                    nodes.append(n)
                used.add(i)
                strokes.append(i)
                n = self.other_node(i, n)
                nodes.append(n)
        return strokes, nodes

    def reach(self, i: int, n: int) -> float:
        """How far the straight line starting with stroke i at node n goes."""
        if (i, n) not in self._reach:
            d = self.heading(i, n)
            used = {i}
            m = self.other_node(i, n)
            while True:
                j = self.straight_on(m, d, used)
                if j is None:
                    break
                used.add(j)
                m = self.other_node(j, m)
            self._reach[i, n] = float(np.hypot(*(self.pos[m] - self.pos[n])))
        return self._reach[i, n]

    def extensions(self, n: int, u: np.ndarray, path: set[int]) -> dict[int, tuple[float, int]]:
        """Lines leaving node n across direction u: side (+1 / -1) -> (how far, first stroke)."""
        normal = np.array([-u[1], u[0]])
        out: dict[int, tuple[float, int]] = {}
        for i in self.inc[n]:
            if i in path or self.prims[i].kind != "line":
                continue
            h = self.heading(i, n)
            if abs(float(h @ u)) > 0.34:
                continue
            side = 1 if float(h @ normal) > 0 else -1
            far = self.reach(i, n)
            if far > out.get(side, (0.0, -1))[0]:
                out[side] = (far, i)
        for i in self.through[n]:
            if i in path:
                continue
            p = self.prims[i]
            h = (np.array(p.p2, float) - p.p1) / max(p.length, 1e-9)
            if abs(float(h @ u)) <= 0.34:  # runs on to both sides: not an end of this dimension
                for side in (1, -1):
                    out[side] = (max(out.get(side, (0.0, -1))[0], self.ch * 9), i)
        return out

    def walk_extension(self, first: int, n: int, lines: set[int]) -> list[int]:
        """Follow an extension line from the dimension line back to what it measures: stop where a
        stroke that is not a dimension line joins at an angle."""
        d = self.heading(first, n)
        walked = [first]
        m = self.other_node(first, n)
        while True:
            for j in self.inc[m] + self.through[m]:
                if j in walked or j in lines or self.stub(j) or self.prims[j].kind == "circle":
                    continue
                h = self.heading(j, m) if j in self.inc[m] else None
                if h is None or abs(float(h @ d)) < math.cos(math.radians(30)):
                    return walked
            j = self.straight_on(m, d, set(walked))
            if j is None:
                return walked
            walked.append(j)
            m = self.other_node(j, m)

    def leaves_loose_end(self, gone: set[int], mine: set[int]) -> bool:
        """Would removing `gone` leave a stroke hanging where it met `mine`? A piece whose far end
        was already loose (an arrow barb, a crumb) does not count. A hand-drawn corner often has its
        two edges stop a little apart, so strokes ending within a character height count together."""
        for n in {m for i in mine for m in self.at.get(i, [])}:
            close = self.near[n]
            if any(i not in gone for m in close for i in self.through[m]):
                continue
            left = [(i, int(m)) for m in close for i in self.inc[m] if i not in gone]
            if len(left) != 1:
                continue
            i, m = left[0]
            far = self.other_node(i, m)
            if len(self.inc[far]) + 2 * len(self.through[far]) >= 2:
                return True
        return False


def _sides(ink: np.ndarray, p0: np.ndarray, u: np.ndarray, s: np.ndarray, reach: int):
    """At each distance s along u from p0: how far the ink reaches on either side of the line."""
    n = np.array([-u[1], u[0]])
    t = np.arange(-reach, reach + 1)
    P = p0 + s[:, None, None] * u + t[None, :, None] * n
    x = np.clip(np.round(P[..., 0]).astype(int), 0, ink.shape[1] - 1)
    y = np.clip(np.round(P[..., 1]).astype(int), 0, ink.shape[0] - 1)
    hi, lo = np.full(len(s), np.nan), np.full(len(s), np.nan)
    for i, row in enumerate(ink[y, x]):
        idx = np.nonzero(row)[0] - reach
        if idx.size and np.abs(idx).min() <= 4:
            hi[i], lo[i] = idx.max(), -idx.min()
    return hi, lo


def _arrowhead(ink: np.ndarray, e: np.ndarray, u: np.ndarray, ch: float) -> bool:
    """The ink widens on both sides of the line just behind the end e (u points along the line)."""
    reach = max(5, int(round(0.55 * ch)))
    mid_hi, mid_lo = _sides(ink, e, u, np.arange(1.2 * ch, 2.2 * ch, 1.0), reach)
    if np.isnan(mid_hi).all():
        return False
    hi, lo = _sides(ink, e, u, np.arange(0.22 * ch, 0.8 * ch, 1.0), reach)
    gain = np.sort(np.nan_to_num(np.fmin(hi - np.nanmedian(mid_hi), lo - np.nanmedian(mid_lo))))[::-1]
    return bool(gain.size and gain[min(1, gain.size - 1)] > 0.08 * ch)


def _ends_a_dimension(ink: np.ndarray, e: np.ndarray, u: np.ndarray, ch: float) -> bool:
    """Is e where a dimension line stops? Its extension line runs a little past it (so there is ink
    on both sides across the line), or it carries an arrowhead. A corner of a part has neither."""
    across = math.atan2(u[1], u[0]) + math.pi / 2
    for shift in (-0.2, -0.1, 0.0, 0.1, 0.2):
        q = e + shift * ch * u
        if min(_ray_frac(ink, q, across, 2.0, 0.35 * ch),
               _ray_frac(ink, q, across + math.pi, 2.0, 0.35 * ch)) >= 0.8:
            return True
    return _arrowhead(ink, e, u, ch) or _arrowhead(ink, e, -u, ch)


def _known_offset(box: Box, segments: np.ndarray, ch: float, along: np.ndarray | None = None) -> float | None:
    """How far from this value the nearest line already known to be annotation (drawn thinner or
    fainter) passes, or None. Such a line is the value's own dimension line, unless the line being
    considered is nearer. `segments`: n x 4 (x1, y1, x2, y2); broken and dashed pieces on one line
    count together; `along`: only lines running this way."""
    if not len(segments):
        return None
    x0, y0, x1, y1 = box
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    # only pieces in the value's neighbourhood can be part of a line beside it
    reach = max(x1 - x0, y1 - y0) + 8 * ch
    close = np.minimum(np.hypot(*(segments[:, :2] - c).T), np.hypot(*(segments[:, 2:] - c).T)) <= reach
    close |= np.hypot(*((segments[:, :2] + segments[:, 2:]) / 2 - c).T) <= reach
    segments = segments[close]
    a, b = segments[:, :2], segments[:, 2:]
    v = b - a
    length = np.hypot(*v.T)
    unit = v / np.maximum(length, 1e-9)[:, None]
    same_way = math.cos(math.radians(8))
    best = None
    for i in np.nonzero(length >= 4)[0]:
        u = unit[i]
        if along is not None and abs(float(u @ along)) < same_way:
            continue
        n = np.array([-u[1], u[0]])
        across = (abs(n[0]) * (x1 - x0) + abs(n[1]) * (y1 - y0)) / 2
        offset = abs(float((c - a[i]) @ n))
        if offset > across + 1.5 * ch or (best is not None and offset >= best):
            continue
        same = ((np.abs(unit @ u) >= same_way) & (np.abs((a - a[i]) @ n) <= 0.6 * ch)
                & (np.abs((b - a[i]) @ n) <= 0.6 * ch))
        t = np.concatenate([(a[same] - c) @ u, (b[same] - c) @ u])
        if length[same].sum() >= 2 * ch and t.min() <= ch and t.max() >= -ch:
            best = offset
    return best


def _wrong_side(box: Box, rel: np.ndarray, u: np.ndarray) -> bool:
    """Is a value written along a line on the side drafting does not use? A value running with its
    dimension line is written above it, or to the left of a vertical one (ISO 129), so a line on
    that side of the value more likely belongs to a neighbouring value. `rel`: from the line to the
    value's centre."""
    x0, y0, x1, y1 = box
    n = np.array([-u[1], u[0]])
    along = abs(u[0]) * (x1 - x0) + abs(u[1]) * (y1 - y0)
    across = abs(n[0]) * (x1 - x0) + abs(n[1]) * (y1 - y0)
    if along < 1.3 * across:  # upright text beside a line may stand on either side
        return False
    up = n if (n[1] < -0.2 or (abs(n[1]) <= 0.2 and n[0] < 0)) else -n
    return float(rel @ up) < -0.3 * across


def _free_run(g: _Strokes, strokes: list[int], nodes: list[int], origin: np.ndarray, u: np.ndarray,
              lo: float, hi: float, cloud: cKDTree, owner: np.ndarray) -> bool:
    """Is this straight run a dimension line drawn across the part with nothing at its ends? Narrow
    features are dimensioned with the arrows outside, on the edges, and the line carried on past them
    as tails. Such a line has no extension lines to recognise it by, but it is free at both ends (a
    part edge always meets another) and yet crosses strokes of the part in between."""
    ch = g.ch
    if hi - lo < 2.5 * ch:
        return False
    mine = set(strokes)
    t = (g.pos[nodes] - origin) @ u
    for n in (nodes[int(np.argmin(t))], nodes[int(np.argmax(t))]):
        if any(j not in mine and not g.stub(j) for j in g.inc[n]) or any(j not in mine for j in g.through[n]):
            return False
    along = np.arange(lo + 0.8 * ch, hi - 0.8 * ch, 2.0)
    if not len(along):
        return False
    hits = {int(owner[k]) for near in cloud.query_ball_point(origin + along[:, None] * u, 4.0) for k in near}
    return any(j not in mine and not g.stub(j) and g.prims[j].length >= ch for j in hits)


def _linear_sets(g: _Strokes, labels: list[Box], all_boxes: list[Box], ink: np.ndarray,
                 segments: np.ndarray | None = None, free_ok: frozenset[Box] = frozenset()) -> list[list[_Set]]:
    """For each value, the lines near it that are arranged as its dimension line, best first.
    `free_ok`: the values (plain lengths) whose dimension line may be one with free ends, drawn
    across a narrow feature."""
    ch = g.ch
    paths: dict[frozenset[int], tuple[list[int], list[int]]] = {}
    covered: set[int] = set()
    for i in sorted(range(len(g.prims)), key=lambda i: -g.prims[i].length):
        p = g.prims[i]
        if p.kind == "line" and p.length >= ch and i not in covered:
            strokes, nodes = g.straight_path(i, all_boxes)
            covered.update(strokes)
            paths.setdefault(frozenset(strokes), (strokes, nodes))
    have = [i for i, p in enumerate(g.prims) if p.support is not None and len(p.support)]
    cloud = cKDTree(np.concatenate([g.prims[i].support for i in have])) if have else None
    owner = np.concatenate([np.full(len(g.prims[i].support), i) for i in have]) if have else None
    runs = []
    for strokes, nodes in paths.values():
        long_ = max(strokes, key=lambda i: g.prims[i].length)
        u = (np.array(g.prims[long_].p2, float) - g.prims[long_].p1) / max(g.prims[long_].length, 1e-9)
        normal = np.array([-u[1], u[0]])
        pts = g.pos[nodes]
        base = pts[int(np.argmin(pts @ u))]
        origin = base + normal * float(np.median((pts - base) @ normal))  # the run's own line
        t = (pts - origin) @ u
        free = cloud is not None and _free_run(g, strokes, nodes, origin, u, float(t.min()), float(t.max()),
                                               cloud, owner)
        runs.append((strokes, u, normal, origin, float(t.min()), float(t.max()), free))
    out = []
    for box in labels:
        x0, y0, x1, y1 = box
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        found, loose = [], []  # `loose`: free-ended runs, tried only after the sets with extension lines
        for strokes, u, normal, origin, lo, hi, free in runs:
            across = (abs(normal[0]) * (x1 - x0) + abs(normal[1]) * (y1 - y0)) / 2
            offset = abs(float((c - origin) @ normal))
            t_label = float((c - origin) @ u)
            if offset > across + 1.5 * ch or not lo - ch <= t_label <= hi + ch:
                continue
            if segments is not None:
                known = _known_offset(box, segments, ch, u)
                if known is not None and known <= offset + 0.3 * ch:
                    continue  # the value already has a line of its own, no farther than this one
            if free and box in free_ok:
                loose.append((offset + _wrong_side(box, c - origin, u) * ch, hi - lo, _Set(set(strokes), set(), ())))
            rel = g.pos - origin
            # a hand-drawn extension line often starts a little off the dimension line it serves
            near = np.nonzero((np.abs(rel @ normal) <= 0.9 * ch) & (rel @ u >= lo - 1.5 * ch)
                              & (rel @ u <= hi + 1.5 * ch))[0]
            ends: dict[int, list[tuple[float, int, int]]] = {1: [], -1: []}  # side -> (t, node, stroke)
            for n in (int(v) for v in near):
                t = float(rel[n] @ u)
                terminal = min(abs(t - lo), abs(t - hi)) <= 1.5 * ch  # the line does not run on
                ext = g.extensions(n, u, set(strokes))
                for side, (far, i) in ext.items():
                    if (far >= 0.8 * ch and (terminal or ext.get(-side, (0.0, -1))[0] < 0.8 * ch)
                            and _ends_a_dimension(ink, g.pos[n], u, ch)):
                        ends[side].append((t, n, i))
            for side in (1, -1):
                left = [e for e in ends[side] if e[0] < t_label - 0.3 * ch]
                right = [e for e in ends[side] if e[0] > t_label + 0.3 * ch]
                if not left or not right:
                    continue
                a, b = max(left), min(right)
                if b[0] - a[0] < 1.5 * ch:
                    continue
                line = set()
                for i in strokes:
                    ts = [float((g.pos[n] - origin) @ u) for n in g.at[i]]
                    inside = min(ts) >= a[0] - g.tol and max(ts) <= b[0] + g.tol
                    tail = g.prims[i].length <= 2 * ch and (abs(max(ts) - a[0]) <= g.tol
                                                            or abs(min(ts) - b[0]) <= g.tol)
                    if inside or tail:  # a tail: the stub of an arrow drawn outside a short dimension
                        line.add(i)
                if not line:
                    continue
                # arrowheads: short strokes lying wholly around an end of the dimension line
                heads = set()
                for e in (a, b):
                    around = np.nonzero(np.hypot(*(g.pos - g.pos[e[1]]).T) <= 1.3 * ch)[0]
                    ring = {int(m) for m in around}
                    heads |= {i for m in ring for i in g.inc[m]
                              if i not in line and i != e[2] and g.prims[i].length < 1.6 * ch
                              and all(q in ring for q in g.at[i])
                              and all(abs(float((g.pos[q] - origin) @ normal)) <= 0.7 * ch for q in g.at[i])}
                found.append((offset + _wrong_side(box, c - origin, u) * ch, b[0] - a[0],
                              _Set(line | heads, set(), ((a[1], a[2]), (b[1], b[2])))))
        found.sort(key=lambda f: (f[0], f[1]))
        loose.sort(key=lambda f: (f[0], f[1]))
        if found or loose:
            out.append([f[2] for f in found[:4]] + [f[2] for f in loose[:2]])
    return out


Curve = tuple[np.ndarray, float, cKDTree, int]  # centre, radius, the pixels of the stroke that carries it, its index


def _curves(prims: list[Prim]) -> list[Curve]:
    """The round edges a leader can end on: circles, arcs, and the shallow arcs that were flattened
    to lines (`Prim.rim` remembers their circle)."""
    out = []
    for i, p in enumerate(prims):
        if p.support is None or not len(p.support):
            continue
        if p.kind in ("circle", "arc"):
            out.append((np.array(p.c, float), float(p.r), cKDTree(p.support), i))
        elif p.kind == "line" and p.rim is not None:
            out.append((np.array(p.rim[:2], float), float(p.rim[2]), cKDTree(p.support), i))
    return out


def _lands(a: np.ndarray, b: np.ndarray, curves: list[Curve], ch: float, skip: list[int] = ()) -> float | None:
    """How far along the segment a -> b it first meets a round edge: where it crosses the rim, or
    stops at it (an arrow tip rests on the edge), or None. The meeting point must lie on the stroke
    that carries the curve, not merely on its circle."""
    length = float(np.hypot(*(b - a)))
    if length < 1e-6:
        return None
    u = (b - a) / length
    best = None
    for c, r, tree, owner in curves:
        if owner in skip:
            continue
        f = a - c
        half = float(f @ u)
        disc = half * half - (float(f @ f) - r * r)
        ts = [-half - math.sqrt(disc), -half + math.sqrt(disc)] if disc >= 0 else []
        if abs(math.dist(b, c) - r) <= 0.8 * ch:
            ts.append(length)
        for t in ts:
            if 0.5 * ch <= t <= length + 0.8 * ch and tree.query(a + u * t)[0] <= 0.8 * ch:
                best = t if best is None else min(best, t)
    return best


def _leader(g: _Strokes, box: Box, curves: list[Curve], ink: np.ndarray, max_pieces: int = 6) -> list[_Set]:
    """The strokes from a diameter / radius value to the round edge it measures, as candidates, most
    complete first.

    A leader starts in free air beside its value, may bend once there (a short landing for the text),
    and runs straight to the edge, where an arrow rests. Drafting then carries a radius line on
    through the edge to the centre (and a diameter line to the far side), across whatever the tracer
    cut it into: those pieces belong to the leader too, but only when the run ends where drafting
    ends it, so a part edge that happens to continue the line is not taken.

    The edge may be one the tracer drew as straight lines (a large radius): there a leader that
    starts free beside the value and ends against the side of other strokes, or on an arrow head,
    ends at the edge."""
    ch = g.ch
    x0, y0, x1, y1 = box
    have = [i for i, p in enumerate(g.prims) if p.support is not None and len(p.support)]
    if not have:
        return []
    cloud = cKDTree(np.concatenate([g.prims[i].support for i in have]))
    owner = np.concatenate([np.full(len(g.prims[i].support), i) for i in have])

    def arrow_on_part(m: int, n: int, chain: list[int]) -> bool:
        """An arrow head on the end of the chain, resting on a stroke that is not the chain's."""
        tip, back = g.pos[n], g.pos[m] - g.pos[n]
        back = back / max(float(np.hypot(*back)), 1e-9)
        touched = {int(owner[k]) for k in cloud.query_ball_point(tip, 0.8 * ch)}
        return (any(i not in chain and g.prims[i].length >= ch for i in touched)
                and _arrowhead(ink, tip, back, ch))

    def meets_part(m: int, n: int, chain: list[int]) -> bool:
        """The chain, a stroke or more long, ends on the side of other strokes that run across it."""
        if sum(g.prims[i].length for i in chain) < 1.5 * ch:
            return False
        d = g.pos[n] - g.pos[m]
        d = d / max(float(np.hypot(*d)), 1e-9)
        edge = [j for j in g.inc[n] if j not in chain and not g.stub(j)]
        across = [j for j in edge if abs(float(g.heading(j, n) @ d)) <= math.cos(math.radians(25))]
        return bool(across) and (len(edge) >= 2 or bool(g.through[n]))

    def lands(m: int, n: int, chain: list[int]) -> bool:
        return (_lands(g.pos[m], g.pos[n], curves, ch, chain) is not None or arrow_on_part(m, n, chain)
                or meets_part(m, n, chain))

    def near_label(n: int) -> bool:
        x, y = g.pos[n]
        return math.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1)) <= 1.2 * ch

    def free(n: int) -> bool:
        return len(g.inc[n]) + len(g.through[n]) == 1

    def straightish(i: int) -> bool:
        """A line, or a hand-drawn one the tracer fitted with a shallow arc."""
        p = g.prims[i]
        return p.kind == "line" or (p.kind == "arc" and p.sweep_px() <= 30)

    def length(chain: list[int]) -> float:
        return sum(g.prims[i].length for i in chain)

    def bends(chain: list[int], first: int) -> int:
        """How many times the chain turns sharply (a leader may turn once, at its landing)."""
        node = first
        heads = []
        for i in chain:
            heads.append(g.heading(i, node))
            node = g.other_node(i, node)
        return sum(1 for h, k in zip(heads, heads[1:]) if float(h @ k) < math.cos(math.radians(35)))

    def landing(i: int) -> bool:
        """The piece beside the value: straight, or the short curl a hand gives the text's landing."""
        return straightish(i) or (g.prims[i].kind == "arc" and g.prims[i].length <= 3 * ch)

    queue = [(g.other_node(i, n), [i], n) for n in range(len(g.pos)) if near_label(n) and free(n)
             for i in g.inc[n] if landing(i)]
    seen: set[tuple[int, int]] = set()  # (where the chain started, where it is)
    landed = []  # (turns, -longest straight stretch, chain, node before the end, end node)
    while queue:
        queue.sort(key=lambda t: length(t[1]))
        n, chain, first = queue.pop(0)
        i = chain[-1]
        m = g.other_node(i, n)
        if lands(m, n, chain) and not near_label(n):
            landed.append((bends(chain, first), -max(g.prims[j].length for j in chain), chain, m, n))
            continue
        if (first, n) in seen or len(chain) >= max_pieces:
            continue
        seen.add((first, n))
        d = g.heading(i, m)  # unit vector from m to n
        for j in g.inc[n]:
            if j in chain or not straightish(j):
                continue
            carries_on = float(g.heading(j, n) @ d)  # 1 = straight on
            if carries_on >= math.cos(math.radians(35)) or (len(chain) == 1 and g.prims[i].length <= 3 * ch):
                queue.append((g.other_node(j, n), chain + [j], first))
    if not landed:
        return []
    # the straightest way to the edge; a stray stub beside the value that happens to touch the line
    # would otherwise win by being shorter
    _turns, _long, chain, m, n = min(landed, key=lambda t: t[:2])
    return _with_extension(g, chain, m, n, curves, ch)


def _with_extension(g: _Strokes, chain: list[int], m: int, n: int, curves: list[Curve],
                    ch: float) -> list[_Set]:
    """The leader that lands at the end of `chain`, and, first, the same with the straight run that
    carries on beyond the edge when that run ends as a dimension line does."""
    base = _Set(set(chain), set())
    d = g.heading(chain[-1], m)
    used = set(chain)
    more, node = [], n
    while (j := g.straight_on(node, d, used)) is not None:
        used.add(j)
        more.append(j)
        node = g.other_node(j, node)
    if not more:
        return [base]
    end = g.pos[node]
    if len(g.inc[node]) + len(g.through[node]) <= 1:  # the run stops in free air
        return [_Set(base.line | set(more), set()), base]
    normal = np.array([-d[1], d[0]])
    for c, r, _tree, _owner in curves:
        near = max(0.12 * r, 0.6 * ch)
        through = abs(float((c - g.pos[n]) @ normal)) <= near  # the run is aimed at the centre
        if through and (math.dist(end, c) <= near or abs(math.dist(end, c) - r) <= 0.8 * ch):
            return [_Set(base.line | set(more), set()), base]  # ends at the centre, or across the circle
    return [base]


def annotation_mask(prims: list[Prim], labels: list[tuple[str, Box]], ch: float, ink: np.ndarray,
                    known: list[tuple[float, float, float, float]] | None = None,
                    notes: list[str] | None = None) -> np.ndarray:
    """True for strokes that belong to a dimension set or a leader. `labels`: (kind, box) of every
    dimension value the reader found; `ink`: the page's ink mask; `known`: lines already recognised
    as annotation (x1, y1, x2, y2)."""
    mask = np.zeros(len(prims), bool)
    if not labels or not len(prims):
        return mask
    ch = float(ch or 20.0)
    segments = np.array(known or [], float).reshape(-1, 4)
    # When most written sizes already have a thinner or fainter line of their own, the drawing
    # separates annotation by weight, and a line of the part must not be taken for the rest.
    own = [_known_offset(b, segments, ch) is not None for k, b in labels if k == "linear"]
    if len(own) >= 2 and sum(own) > 0.5 * len(own):
        return mask
    g = _Strokes(prims, ch)
    boxes = [b for _, b in labels]
    straight = [b for k, b in labels if k in ("linear", "diameter")]
    values = _linear_sets(g, straight, boxes, ink.astype(bool), segments,
                          frozenset(b for k, b in labels if k == "linear"))
    # extension lines are followed once the dimension lines are known, so that one can be walked
    # across another dimension's line
    lines = {i for cands in values for i in cands[0].line}
    for cands in values:
        for s in cands:
            s.other = {j for n, first in s.ends for j in g.walk_extension(first, n, lines | s.line)}
    curves = _curves(prims)
    for kind, box in labels:
        if kind in ("diameter", "radius") and _known_offset(box, segments, ch) is None:
            leader = _leader(g, box, curves, ink.astype(bool))
            if leader:
                values.append(leader)

    stubs = [i for i in range(len(prims)) if prims[i].kind != "circle" and g.stub(i)]

    def removed(sets: list[_Set]) -> set[int]:
        gone = {i for s in sets for i in s.line | s.other}
        at_ends = {n for s in sets for i in s.line for n in g.at.get(i, [])}
        gone |= {i for n in at_ends for i in g.inside[n]}
        touched = {n for j in gone for n in g.at.get(j, [])}
        gone |= {i for i in stubs if i not in gone and any(n in touched for n in g.at[i])}
        return gone

    def damages(sets: list[_Set]) -> list[_Set]:
        gone = removed(sets)
        return [s for s in sets if g.leaves_loose_end(gone, s.line | s.other)]

    # First all values' best candidates together, because stacked and chained dimensions only come
    # out cleanly together; refused ones are dropped until nothing changes. Then each value still
    # without a set tries its candidates against what has been accepted.
    chosen: dict[int, _Set] = {k: cands[0] for k, cands in enumerate(values)}
    while True:
        bad = damages(list(chosen.values()))
        if not bad:
            break
        chosen = {k: s for k, s in chosen.items() if s not in bad}
    changed = True
    while changed:
        changed = False
        for k, cands in enumerate(values):
            if k in chosen:
                continue
            for s in cands:
                if not damages(list(chosen.values()) + [s]):
                    chosen[k] = s
                    changed = True
                    break
    keep = list(chosen.values())
    gone = removed(keep)
    mask[list(gone)] = True
    if notes is not None and keep:
        notes.append(f"{len(keep)} dimension lines / leaders found with their values: "
                     f"{int(mask.sum())} strokes taken out of the part")
    return mask
