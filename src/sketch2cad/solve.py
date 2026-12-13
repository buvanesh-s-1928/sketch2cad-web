"""Constraint solver: from traced part ink and read dimension labels to an exact drawing.

The tracer copies ink: a corner drawn with an overshoot becomes two lines that do not meet, a wobbly
edge becomes a slightly tilted line, and the sketch's proportions are wrong. A drafter does the
opposite: decides what the shape is, then makes it exact. This module does that in five steps:

1. rotate the drawing so its dominant edges are axis-parallel; merge fragments of one edge;
2. build the topology: lines and arcs that end at the same corner share one node (overshoots and small
   gaps are absorbed), a line ending on another line is tied to it;
3. read the drafter's intent: near-horizontal / vertical edges are exactly that, coordinates that agree
   (within a tolerance that scales with the drawing) are the same coordinate, near-equal radii are equal,
   a line that leaves an arc along its tangent is tangent;
4. bind every written size to the features it measures (one assignment problem, so each pair of
   features is sized once) and vote one scale for the drawing;
5. solve all of it by least squares, then give the leftover (undimensioned) coordinates the sketch's own
   proportions by interpolating between the sized ones.

Units: the input is in drawn pixels (y up); the output is in millimetres, y up, rotated to the
dominant axes. Nothing here is keyed to a shape, a value or a sheet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment


@dataclass
class InLine:
    p1: tuple[float, float]
    p2: tuple[float, float]

    @property
    def length(self) -> float:
        return math.dist(self.p1, self.p2)


@dataclass
class InArc:
    """Arc of the circle (c, r) from angle a0 to a1, degrees, counter-clockwise, y up."""

    c: tuple[float, float]
    r: float
    a0: float = 0.0
    a1: float = 360.0
    full: bool = False  # a whole circle (a hole)

    def pt(self, k: int) -> tuple[float, float]:
        a = math.radians(self.a0 if k == 0 else self.a1)
        return (self.c[0] + self.r * math.cos(a), self.c[1] + self.r * math.sin(a))

    @property
    def sweep(self) -> float:
        s = (self.a1 - self.a0) % 360.0
        return 360.0 if s == 0 else s


@dataclass
class InLabel:
    kind: str  # linear | diameter | radius
    value: float  # mm
    anchor: tuple[float, float] | None = None  # where the text sits, drawn pixels
    axis: str | None = None  # linear: 'h' measures along x, 'v' along y (in the drawing's own axes)
    count: int = 1  # "4X"
    span: tuple[float, float] | None = None  # linear: where the dimension line the text sits on runs (along the axis)


@dataclass
class Options:
    gap_frac: float = 0.03  # corner gap / overshoot allowed, as a fraction of the drawing diagonal
    coord_frac: float = 0.012  # two coordinates this close (fraction of the diagonal) are one
    axis_deg_long: float = 4.0
    axis_deg_short: float = 7.0
    par_deg: float = 3.5
    radius_equal: float = 0.22
    tangent_deg: float = 14.0
    size_sigma: float = 0.02  # mm: written sizes are exact
    geo_sigma: float = 0.05
    prior_sigma_frac: float = 0.15  # of the drawing's size in mm: only breaks ties
    pair_cost_unbound: float = 1.1
    size_ratio_limit: float = 0.55  # a circle size label may not be off by more than e^0.55 (1.7x) at the scale
    diameter_min_sweep: float = 170.0
    use_spans: bool = True
    span_weight: float = 10.0  # cost of a size's ends missing its dimension line's ends, per diagonal
    span_tol_frac: float = 0.015  # ... beyond this share of the diagonal
    anchor_weight: float = 1.5
    centre_weight: float = 0.8  # the text sits mid-way along its dimension line
    edge_penalty: float = 0.12  # sizes between hole sides are rare; centres and part edges are usual
    symmetry: bool = True  # undimensioned features are centred or mirrored
    sym_frac: float = 0.07  # how far from exact symmetry, as a fraction of the part, still counts
    span_frac: float = 0.12  # how far from the middle of the space between its neighbours, as a fraction of it
    scale_override: float | None = None  # diagnostics: bind at this mm-per-pixel
    prune: bool = False  # peel strokes that end in the air (dimension sets, arrowheads, stray marks)
    touch_frac: float = 0.006  # an end this close to a line (fraction of the diagonal) touches it
    prune_keep: float = 0.4  # never prune when less than this share of the ink would be left
    use_labels: bool = True
    interpolate_free: bool = True


@dataclass
class Solution:
    # the entities, in the order lines, then arcs (partial), then circles
    lines: list[tuple[tuple[float, float], tuple[float, float]]] = field(default_factory=list)
    line_source: list[int] = field(default_factory=list)  # input line index (after fragments merged) of each
    arc_entity: dict[int, tuple[str, int]] = field(default_factory=dict)  # input arc j -> ("arc"|"circle", index)
    sizes: list[dict[str, Any]] = field(default_factory=list)  # solved sizes with the geometry they measure
    label_pos: dict[int, tuple[float, float]] = field(default_factory=dict)  # where each label's text lands (mm)
    arcs: list[tuple[tuple[float, float], float, float, float]] = field(default_factory=list)
    circles: list[tuple[tuple[float, float], float]] = field(default_factory=list)
    scale: float = 1.0  # mm per drawn pixel
    rotation_deg: float = 0.0
    report: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------- helpers


def _rot(p, a_deg, c=(0.0, 0.0)):
    a = math.radians(a_deg)
    x, y = p[0] - c[0], p[1] - c[1]
    return (c[0] + x * math.cos(a) - y * math.sin(a), c[1] + x * math.sin(a) + y * math.cos(a))


def _line_angle(l: InLine) -> float:
    return math.degrees(math.atan2(l.p2[1] - l.p1[1], l.p2[0] - l.p1[0])) % 180.0


def _angdiff(a: float, b: float, period: float = 180.0) -> float:
    d = (a - b) % period
    return min(d, period - d)


def _dominant_angle(lines: list[InLine]) -> float:
    """The tilt of the page: where most edge length points, modulo 90 degrees.

    A circular mean is pulled off by a long slanted edge (a taper, a chamfer), so take the strongest
    peak of the length-weighted angle histogram, then average only the edges within a few degrees of it."""
    if not lines:
        return 0.0
    ang = np.array([((_line_angle(l) + 45.0) % 90.0) - 45.0 for l in lines])  # [-45, 45)
    w = np.array([l.length for l in lines])
    grid = np.arange(-45.0, 45.0, 0.5)
    score = np.zeros_like(grid)
    for a, wi in zip(ang, w):
        d = np.abs(((grid - a + 45.0) % 90.0) - 45.0)
        score += wi * np.exp(-0.5 * (d / 2.0) ** 2)
    peak = float(grid[int(np.argmax(score))])
    for _ in range(3):
        d = ((ang - peak + 45.0) % 90.0) - 45.0
        sel = np.abs(d) <= 6.0
        if not sel.any():
            break
        peak = peak + float(np.average(d[sel], weights=w[sel]))
    return ((peak + 45.0) % 90.0) - 45.0


def _inter(l1: InLine, l2: InLine):
    x1, y1 = l1.p1
    x2, y2 = l1.p2
    x3, y3 = l2.p1
    x4, y4 = l2.p2
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-9:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


def _seg_dist(p, a, b) -> tuple[float, float]:
    """(distance from p to segment ab, parameter along ab in [0, 1])."""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 < 1e-12:
        return math.dist(p, a), 0.0
    t = ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2
    tc = min(1.0, max(0.0, t))
    return math.dist(p, (ax + tc * dx, ay + tc * dy)), t


class _DSU:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


# ----------------------------------------------------------------------------- 1. fragments


def _merge_fragments(lines: list[InLine], D: float, o: Options) -> list[InLine]:
    """Pieces of one edge (the tracer breaks a stroke where the ink thins) become one line."""
    lines = list(lines)
    gap = o.gap_frac * D
    changed = True
    while changed:
        changed = False
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                a, b = lines[i], lines[j]
                if _angdiff(_line_angle(a), _line_angle(b)) > 3.0:
                    continue
                pts = [a.p1, a.p2, b.p1, b.p2]
                # direction: the longer line's
                src = a if a.length >= b.length else b
                u = np.subtract(src.p2, src.p1) / max(src.length, 1e-9)
                n = np.array([-u[1], u[0]])
                # sideways distance of all four ends from the longer line
                side = [abs(np.dot(np.subtract(p, src.p1), n)) for p in pts]
                if max(side) > 0.35 * gap:
                    continue
                t = [float(np.dot(np.subtract(p, src.p1), u)) for p in pts]
                a_lo, a_hi = sorted(t[:2])
                b_lo, b_hi = sorted(t[2:])
                if max(a_lo, b_lo) - min(a_hi, b_hi) > gap:  # farther apart than a gap
                    continue
                # one line through all four ends (least squares direction, longest extent)
                P = np.array(pts)
                w = np.array([a.length, a.length, b.length, b.length])
                c = (P * w[:, None]).sum(0) / w.sum()
                _, _, vt = np.linalg.svd((P - c) * np.sqrt(w)[:, None])
                d = vt[0]
                tt = (P - c) @ d
                lo, hi = tt.min(), tt.max()
                new = InLine(tuple(c + d * lo), tuple(c + d * hi))
                lines = [l for k, l in enumerate(lines) if k not in (i, j)] + [new]
                changed = True
                break
            if changed:
                break
    return lines


# ----------------------------------------------------------------------------- 2. topology


@dataclass
class _Ref:
    curve: int  # index into lines (0..nl-1) or nl + arc index
    end: int  # 0 or 1
    pos: tuple[float, float]


def _build_nodes(lines: list[InLine], arcs: list[InArc], G: float):
    """Endpoints that meet share a node. Returns (node_of[(curve, end)], node members, tee ties)."""
    nl = len(lines)
    refs: list[_Ref] = []
    for i, l in enumerate(lines):
        refs.append(_Ref(i, 0, l.p1))
        refs.append(_Ref(i, 1, l.p2))
    for j, a in enumerate(arcs):
        if a.full:
            continue
        refs.append(_Ref(nl + j, 0, a.pt(0)))
        refs.append(_Ref(nl + j, 1, a.pt(1)))

    def curve_len(ci: int) -> float:
        return lines[ci].length if ci < nl else arcs[ci - nl].r * math.radians(arcs[ci - nl].sweep)

    cand = []
    for x in range(len(refs)):
        for y in range(x + 1, len(refs)):
            A, B = refs[x], refs[y]
            if A.curve == B.curve:
                continue
            d = math.dist(A.pos, B.pos)
            lim = min(G, 0.5 * min(curve_len(A.curve), curve_len(B.curve)))
            if d <= lim:
                cand.append((d, x, y, lim))
    cand.sort()
    dsu = _DSU(len(refs))
    members = {i: [i] for i in range(len(refs))}
    for d, x, y, lim in cand:
        rx, ry = dsu.find(x), dsu.find(y)
        if rx == ry:
            continue
        mx, my = members[rx], members[ry]
        curves = {refs[m].curve for m in mx}
        if any(refs[m].curve in curves for m in my):
            continue  # one curve cannot meet itself at a node
        if max(math.dist(refs[a].pos, refs[b].pos) for a in mx for b in my) > 1.7 * lim:
            continue
        dsu.union(rx, ry)
        root = dsu.find(rx)
        members[root] = mx + my
        members.pop(ry if root == rx else rx, None)
    # nodes
    roots = sorted({dsu.find(i) for i in range(len(refs))})
    node_id = {r: k for k, r in enumerate(roots)}
    node_of = {(refs[i].curve, refs[i].end): node_id[dsu.find(i)] for i in range(len(refs))}
    node_refs: list[list[_Ref]] = [[] for _ in roots]
    for i, r in enumerate(refs):
        node_refs[node_id[dsu.find(i)]].append(r)
    # tee ties: a lone end that lies on the inside of a line
    tees = []
    for k, rs in enumerate(node_refs):
        if len(rs) != 1:
            continue
        r = rs[0]
        best = None
        for li, l in enumerate(lines):
            if li == r.curve:
                continue
            d, t = _seg_dist(r.pos, l.p1, l.p2)
            if d <= 0.6 * G and 0.0 < t < 1.0 and (best is None or d < best[0]):
                best = (d, li)
        if best is not None:
            tees.append((k, best[1]))
    return node_of, node_refs, tees


def _prune_dangling(lines: list[InLine], arcs: list[InArc], G: float, touch: float, keep_frac: float):
    """Take away strokes that end in the air. A part edge meets the next edge at both ends; a dimension
    line's extension lines stop short of the part (ISO 129 leaves a gap) and arrowheads end on the line they
    point along, so peeling free ends layer by layer removes whole dimension sets and leaves the loops.
    An end that touches another line (a T) does not count as free. Skipped when it would remove most of
    the ink (a broken outline, not a dimension set)."""
    total0 = sum(l.length for l in lines) or 1.0
    removed = 0
    for _ in range(12):
        node_of, node_refs, _t = _build_nodes(lines, arcs, G)
        nl = len(lines)
        drop_l: set[int] = set()
        drop_a: set[int] = set()
        for rs in node_refs:
            if len(rs) != 1:
                continue
            r = rs[0]
            touching = False
            for li, l in enumerate(lines):
                if li == r.curve:
                    continue
                d, t = _seg_dist(r.pos, l.p1, l.p2)
                if d <= touch and -0.02 < t < 1.02:
                    touching = True
                    break
            if touching:
                continue
            if r.curve < nl:
                drop_l.add(r.curve)
            else:
                drop_a.add(r.curve - nl)
        if not drop_l and not drop_a:
            break
        gone = sum(lines[i].length for i in drop_l)
        if (removed + gone) > (1.0 - keep_frac) * total0:
            break
        removed += gone
        lines = [l for i, l in enumerate(lines) if i not in drop_l]
        arcs = [a for j, a in enumerate(arcs) if j not in drop_a]
    return lines, arcs, removed / total0


def _node_prior(refs: list[_Ref], lines: list[InLine], arcs: list[InArc]) -> tuple[float, float]:
    nl = len(lines)
    ls = [lines[r.curve] for r in refs if r.curve < nl]
    if len(ls) >= 2:
        best = None
        for i in range(len(ls)):
            for j in range(i + 1, len(ls)):
                if _angdiff(_line_angle(ls[i]), _line_angle(ls[j])) > 25.0:
                    X = _inter(ls[i], ls[j])
                    if X is not None:
                        best = X
                        break
            if best:
                break
        if best is not None:
            return best
    P = np.array([r.pos for r in refs])
    return tuple(P.mean(0))


# ----------------------------------------------------------------------------- 3 + 4 + 5


def _cluster_1d(vals: list[float], tol: float) -> list[int]:
    """Group sorted values: a value joins the group whose mean it is within `tol` of."""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    labels = [0] * len(vals)
    groups: list[list[int]] = []
    for i in order:
        if groups and abs(vals[i] - np.mean([vals[m] for m in groups[-1]])) <= tol:
            groups[-1].append(i)
        else:
            groups.append([i])
    for g, mem in enumerate(groups):
        for m in mem:
            labels[m] = g
    return labels


def solve(lines_in: list[InLine], arcs_in: list[InArc], labels: list[InLabel],
          opts: Options | None = None) -> Solution:
    o = opts or Options()
    rep: dict[str, Any] = {}
    if not lines_in and not arcs_in:
        return Solution(report={"error": "nothing to solve"})

    # ---- 1. rotate to the dominant axes, merge fragments
    theta = _dominant_angle(lines_in) if lines_in else 0.0
    lines = [InLine(_rot(l.p1, -theta), _rot(l.p2, -theta)) for l in lines_in]
    arcs = [InArc(_rot(a.c, -theta), a.r, (a.a0 - theta) % 360.0, (a.a1 - theta) % 360.0, a.full) for a in arcs_in]
    labels = [InLabel(l.kind, l.value, None if l.anchor is None else _rot(l.anchor, -theta),
                      l.axis, l.count) for l in labels]
    allp = [p for l in lines for p in (l.p1, l.p2)] + \
           [(a.c[0] + s * a.r, a.c[1] + t * a.r) for a in arcs for s in (-1, 1) for t in (-1, 1)]
    P = np.array(allp)
    D = float(np.linalg.norm(P.max(0) - P.min(0))) or 1.0
    G = o.gap_frac * D
    n_in = len(lines)
    lines = _merge_fragments(lines, D, o)
    rep["merged"] = n_in - len(lines)
    if o.prune:
        n_before = len(lines) + sum(1 for a in arcs if not a.full)
        lines, arcs, frac = _prune_dangling(lines, arcs, G, o.touch_frac * D, o.prune_keep)
        rep["pruned"] = n_before - len(lines) - sum(1 for a in arcs if not a.full)
        rep["pruned_length_frac"] = round(frac, 3)
    nl = len(lines)

    node_of, node_refs, tees = _build_nodes(lines, arcs, G)
    nn = len(node_refs)
    npos = [_node_prior(rs, lines, arcs) for rs in node_refs]

    # ---- 3. intent: coordinate classes
    # items: node k -> index k; arc/circle j centre -> nn + j
    items_x = [p[0] for p in npos] + [a.c[0] for a in arcs]
    items_y = [p[1] for p in npos] + [a.c[1] for a in arcs]
    dx, dy = _DSU(len(items_x)), _DSU(len(items_y))
    axis_kind: list[str] = []  # per line: 'h' | 'v' | 's' (slanted)
    for i, l in enumerate(lines):
        ang = _line_angle(l)
        tol = o.axis_deg_long if l.length > 0.08 * D else o.axis_deg_short
        n0, n1 = node_of[(i, 0)], node_of[(i, 1)]
        if _angdiff(ang, 0.0) <= tol:
            axis_kind.append("h")
            dy.union(n0, n1)
        elif _angdiff(ang, 90.0) <= tol:
            axis_kind.append("v")
            dx.union(n0, n1)
        else:
            axis_kind.append("s")
    tol_c = o.coord_frac * D
    for items, dsu in ((items_x, dx), (items_y, dy)):
        lab = _cluster_1d(items, tol_c)
        first: dict[int, int] = {}
        for idx, g in enumerate(lab):
            if g in first:
                dsu.union(first[g], idx)
            else:
                first[g] = idx

    def classes(dsu: _DSU, items: list[float]):
        roots = sorted({dsu.find(i) for i in range(len(items))})
        cid = {r: k for k, r in enumerate(roots)}
        cls = [cid[dsu.find(i)] for i in range(len(items))]
        mean = np.zeros(len(roots))
        cnt = np.zeros(len(roots))
        for i, c in enumerate(cls):
            mean[c] += items[i]
            cnt[c] += 1
        return cls, mean / cnt

    cx, x0 = classes(dx, items_x)  # class of each item, drawn-pixel mean
    cy, y0 = classes(dy, items_y)
    nX, nY = len(x0), len(y0)

    # radius classes: arcs drawn about the same size are meant to be the same size (hand-drawn fillets
    # differ by 20% or more once the sketch's proportions are off); labelled sizes split them again below
    rad_items = [a.r for a in arcs]

    def radius_classes(assign: list[int] | None = None):
        if assign is None:
            order_ = sorted(range(len(arcs)), key=lambda i: arcs[i].r)
            groups_: list[list[int]] = []
            for i in order_:
                if groups_ and arcs[i].r <= np.mean([arcs[m].r for m in groups_[-1]]) * (1 + o.radius_equal):
                    groups_[-1].append(i)
                else:
                    groups_.append([i])
            assign = [0] * len(arcs)
            for g_, mem_ in enumerate(groups_):
                for m_ in mem_:
                    assign[m_] = g_
        n_ = (max(assign) + 1) if assign else 0
        r_ = np.zeros(n_)
        c_ = np.zeros(n_)
        for i_, g_ in enumerate(assign):
            r_[g_] += rad_items[i_]
            c_[g_] += 1
        return assign, n_, r_ / np.maximum(c_, 1)

    cr, nR, r0 = radius_classes()

    # what can a size be measured to? An edge (a line across the measuring direction), a corner of a
    # slanted edge, the centre of a hole or slot end. Not the end of a line that runs along the
    # measuring direction into a rounded corner (a tangent point), and not a fillet's centre.
    fillet_only: dict[str, set[int]] = {"h": set(), "v": set()}
    for axis_, cl_ in (("h", cx), ("v", cy)):
        ok_kinds = ("v", "s") if axis_ == "h" else ("h", "s")
        valid: set[int] = set()
        for it, k in enumerate(cl_):
            if it < nn:
                rs_ = node_refs[it]
                if any(r_.curve < nl and axis_kind[r_.curve] in ok_kinds for r_ in rs_) or                         not any(r_.curve >= nl for r_ in rs_):  # (a seam between collinear lines is fine)
                    valid.add(k)
            elif arcs[it - nn].full or arcs[it - nn].sweep >= 150.0:
                valid.add(k)
        fillet_only[axis_] = set(range(max(cl_) + 1 if cl_ else 0)) - valid

    # ---- 4. scale and size bindings
    # features along an axis: (class, edge sign, radius class); edge features are circle sides
    def features(axis: str):
        cl = cx if axis == "h" else cy
        pos = x0 if axis == "h" else y0
        feats = [(k, 0, -1, float(pos[k])) for k in range(len(pos)) if k not in fillet_only[axis]]
        for j, a in enumerate(arcs):
            if not a.full:
                continue
            k = cl[nn + j]
            feats.append((k, -1, j, float(pos[k] - r0[cr[j]])))
            feats.append((k, +1, j, float(pos[k] + r0[cr[j]])))
        return feats

    bindings: list[dict[str, Any]] = []
    scale = 1.0
    size_res: list[tuple] = []  # ('lin', axis, f_a, f_b, value) | ('rad', rclass, value, mult)
    if o.use_labels and labels:
        lin = [(i, l) for i, l in enumerate(labels) if l.kind == "linear" and l.axis in ("h", "v")]
        rl = [(i, l) for i, l in enumerate(labels) if l.kind in ("diameter", "radius")]

        def cand_pairs(l: InLabel, feats):
            out = []
            ax = None if l.anchor is None else (l.anchor[0] if l.axis == "h" else l.anchor[1])
            for a in range(len(feats)):
                for b in range(len(feats)):
                    pa, pb = feats[a][3], feats[b][3]
                    span = pb - pa
                    if span < 0.04 * D:
                        continue
                    if feats[a][0] == feats[b][0] and feats[a][1] == feats[b][1] == 0:
                        continue
                    out.append((a, b, span))
            return out, ax

        def _can_take(a: InArc, l: InLabel) -> bool:
            """A diameter belongs to a whole circle (or most of one, when a bit of the rim is missing); a
            radius to a circle or an arc of some length. A 100 degree corner fillet is not a hole."""
            if a.full:
                return True
            return a.sweep >= (o.diameter_min_sweep if l.kind == "diameter" else 60.0)

        # scale vote
        ratios: list[list[float]] = []
        weights: list[float] = []
        pairs_of: dict[int, tuple] = {}
        for i, l in lin:
            feats = features(l.axis)
            ps, ax = cand_pairs(l, feats)
            pairs_of[i] = (feats, ps, ax)
            rs = []
            for a, b, span in ps:
                if ax is not None:
                    lo, hi = feats[a][3], feats[b][3]
                    if ax < lo - 0.12 * span or ax > hi + 0.12 * span:
                        continue
                rs.append(l.value / span)
            ratios.append(rs)
            weights.append(l.value)
        for i, l in rl:
            rs = []
            for j, a in enumerate(arcs):
                if not _can_take(a, l):
                    continue
                rs.append(l.value / (2 * a.r if l.kind == "diameter" else a.r))
            ratios.append(rs)
            weights.append(l.value * 0.5)
        # candidate scales: every ratio some label could take (thinned), plus the vote's weighted median
        allr = sorted({round(r, 6) for rs in ratios for r in rs})
        if len(allr) > 80:
            allr = allr[:: int(math.ceil(len(allr) / 80))]
        feats_by_axis = {ax_: features(ax_) for ax_ in ("h", "v")}
        pairs_by_axis = {ax_: cand_pairs(InLabel("linear", 1.0, None, ax_), feats_by_axis[ax_])[0]
                         for ax_ in ("h", "v")}
        circ_idx = [j for j, a in enumerate(arcs) if a.full or a.sweep >= 60]  # (each label also checks _can_take)
        reps_r = [(i, l) for i, l in rl for _ in range(max(1, l.count))]

        def assign(sc: float, commit: bool) -> float:
            """Bind every label at scale `sc`; returns the total cost (unbound labels cost a fixed amount)."""
            total = 0.0
            for axis in ("h", "v"):
                ls = [(i, l) for i, l in lin if l.axis == axis]
                allpairs = pairs_by_axis[axis]
                if not ls:
                    continue
                if not allpairs:
                    total += o.pair_cost_unbound * len(ls)
                    continue
                feats = feats_by_axis[axis]
                cost = np.full((len(ls), len(allpairs) + len(ls)), 1e3)
                for r_i, (i, l) in enumerate(ls):
                    ax = None if l.anchor is None else (l.anchor[0] if axis == "h" else l.anchor[1])
                    for c_i, (a, b, span) in enumerate(allpairs):
                        c = abs(math.log(span * sc / l.value))
                        if ax is not None:
                            lo, hi = feats[a][3], feats[b][3]
                            c += o.anchor_weight * max(0.0, lo - ax, ax - hi) / span
                            c += o.centre_weight * abs(ax - (lo + hi) / 2) / span
                        c += o.edge_penalty * ((feats[a][1] != 0) + (feats[b][1] != 0))
                        if o.use_spans and l.span is not None:
                            tol = o.span_tol_frac * D
                            c += o.span_weight * (max(0.0, abs(feats[a][3] - l.span[0]) - tol)
                                                  + max(0.0, abs(feats[b][3] - l.span[1]) - tol)) / max(D, 1.0)
                        cost[r_i, c_i] = c
                    cost[r_i, len(allpairs):] = o.pair_cost_unbound
                rr, cc = linear_sum_assignment(cost)
                for r_i, c_i in zip(rr, cc):
                    i, l = ls[r_i]
                    total += float(cost[r_i, c_i]) if c_i < len(allpairs) else o.pair_cost_unbound
                    if not commit:
                        continue
                    if c_i >= len(allpairs) or cost[r_i, c_i] >= o.pair_cost_unbound:
                        bindings.append({"label": i, "status": "unbound", "value": l.value})
                        continue
                    a, b, span = allpairs[c_i]
                    size_res.append(("lin", axis, feats[a][:3], feats[b][:3], l.value))
                    bindings.append({"label": i, "status": "bound", "axis": axis, "value": l.value,
                                     "drawn_mm": span * sc, "cost": float(cost[r_i, c_i]),
                                     "fa": feats[a][:3], "fb": feats[b][:3]})
            # diameters and radii (a "4X" label is replicated so each copy takes a different circle)
            if reps_r and circ_idx:
                cost = np.full((len(reps_r), len(circ_idx) + len(reps_r)), 1e3)
                for r_i, (i, l) in enumerate(reps_r):
                    for c_i, j in enumerate(circ_idx):
                        a = arcs[j]
                        if not _can_take(a, l):
                            continue
                        dr_mm = (2 * a.r if l.kind == "diameter" else a.r) * sc
                        c = abs(math.log(dr_mm / l.value))
                        if c > o.size_ratio_limit:  # drawn far too big or too small for this size
                            continue
                        if l.anchor is not None and l.count == 1:  # "4X": the text sits by one of several
                            c += 0.25 * max(0.0, math.dist(l.anchor, a.c) - 3 * a.r) / max(a.r, 1.0)
                            c += 0.1 * math.dist(l.anchor, a.c) / max(D, 1.0)
                        cost[r_i, c_i] = c
                    cost[r_i, len(circ_idx):] = o.pair_cost_unbound
                rr, cc = linear_sum_assignment(cost)
                for r_i, c_i in zip(rr, cc):
                    i, l = reps_r[r_i]
                    total += float(cost[r_i, c_i]) if c_i < len(circ_idx) else o.pair_cost_unbound
                    if not commit:
                        continue
                    if c_i >= len(circ_idx) or cost[r_i, c_i] >= o.pair_cost_unbound:
                        bindings.append({"label": i, "status": "unbound", "value": l.value})
                        continue
                    j = circ_idx[c_i]
                    mult = 2.0 if l.kind == "diameter" else 1.0
                    size_res.append(("rad", j, l.value, mult))
                    bindings.append({"label": i, "status": "bound", "value": l.value, "circle": j,
                                     "cost": float(cost[r_i, c_i])})
            elif reps_r:
                total += o.pair_cost_unbound * len(reps_r)
                if commit:
                    for i, l in reps_r:
                        bindings.append({"label": i, "status": "unbound", "value": l.value})
            return total

        # the scale is the one at which the labels can all be placed on the drawing most cheaply:
        # positions of the text along its dimension line make a wrong scale expensive
        cands = allr or [1.0]
        if o.scale_override:
            cands = [o.scale_override]
        costs = [assign(t, False) for t in cands]
        scale = float(cands[int(np.argmin(costs))])
        rep["scale_cost"] = float(min(costs))
        assign(scale, True)

    else:
        # no labels: keep the drawing's own size; the caller scales it
        scale = 1.0

    # ---- 5. solve
    nvar = nX + nY + nR
    ix = lambda k: k  # noqa: E731
    iy = lambda k: nX + k  # noqa: E731
    ir = lambda k: nX + nY + k  # noqa: E731

    # a class that holds two different written sizes is really two classes; unlabelled arcs join the
    # labelled class they are drawn closest to
    lab_r: dict[int, float] = {}
    for s_ in size_res:
        if s_[0] == "rad":
            lab_r[s_[1]] = s_[2] / s_[3]
    split = False
    by_class: dict[int, list[int]] = {}
    for j_, g_ in enumerate(cr):
        by_class.setdefault(g_, []).append(j_)
    new_assign = list(cr)
    nxt = nR
    for g_, mem_ in by_class.items():
        vals_ = sorted({round(lab_r[j_], 3) for j_ in mem_ if j_ in lab_r})
        if len(vals_) < 2:
            continue
        split = True
        anchors = {}
        for i_, v_ in enumerate(vals_):
            cid = g_ if i_ == 0 else nxt
            nxt += 0 if i_ == 0 else 1
            anchors[v_] = (cid, float(np.mean([arcs[j_].r for j_ in mem_ if j_ in lab_r and round(lab_r[j_], 3) == v_])))
        for j_ in mem_:
            if j_ in lab_r:
                new_assign[j_] = anchors[round(lab_r[j_], 3)][0]
            else:
                new_assign[j_] = min(anchors.values(), key=lambda t: abs(math.log(arcs[j_].r / t[1])))[0]
    if split:
        cr, nR, r0 = radius_classes(new_assign)
    nvar = nX + nY + nR
    def to_class(f):
        return (f[0], f[1], cr[f[2]] if f[2] >= 0 else -1)

    size_res = [("rad", cr[z[1]], z[2], z[3]) if z[0] == "rad" else
                ("lin", z[1], to_class(z[2]), to_class(z[3]), z[4]) for z in size_res]

    X0 = x0 * scale
    Y0 = y0 * scale
    R0 = r0 * scale
    size_mm = D * scale
    sig_p = max(o.prior_sigma_frac * size_mm, 1.0)

    def node_xy(k: int):
        return cx[k], cy[k]

    # arc end nodes
    arc_ends = []
    for j, a in enumerate(arcs):
        if a.full:
            continue
        for e in (0, 1):
            arc_ends.append((j, node_of[(nl + j, e)], e))

    # line directions for tangents
    tang = []  # (arc j, node, line i)
    for j, e_node, e in arc_ends:
        a = arcs[j]
        for i, l in enumerate(lines):
            if node_of[(i, 0)] != e_node and node_of[(i, 1)] != e_node:
                continue
            ang = _line_angle(l)
            pa = a.a0 if e == 0 else a.a1
            tan_dir = (pa + 90.0) % 180.0
            if _angdiff(ang, tan_dir) <= o.tangent_deg:
                tang.append((j, e_node, i))

    # parallel / perpendicular among slanted lines
    par = []
    slanted = [i for i, k in enumerate(axis_kind) if k == "s"]
    for ai in range(len(slanted)):
        for bi in range(ai + 1, len(slanted)):
            i, j = slanted[ai], slanted[bi]
            d = _angdiff(_line_angle(lines[i]), _line_angle(lines[j]))
            if d <= o.par_deg:
                par.append((i, j, "par"))
            elif abs(d - 90.0) <= o.par_deg:
                par.append((i, j, "perp"))

    def build(use_hard: bool, X0v, Y0v, R0v, fixed_prior: np.ndarray | None):
        def fun(v):
            res = []
            if not use_hard:
                pass
            # priors
            pw = np.ones(nvar) / sig_p
            if fixed_prior is not None:
                pw = pw * fixed_prior
            base = np.r_[X0v, Y0v, R0v]
            res.append((v - base) * pw)
            hard = []
            for s in size_res:
                if s[0] == "lin":
                    _, axis, fa, fb, val = s

                    def fe(f):
                        k, sg, rk = f
                        base_i = ix(k) if axis == "h" else iy(k)
                        return v[base_i] + (sg * v[ir(rk)] if sg else 0.0)

                    hard.append((fe(fb) - fe(fa) - val) / o.size_sigma)
                else:
                    _, rk, val, mult = s
                    hard.append((mult * v[ir(rk)] - val) / o.size_sigma)
            for j, e_node, e in arc_ends:
                a = arcs[j]
                kx, ky = ix(cx[e_node]), iy(cy[e_node])
                ax_, ay_ = ix(cx[nn + j]), iy(cy[nn + j])
                hard.append((math.hypot(v[kx] - v[ax_], v[ky] - v[ay_]) - v[ir(cr[j])]) / o.geo_sigma)
            for j, e_node, i in tang:
                n0, n1 = node_of[(i, 0)], node_of[(i, 1)]
                ux, uy = v[ix(cx[n1])] - v[ix(cx[n0])], v[iy(cy[n1])] - v[iy(cy[n0])]
                L = math.hypot(ux, uy) + 1e-9
                px, py = v[ix(cx[e_node])] - v[ix(cx[nn + j])], v[iy(cy[e_node])] - v[iy(cy[nn + j])]
                hard.append((px * ux + py * uy) / L / o.geo_sigma)
            for i, j, kind in par:
                n = [node_of[(i, 0)], node_of[(i, 1)], node_of[(j, 0)], node_of[(j, 1)]]
                u = (v[ix(cx[n[1]])] - v[ix(cx[n[0]])], v[iy(cy[n[1]])] - v[iy(cy[n[0]])])
                w = (v[ix(cx[n[3]])] - v[ix(cx[n[2]])], v[iy(cy[n[3]])] - v[iy(cy[n[2]])])
                lu, lw = math.hypot(*u) + 1e-9, math.hypot(*w) + 1e-9
                val = (u[0] * w[1] - u[1] * w[0]) / lw if kind == "par" else (u[0] * w[0] + u[1] * w[1]) / lw
                hard.append(val / o.geo_sigma)
            for k, li in tees:
                n0, n1 = node_of[(li, 0)], node_of[(li, 1)]
                ux, uy = v[ix(cx[n1])] - v[ix(cx[n0])], v[iy(cy[n1])] - v[iy(cy[n0])]
                L = math.hypot(ux, uy) + 1e-9
                px, py = v[ix(cx[k])] - v[ix(cx[n0])], v[iy(cy[k])] - v[iy(cy[n0])]
                hard.append((px * uy - py * ux) / L / o.geo_sigma)
            return np.concatenate([res[0], np.array(hard, float)]) if hard else res[0]
        return fun

    v0 = np.r_[X0, Y0, R0]
    fun = build(True, X0, Y0, R0, None)
    sol = least_squares(fun, v0, loss="soft_l1", f_scale=3.0, max_nfev=200)
    v = sol.x

    # ---- which variables are pinned by the hard constraints? (rank of their Jacobian)
    def hard_jac(v):
        eps = 1e-5
        f0 = fun(v)
        J = np.zeros((len(f0), nvar))
        for k in range(nvar):
            vv = v.copy()
            vv[k] += eps
            J[:, k] = (fun(vv) - f0) / eps
        return J[nvar:]  # drop the prior rows

    Jh = hard_jac(v)
    # the sheet can slide as a whole: pin the left-most and lowest part corner so that "free" means
    # "not fixed relative to the rest", not "not fixed on the page"
    xref = min(set(cx[:nn]), key=lambda k: x0[k]) if nn else 0
    yref = min(set(cy[:nn]), key=lambda k: y0[k]) if nn else 0
    gx, gy = np.zeros(nvar), np.zeros(nvar)
    gx[ix(xref)] = 1.0
    gy[iy(yref)] = 1.0
    Jg = np.vstack([Jh, gx, gy]) if Jh.shape[0] else np.vstack([gx, gy])
    free = np.ones(nvar, bool)
    U, S, Vt = np.linalg.svd(Jg, full_matrices=True)
    rank = int((S > 1e-6 * S.max()).sum()) if S.size else 0
    N = Vt[rank:].T  # null space: directions the hard constraints leave free
    mag = np.linalg.norm(N, axis=1) if N.size else np.zeros(nvar)
    free = mag > 0.3
    rep["variables"] = nvar
    rep["free_variables"] = int(free.sum())

    # ---- 5b. the free coordinates take the sketch's proportions between the pinned ones
    if o.interpolate_free and (~free).any():
        def refill(base_pos, offset, n, free_mask):
            """base_pos: drawn px of each class; v[offset:offset+n]: solved mm."""
            solved = v[offset:offset + n]
            pinned = [k for k in range(n) if not free_mask[offset + k]]
            out = solved.copy()
            if len(pinned) == 0:
                return out
            pp = np.array([base_pos[k] for k in pinned])
            pv = np.array([solved[k] for k in pinned])
            order = np.argsort(pp)
            pp, pv = pp[order], pv[order]
            for k in range(n):
                if not free_mask[offset + k]:
                    continue
                p = base_pos[k]
                if len(pp) >= 2 and pp[0] <= p <= pp[-1]:
                    out[k] = np.interp(p, pp, pv)
                else:  # beyond the pinned ones: carry on at the drawing's own scale
                    k0 = 0 if p < pp[0] else -1
                    out[k] = pv[k0] + (p - pp[k0]) * scale
            return out

        newX = refill(x0, 0, nX, free)
        newY = refill(y0, nX, nY, free)

        def symmetrise(vals, offset, n, node_classes, centre_classes):
            """An undimensioned hole or slot is implied: on the part's axis of symmetry, or the mirror image of
            another hole or slot. Free coordinates that move together (a slot) are placed as one. Edges are
            never moved this way: a step or an offset edge is not implied by symmetry."""
            idx = [k for k in range(n) if free[offset + k]]
            if not idx or not node_classes:
                return vals
            dsu_ = _DSU(n)
            for row in (np.abs(Jh[:, offset:offset + n]) > 1e-8):
                ks = [k for k in np.flatnonzero(row) if free[offset + k]]
                for k in ks[1:]:
                    dsu_.union(ks[0], k)
            groups: dict[int, list[int]] = {}
            for k in idx:
                groups.setdefault(dsu_.find(k), []).append(k)
            comps = [g for g in groups.values() if any(k in centre_classes for k in g)]
            if not comps:
                return vals
            nodev = vals[sorted(node_classes)]
            lo, hi = float(nodev.min()), float(nodev.max())
            c, eps = (lo + hi) / 2, o.sym_frac * (hi - lo)
            mpos = [float(np.mean(vals[g])) for g in comps]
            pinned_all = np.array(sorted(float(vals[k]) for k in range(n) if not free[offset + k]))
            pinned_ = [k for k in range(n) if not free[offset + k] and k in centre_classes]
            cand = []  # (error in units of its own tolerance, kind, a, b)
            for a, ga in enumerate(comps):
                cand.append((abs(mpos[a] - c) / eps, "axis", a, None))
                for b in range(a + 1, len(comps)):
                    cand.append((abs(mpos[a] + mpos[b] - 2 * c) / eps, "pair", a, b))
                for q in pinned_:
                    cand.append((abs(mpos[a] + vals[q] - 2 * c) / eps, "pinned", a, q))
                # centred between the nearest sized features on either side (a hole in its leg)
                gmin, gmax = float(vals[ga].min()), float(vals[ga].max())
                below = pinned_all[pinned_all < gmin - 1e-6]
                above = pinned_all[pinned_all > gmax + 1e-6]
                if len(below) and len(above):
                    L_, U_ = float(below.max()), float(above.min())
                    cand.append((abs(mpos[a] - (L_ + U_) / 2) / (o.span_frac * (U_ - L_)), "span", a, (L_ + U_) / 2))
            cand.sort(key=lambda t: t[0])
            out, used = vals.copy(), set()
            moved = []
            for err, kind, a, b in cand:
                if err > 1.0:
                    break
                if a in used or (kind == "pair" and b in used):
                    continue
                if kind == "axis":
                    out[comps[a]] += c - mpos[a]
                elif kind == "span":
                    out[comps[a]] += b - mpos[a]
                elif kind == "pair":
                    e = mpos[a] + mpos[b] - 2 * c
                    out[comps[a]] -= e / 2
                    out[comps[b]] -= e / 2
                    used.add(b)
                else:
                    out[comps[a]] += 2 * c - vals[b] - mpos[a]
                used.add(a)
                moved.append((kind, round(err, 2)))
            rep.setdefault("symmetry", []).extend(moved)
            return out

        if o.symmetry:
            newX = symmetrise(newX, 0, nX, set(cx[:nn]), set(cx[nn:]))
            newY = symmetrise(newY, nX, nY, set(cy[:nn]), set(cy[nn:]))
        X0b, Y0b = newX.copy(), newY.copy()
        fun2 = build(True, X0b, Y0b, R0, None)
        sol2 = least_squares(fun2, np.r_[newX, newY, v[nX + nY:]], loss="soft_l1", f_scale=3.0, max_nfev=200)
        v = sol2.x

    # residual of every size, to flag the ones that do not fit
    for s, b in zip(size_res, [b for b in bindings if b["status"] == "bound"]):
        if s[0] == "lin":
            _, axis, fa, fb, val = s

            def fe(f):
                k, sg, rk = f
                base_i = ix(k) if axis == "h" else iy(k)
                return v[base_i] + (sg * v[ir(rk)] if sg else 0.0)

            b["error_mm"] = float(fe(fb) - fe(fa) - val)
        else:
            _, rk, val, mult = s
            b["error_mm"] = float(mult * v[ir(rk)] - val)

    # ---- output
    out = Solution(scale=scale, rotation_deg=theta, report=rep)
    rep["bindings"] = [{k: val for k, val in b.items() if k not in ("fa", "fb")} for b in bindings]
    rep["bound"] = sum(1 for b in bindings if b["status"] == "bound")
    rep["unbound"] = sum(1 for b in bindings if b["status"] == "unbound")
    rep["fits"] = sum(1 for b in bindings if b["status"] == "bound" and abs(b.get("error_mm", 0)) < 0.3)
    rep["nodes"] = nn
    rep["slanted"] = len(slanted)
    rep["classes"] = (nX, nY, nR)

    def NP(k: int):
        return (float(v[ix(cx[k])]), float(v[iy(cy[k])]))

    for i in range(nl):
        a, b = NP(node_of[(i, 0)]), NP(node_of[(i, 1)])
        if math.dist(a, b) > 1e-6:
            out.lines.append((a, b))
            out.line_source.append(i)
    for j, a in enumerate(arcs):
        c = (float(v[ix(cx[nn + j])]), float(v[iy(cy[nn + j])]))
        r = float(v[ir(cr[j])])
        if a.full:
            out.arc_entity[j] = ("circle", len(out.circles))
            out.circles.append((c, r))
            continue
        p0, p1 = NP(node_of[(nl + j, 0)]), NP(node_of[(nl + j, 1)])
        a0 = math.degrees(math.atan2(p0[1] - c[1], p0[0] - c[0])) % 360.0
        a1 = math.degrees(math.atan2(p1[1] - c[1], p1[0] - c[0])) % 360.0
        out.arc_entity[j] = ("arc", len(out.arcs))
        out.arcs.append((c, r, a0, a1))

    # the sizes, with the points they measure, for dimension objects
    def to_mm(pos_drawn: float, axis: str) -> float:
        """Where a drawn coordinate lands: between the solved classes, at the drawing's own scale beyond."""
        dr_ = x0 if axis == "h" else y0
        sv = v[:nX] if axis == "h" else v[nX:nX + nY]
        order_ = np.argsort(dr_)
        xs_, ys_ = dr_[order_], sv[order_]
        if len(xs_) == 0:
            return pos_drawn * scale
        if pos_drawn <= xs_[0]:
            return float(ys_[0] + (pos_drawn - xs_[0]) * scale)
        if pos_drawn >= xs_[-1]:
            return float(ys_[-1] + (pos_drawn - xs_[-1]) * scale)
        return float(np.interp(pos_drawn, xs_, ys_))

    def feature_point(f, axis: str):
        k, sg, j = f
        cl_ = cx if axis == "h" else cy
        item = next((it for it, kk in enumerate(cl_) if kk == k and it < nn), None)
        if item is None:
            item = next((it for it, kk in enumerate(cl_) if kk == k), 0)
        pt = NP(item) if item < nn else (float(v[ix(cx[item])]), float(v[iy(cy[item])]))
        if sg:
            rr = float(v[ir(cr[j])])
            pt = (pt[0] + sg * rr, pt[1]) if axis == "h" else (pt[0], pt[1] + sg * rr)
        return pt

    labels_by_i = {i: l for i, l in enumerate(labels)}
    for i, l in labels_by_i.items():
        if l.anchor is not None:
            out.label_pos[i] = (to_mm(l.anchor[0], "h"), to_mm(l.anchor[1], "v"))
    for b in bindings:
        if b["status"] != "bound":
            continue
        l = labels_by_i[b["label"]]
        if "axis" in b:
            axis = b["axis"]
            pa, pb = feature_point(b["fa"], axis), feature_point(b["fb"], axis)
            if l.anchor is not None:
                base = to_mm(l.anchor[1] if axis == "h" else l.anchor[0], "v" if axis == "h" else "h")
            else:
                base = None
            out.sizes.append({"label": b["label"], "kind": "linear", "axis": axis, "p1": pa, "p2": pb,
                              "offset": base, "value": l.value, "error_mm": b.get("error_mm", 0.0)})
        elif "circle" in b:
            out.sizes.append({"label": b["label"], "kind": l.kind, "arc": b["circle"], "value": l.value,
                              "error_mm": b.get("error_mm", 0.0)})
    return out
