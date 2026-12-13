"""Bind read dimensions to the drawn geometry, find the scale, and make bound values exact.

Binding (in straightened drawing pixels):
* diameter -> the circle whose rim (or leader end) is nearest the label; `4x` binds the whole group
  of equal circles; a diameter written along a straight span (shaft steps) binds as a linear size;
* radius -> nearest arc; PCD -> the circle through a ring of equal holes; chamfer -> a short ~45 deg
  edge near the label;
* linear -> the dimension line next to the label (thin strokes kept by `separate`/`beautify`), whose
  ends are snapped to geometry features (edges, corners, hole centres) along the dimension's axis.

Scale: each binding implies mm-per-px; the consensus is the median, bindings more than 8% off are
rejected as misreads or wrong matches (and reported). Horizontal and vertical scale are estimated
separately when both kinds of evidence exist (the photo's page aspect is uncertain).

Exact values: x and y feature coordinates are remapped by a monotone least-squares stretch in which
bound linear dimensions are hard constraints and drawn spacings are soft; radii are set exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .read import Dim
from .vectorize import Prim


@dataclass
class Binding:
    dim: Dim
    kind: str  # circle | arc | pcd | span_x | span_y | chamfer
    prims: list[int] = field(default_factory=list)  # indices into outline
    a: float = 0.0  # span start coordinate (px)
    b: float = 0.0  # span end coordinate (px)
    px: float = 0.0  # measured pixel size (diameter / radius / span)
    axis: str = "iso"  # x | y | iso
    anchor: tuple[float, float] = (0.0, 0.0)  # where the dimension sits (for export placement)
    agreed: bool = False  # chosen because it fits the scale the vote settled on


@dataclass
class Scale:
    sx: float | None  # mm per px along x
    sy: float | None
    method: str
    n_used: int = 0
    n_rejected: int = 0


def _rot(pt, rot_deg: float, piv) -> tuple[float, float]:
    t = math.radians(rot_deg)
    x, y = pt[0] - piv[0], pt[1] - piv[1]
    return (piv[0] + x * math.cos(t) - y * math.sin(t), piv[1] + x * math.sin(t) + y * math.cos(t))


def _seg_dist(p, a, b) -> float:
    p, a, b = map(np.asarray, (p, a, b))
    d = b - a
    t = np.clip(((p - a) @ d) / max(d @ d, 1e-12), 0, 1)
    return float(np.hypot(*(a + d * t - p)))


def _label_center(d: Dim, rot: float, piv) -> tuple[float, float] | None:
    if not d.bbox:
        return None
    x0, y0, x1, y1 = d.bbox
    return _rot(((x0 + x1) / 2, (y0 + y1) / 2), rot, piv)


Feature = tuple[float, int, int]  # (coordinate, prim index, strength)


def _on_arc(p: Prim, theta: float, slack: float = 4.0) -> bool:
    """Whether the point of the arc's circle at `theta` degrees (pixel axes, y down) lies on the arc."""
    a1 = math.degrees(math.atan2(p.p1[1] - p.c[1], p.p1[0] - p.c[0]))
    a2 = math.degrees(math.atan2(p.p2[1] - p.c[1], p.p2[0] - p.c[0]))
    am = math.degrees(math.atan2(p.pm[1] - p.c[1], p.pm[0] - p.c[0]))
    forward = (am - a1) % 360 <= (a2 - a1) % 360
    span = (a2 - a1) % 360 if forward else (a1 - a2) % 360
    off = (theta - a1) % 360 if forward else (a1 - theta) % 360
    return off <= span + slack or off >= 360 - slack


def _features(outline: list[Prim], ch: float = 20.0) -> tuple[list[Feature], list[Feature]]:
    """Coordinates where a dimension can end: (coord, prim index, strength). Along x, strong
    features are vertical edges and circle/arc centres; ends of other lines are weak (they are
    often just where a stroke broke)."""
    fx, fy = [], []
    for i, p in enumerate(outline):
        if p.kind == "line":
            long_ = p.length >= 1.5 * ch
            vert = long_ and abs(p.p2[0] - p.p1[0]) < 0.1 * max(1e-6, abs(p.p2[1] - p.p1[1]))
            hor = long_ and abs(p.p2[1] - p.p1[1]) < 0.1 * max(1e-6, abs(p.p2[0] - p.p1[0]))
            for q in (p.p1, p.p2):
                fx.append((q[0], i, 2 if vert else 1 if not hor else 0))
                fy.append((q[1], i, 2 if hor else 1 if not vert else 0))
        else:
            # the centre, and the sides of the circle that the arc really reaches: a quarter arc has no
            # left side, and a size must not end where there is no ink
            fx.append((p.c[0], i, 2))
            fy.append((p.c[1], i, 2))
            for theta, dx, dy in ((180, -1, 0), (0, 1, 0), (-90, 0, -1), (90, 0, 1)):
                if p.kind == "circle" or _on_arc(p, theta):
                    if dx:
                        fx.append((p.c[0] + dx * p.r, i, 1))
                    else:
                        fy.append((p.c[1] + dy * p.r, i, 1))
    return fx, fy


def _snap(v: float, feats: list[tuple[float, int, int]], tol: float) -> tuple[float, int] | None:
    """Nearest feature within tol of the strongest class present (edges/centres before stubs):
    the sketch's extension lines mark the intended point, the drawn edge is the feature meant."""
    for strength in (2, 1, 0):
        cand = [(abs(c - v), c, i) for c, i, st in feats if st == strength and abs(c - v) <= tol]
        if cand:
            _, c, i = min(cand)
            return c, i
    return None


def _dim_lines_near(c, horizontal: bool, ann: list[Prim], ch: float) -> list[Prim]:
    """Thin straight strokes parallel to the dimension, passing next to the label."""
    out = []
    for p in ann:
        if p.kind != "line" or p.length < 1.5 * ch:
            continue
        dx, dy = abs(p.p2[0] - p.p1[0]), abs(p.p2[1] - p.p1[1])
        if horizontal and dy > 0.15 * dx or (not horizontal) and dx > 0.15 * dy:
            continue
        off = abs((p.p1[1] + p.p2[1]) / 2 - c[1]) if horizontal else abs((p.p1[0] + p.p2[0]) / 2 - c[0])
        if off <= 3.0 * ch:
            out.append(p)
    return sorted(out, key=lambda p: (abs((p.p1[1] + p.p2[1]) / 2 - c[1]) if horizontal
                                       else abs((p.p1[0] + p.p2[0]) / 2 - c[0])))


def _light_segments(light: np.ndarray | None) -> list[tuple[float, float, float, float]]:
    if light is None or not light.any():
        return []
    import cv2

    segs = cv2.HoughLinesP(light.astype(np.uint8) * 255, 1, np.pi / 360, threshold=30,
                           minLineLength=30, maxLineGap=12)
    return [] if segs is None else [tuple(map(float, s)) for s in segs.reshape(-1, 4)]


def bind_preferred(dims: list[Dim], outline: list[Prim], ann: list[Prim], ch: float, size: float,
                   rot: float, piv, light_segs_page: list[tuple[float, float, float, float]]) -> list[Binding]:
    """First choice per dimension from local evidence (leaders, dimension and extension lines)."""
    out: list[Binding] = []
    circles = [i for i, p in enumerate(outline) if p.kind == "circle"]
    arcs = [i for i, p in enumerate(outline) if p.kind == "arc"]
    fx, fy = _features(outline, ch)
    tol = max(0.03 * size, 1.0 * ch)
    # light (thin, not traced) segments, rotated into the drawing frame, as extra dimension lines
    extra = []
    for x1, y1, x2, y2 in light_segs_page:
        a, b = _rot((x1, y1), rot, piv), _rot((x2, y2), rot, piv)
        extra.append(Prim("line", a, b, layer="DIM", support=np.array([a, b])))
    ann_all = ann + extra
    used_circles: set[int] = set()

    for d in dims:
        if d.status == "rejected":
            continue
        c = _label_center(d, rot, piv)
        if c is None:
            d.status, d.reason = "unbound", "no label position"
            continue
        if d.kind in ("diameter", "radius"):
            pool = circles if d.kind == "diameter" else arcs
            leader_end = _follow_leader(d.bbox, rot, piv, ann_all, ch)
            # nearest rim, preferring rims reached by a thin leader from the label
            best, bd = None, 1e18
            for i in pool:
                p = outline[i]
                if d.kind == "diameter" and i in used_circles and d.count == 1:
                    continue
                rim = abs(math.dist(c, p.c) - p.r)
                if leader_end is not None:
                    lr = abs(math.dist(leader_end, p.c) - p.r)
                    if lr < 1.2 * ch:
                        rim = min(rim, 0.2 * lr)
                if rim < bd:
                    best, bd = i, rim
            bx0, by0, bx1, by1 = d.bbox
            straight = d.kind == "diameter" and (by1 - by0) > 1.3 * (bx1 - bx0)  # vertical text
            if best is not None and bd <= 9 * ch and not straight:
                p = outline[best]
                group = [best]
                if d.kind == "diameter" and d.count > 1:
                    sim = sorted((abs(outline[i].r - p.r) / p.r, i) for i in circles
                                 if abs(outline[i].r - p.r) <= 0.4 * p.r and i not in used_circles or i == best)
                    group = [i for _, i in sim[:d.count]]
                    if best not in group:
                        group = [best] + group[:d.count - 1]
                    if len(group) != d.count:
                        d.reason = f"label says {d.count}x, {len(group)} similar circles found"
                used_circles.update(group)
                px = 2 * p.r if d.kind == "diameter" else p.r
                out.append(Binding(d, "circle" if d.kind == "diameter" else "arc", group, px=px,
                                   anchor=c))
                continue
            if d.kind == "radius" or not straight:
                d.status, d.reason = "unbound", f"no {'circle' if d.kind == 'diameter' else 'arc'} near the label"
                continue
            # a diameter written on a straight span (e.g. a shaft step): bind as a linear size
        if d.kind == "pcd":
            holes = [i for i in circles if outline[i].r < 0.25 * size]
            big = [i for i in circles if i not in holes]
            if len(holes) >= 3 and big:
                ctr = outline[max(big, key=lambda i: outline[i].r)].c
                rs = [math.dist(outline[i].c, ctr) for i in holes]
                med = float(np.median(rs))
                ring = [i for i, r in zip(holes, rs) if abs(r - med) < 0.1 * med]
                if len(ring) >= 3:
                    out.append(Binding(d, "pcd", ring, px=2 * float(np.mean([rs[holes.index(i)] for i in ring])),
                                       anchor=c))
                    continue
            d.status, d.reason = "unbound", "no ring of holes found for the PCD"
            continue
        if d.kind == "chamfer":
            best, bd = None, 1e18
            for i, p in enumerate(outline):
                if p.kind != "line":
                    continue
                a = abs(math.degrees(math.atan2(p.p2[1] - p.p1[1], p.p2[0] - p.p1[0]))) % 90
                if 25 <= a <= 65 and p.length < 0.25 * size:
                    dd = _seg_dist(c, p.p1, p.p2)
                    if dd < bd:
                        best, bd = i, dd
            if best is not None and bd < 8 * ch:
                p = outline[best]
                out.append(Binding(d, "chamfer", [best], px=p.length / math.sqrt(2), anchor=c))
                continue
            d.status, d.reason = "unbound", "no 45-degree edge near the label"
            continue
        if d.kind not in ("linear", "diameter"):
            d.status, d.reason = "unbound", f"{d.kind} dimensions are not bound yet"
            continue
        # ---- linear span
        x0, y0, x1, y1 = d.bbox
        horiz = d.direction == "horizontal" or (d.direction not in ("vertical",) and (x1 - x0) >= (y1 - y0))
        cands = _dim_lines_near(c, horiz, ann_all, ch)
        feats = fx if horiz else fy
        k = 0 if horiz else 1
        # union of collinear pieces (a dimension line is broken by its own text / arrowheads)
        spans = []
        for q in cands:
            off = (q.p1[1 - k] + q.p2[1 - k]) / 2
            lo, hi = sorted((q.p1[k], q.p2[k]))
            for sp in spans:
                if abs(sp[0] - off) <= 0.5 * ch and lo <= sp[2] + 3 * ch and hi >= sp[1] - 3 * ch:
                    sp[1], sp[2] = min(sp[1], lo), max(sp[2], hi)
                    break
            else:
                spans.append([off, lo, hi])
        spans = [sp for sp in spans if sp[1] - ch <= c[k] <= sp[2] + ch]  # the label is on it
        spans.sort(key=lambda sp: abs(sp[0] - c[1 - k]))
        done = False
        for off, lo, hi in spans[:3]:
            ends = []
            for v in (lo, hi):
                E = (v, off) if horiz else (off, v)
                f = _ext_feature(E, horiz, ann_all, outline, ch)
                ends.append(f if f is not None else _snap(v, feats, tol))
            sa, sb = ends
            if sa and sb and sb[0] - sa[0] > 2 * ch:
                out.append(Binding(d, "span_x" if horiz else "span_y", [sa[1], sb[1]], sa[0], sb[0],
                                   sb[0] - sa[0], "x" if horiz else "y", anchor=c))
                done = True
                break
        if not done:
            d.status, d.reason = "unbound", "no dimension line with both ends on geometry near the label"
    return out


def _ext_feature(E, horiz: bool, ann: list[Prim], outline: list[Prim], ch: float):
    """Follow the extension line that starts at dimension-line end E (perpendicular to the
    dimension) to the part, and return (coordinate along the dimension, prim) of the outline
    point it reaches: a corner / line end, or a circle or arc centre."""
    k = 0 if horiz else 1
    best = None
    for q in ann:
        dx, dy = abs(q.p2[0] - q.p1[0]), abs(q.p2[1] - q.p1[1])
        perp = dy > 3 * dx if horiz else dx > 3 * dy
        if not perp or q.length < 0.8 * ch:
            continue
        for e1, e2 in ((q.p1, q.p2), (q.p2, q.p1)):
            dk = abs(e1[k] - E[k])
            if dk < 1.5 * ch and abs(e1[1 - k] - E[1 - k]) < 1.2 * ch:
                if best is None or dk < best[2]:
                    best = (e2, q, dk)
    if best is None:
        return None
    F = best[0]
    pts = []
    for i, p in enumerate(outline):
        if p.kind == "line":
            pts += [(p.p1, i), (p.p2, i)]
        else:
            pts.append((p.c, i))
            if p.kind == "arc":
                pts += [(p.p1, i), (p.p2, i)]
    cand = [(abs(q[k] - F[k]) + 0.3 * abs(q[1 - k] - F[1 - k]), q, i) for q, i in pts
            if abs(q[k] - F[k]) < 1.2 * ch and abs(q[1 - k] - F[1 - k]) < 2.5 * ch]
    if not cand:
        # the extension line may meet a long edge's interior: use the edge if it is perpendicular
        for i, p in enumerate(outline):
            if p.kind != "line":
                continue
            par = abs(p.p2[k] - p.p1[k]) < 0.1 * max(1e-6, abs(p.p2[1 - k] - p.p1[1 - k]))
            lo, hi = sorted((p.p1[1 - k], p.p2[1 - k]))
            if par and abs(p.p1[k] - F[k]) < 1.0 * ch and lo - ch <= F[1 - k] <= hi + ch:
                return (p.p1[k] + p.p2[k]) / 2, i
        return None
    _, q, i = min(cand)
    return q[k], i


def _box_dist(p, box) -> float:
    x0, y0, x1, y1 = box
    dx = max(x0 - p[0], 0, p[0] - x1)
    dy = max(y0 - p[1], 0, p[1] - y1)
    return math.hypot(dx, dy)


def _follow_leader(bbox, rot: float, piv, ann: list[Prim], ch: float):
    """From the label, follow connected thin strokes (tail -> knee -> tip); return the far end."""
    corners = [_rot(q, rot, piv) for q in ((bbox[0], bbox[1]), (bbox[2], bbox[1]), (bbox[2], bbox[3]),
                                           (bbox[0], bbox[3]))]
    xs, ys = [q[0] for q in corners], [q[1] for q in corners]
    box = (min(xs), min(ys), max(xs), max(ys))
    start = None
    for q in ann:
        for e1, e2 in ((q.p1, q.p2), (q.p2, q.p1)):
            dd = _box_dist(e1, box)
            if dd < 1.2 * ch and (start is None or dd < start[0]):
                start = (dd, q, e2)
    if start is None:
        return None
    _, cur, end = start
    seen = {id(cur)}
    for _ in range(4):
        nxt = None
        for q in ann:
            if id(q) in seen:
                continue
            for e1, e2 in ((q.p1, q.p2), (q.p2, q.p1)):
                if math.dist(e1, end) < 0.6 * ch:
                    nxt = (q, e2)
                    break
            if nxt:
                break
        if nxt is None:
            break
        seen.add(id(nxt[0]))
        end = nxt[1]
    return end


def consensus(bindings: list[Binding], outlier: float) -> tuple[Scale, list[Binding]]:
    if not bindings:
        return Scale(None, None, "none"), []
    for b in bindings:
        val = b.dim.value if b.kind != "chamfer" else b.dim.value
        b.dim.measured_px = round(b.px, 2)
        b._ratio = val / max(b.px, 1e-9)  # type: ignore[attr-defined]
    # small features (holes, fillets, chamfers) are drawn imprecisely: they do not vote on the
    # scale and are checked with a looser tolerance (still catches misreads such as 30 -> 930)
    big = max(b.px for b in bindings)
    for b in bindings:
        b._small = b.kind in ("arc", "chamfer") or (b.kind == "circle" and b.px < 0.15 * big)  # type: ignore[attr-defined]
    voters = [b for b in bindings if not b._small] or bindings  # type: ignore[attr-defined]
    # Where a vote settled on a scale, the sizes that fit it are the reference. The rest are listed to
    # be reported as outliers; taken into the middle value they could outnumber and reject the winners.
    reference = [b for b in voters if b.agreed] or voters
    med = float(np.median([b._ratio for b in reference]))  # type: ignore[attr-defined]
    good, bad = [], []
    for b in bindings:
        dev = abs(b._ratio / med - 1)  # type: ignore[attr-defined]
        if dev > (0.25 if b._small and b not in voters else outlier):  # type: ignore[attr-defined]
            b.dim.status = "outlier"
            b.dim.reason = f"implies {b._ratio:.4f} mm/px, {dev:.0%} off the consensus {med:.4f}"  # type: ignore[attr-defined]
            bad.append(b)
        else:
            good.append(b)
    # second pass with the inlier median (robust when half are misreads)
    gv = [b for b in good if b in voters]
    if gv:
        med = float(np.median([b._ratio for b in gv]))  # type: ignore[attr-defined]
    xs = [b._ratio for b in gv if b.axis in ("x", "iso")]  # type: ignore[attr-defined]
    ys = [b._ratio for b in gv if b.axis in ("y", "iso")]  # type: ignore[attr-defined]
    has_x = any(b.axis == "x" for b in gv)
    has_y = any(b.axis == "y" for b in gv)
    if has_x and has_y:
        sx, sy = float(np.median(xs)), float(np.median(ys))
        if abs(sx / sy - 1) > 0.12:
            sx = sy = med
            method = "isotropic (per-axis estimates disagreed > 12%)"
        else:
            method = "per-axis median of bound dimensions"
    else:
        sx = sy = med
        method = "isotropic median of bound dimensions"
    for b in good:
        b.dim.status = "bound"
        ref = sx if b.axis == "x" else sy if b.axis == "y" else med
        tol = 0.25 if b._small else outlier  # type: ignore[attr-defined]
        b.dim.confidence = round(max(0.0, 1 - abs(b._ratio / ref - 1) / tol), 2)  # type: ignore[attr-defined]
    return Scale(sx, sy, method, len(good), len(bad)), good


# ---------------------------------------------------------------- exact values


def axis_remap(coords: list[float], cons: list[tuple[float, float, float]], s: float):
    """Monotone 1-D stretch: knots at the distinct feature coordinates; hard constraints
    X(b) - X(a) = value; soft: knot spacing ~ s * drawn spacing. Returns a mapping function."""
    ks = sorted(set(round(v, 3) for v in coords + [a for a, _, _ in cons] + [b for _, b, _ in cons]))
    if len(ks) < 2:
        return lambda v: (v - (ks[0] if ks else 0.0)) * s
    idx = {k: i for i, k in enumerate(ks)}
    n = len(ks)
    rows, rhs, w = [], [], []
    r0 = np.zeros(n)
    r0[0] = 1
    rows.append(r0)
    rhs.append(0.0)
    w.append(1.0)
    for i in range(n - 1):
        r = np.zeros(n)
        r[i + 1], r[i] = 1, -1
        rows.append(r)
        rhs.append(s * (ks[i + 1] - ks[i]))
        w.append(1.0 / max(1.0, s * (ks[i + 1] - ks[i])))
    for a, b, val in cons:
        r = np.zeros(n)
        r[idx[round(b, 3)]] += 1
        r[idx[round(a, 3)]] -= 1
        rows.append(r)
        rhs.append(val)
        w.append(1e4)
    A = np.array(rows) * np.array(w)[:, None]
    X = np.linalg.lstsq(A, np.array(rhs) * np.array(w), rcond=None)[0]
    karr = np.array(ks)

    def f(v: float) -> float:
        v = round(v, 3)
        if v <= karr[0]:
            return float(X[0] + (v - karr[0]) * s)
        if v >= karr[-1]:
            return float(X[-1] + (v - karr[-1]) * s)
        return float(np.interp(v, karr, X))

    return f


# ---------------------------------------------------------------- scale voting


def _candidates(d: Dim, c, outline: list[Prim], ch: float, size: float, fx, fy) -> list[tuple[Binding, float]]:
    """All geometry this dimension could measure, each with a label-proximity score in (0, 1]."""
    out: list[tuple[Binding, float]] = []
    circles = [i for i, p in enumerate(outline) if p.kind == "circle"]
    bx0, by0, bx1, by1 = d.bbox
    vertical_text = (by1 - by0) > 1.3 * (bx1 - bx0)
    if d.kind == "diameter" and not vertical_text:
        for i in circles:
            p = outline[i]
            group = [i]
            if d.count > 1:
                sim = sorted((abs(outline[j].r - p.r) / p.r, j) for j in circles
                             if abs(outline[j].r - p.r) <= 0.4 * p.r)
                group = [j for _, j in sim[:d.count]]
            rim = abs(math.dist(c, p.c) - p.r)
            out.append((Binding(d, "circle", group, px=2 * p.r, anchor=c), 1 / (1 + rim / (4 * ch))))
    if d.kind == "radius":
        for i, p in enumerate(outline):
            if p.kind == "arc":
                rim = abs(math.dist(c, p.c) - p.r)
                out.append((Binding(d, "arc", [i], px=p.r, anchor=c), 1 / (1 + rim / (4 * ch))))
    if d.kind == "linear" or (d.kind == "diameter" and vertical_text):
        wide = (bx1 - bx0) >= (by1 - by0)
        horiz = d.direction == "horizontal" or (d.direction != "vertical" and not vertical_text and wide)
        k = 0 if horiz else 1
        feats = [(v, i) for v, i, st in (fx if horiz else fy) if st >= 1]
        feats = sorted(set((round(v, 1), i) for v, i in feats))
        for a in range(len(feats)):
            for b in range(a + 1, len(feats)):
                va, ia = feats[a]
                vb, ib = feats[b]
                if vb - va < 2 * ch:
                    continue
                mid = (va + vb) / 2
                if abs(mid - c[k]) > 0.25 * (vb - va) + 2 * ch:
                    continue  # a dimension's text sits near the middle of what it measures
                prox = 1 / (1 + abs(mid - c[k]) / (2 * ch))
                out.append((Binding(d, "span_x" if horiz else "span_y", [ia, ib], va, vb, vb - va,
                                    "x" if horiz else "y", anchor=c), prox))
    return out


def bind(dims: list[Dim], outline: list[Prim], ann: list[Prim], ch: float, size: float,
         rot: float, piv, light_segs_page: list[tuple[float, float, float, float]],
         notes: list[str] | None = None) -> list[Binding]:
    """Local first choices + a scale vote: the mm-per-px on which most written dimensions agree
    with some drawn geometry wins; each dimension then takes its best candidate at that scale."""
    notes = notes if notes is not None else []
    pref = bind_preferred(dims, outline, ann, ch, size, rot, piv, light_segs_page)
    fx, fy = _features(outline, ch)
    per: dict[int, list[tuple[Binding, float]]] = {}
    for b in pref:
        per.setdefault(id(b.dim), []).append((b, 2.0))  # local evidence counts double
    for d in dims:
        if d.status == "rejected" or d.bbox is None or d.kind in ("pcd", "chamfer", "angle"):
            continue
        c = _label_center(d, rot, piv)
        cands = sorted(_candidates(d, c, outline, ch, size, fx, fy), key=lambda t: -t[1])
        per.setdefault(id(d), []).extend(cands[:150])  # bounded: dense sheets have many features
    if not per:
        return pref
    big = max((b.px for lst in per.values() for b, _ in lst), default=1.0)

    def tol_of(b: Binding) -> float:
        return 0.12 if (b.kind in ("arc", "chamfer") or (b.kind == "circle" and b.px < 0.15 * big)) else 0.03

    hyps = sorted({round(math.log(b.dim.value / b.px), 4) for lst in per.values() for b, _ in lst
                   if b.px > 0 and tol_of(b) < 0.05 and b.dim.value > 0})
    # When several different sizes, each traced along its own dimension line, already agree, that
    # agreement decides: with many features some other scale can "fit" more sizes by coincidence.
    traced = {(b.dim.value, round(b.a), round(b.b), round(b.px)): b.dim.value / b.px
              for b in pref if b.kind in ("span_x", "span_y", "circle") and b.px > 0}
    def cluster(values):  # the largest group within 3% of one of its members
        return max(([r for r in values if abs(r / r1 - 1) <= 0.03] for r1 in values), key=len, default=[])

    agreed = cluster(list(traced.values()))
    rival = cluster([r for r in traced.values() if r not in agreed])
    if len(agreed) >= 3 and len(agreed) >= 2 * len(rival):
        centre = float(np.median(agreed))
        hyps = [h for h in hyps if abs(math.exp(h) / centre - 1) <= 0.03] or hyps
    best = None
    for h in hyps:
        r0 = math.exp(h)
        n = 0
        prox = 0.0
        for lst in per.values():
            ok = [w for b, w in lst if abs(b.dim.value / b.px / r0 - 1) <= tol_of(b)]
            if ok:
                n += 1
                prox += max(ok)
        key = (n, prox)
        if best is None or key > best[0]:
            best = (key, r0)
    out: list[Binding] = []
    if best is None or best[0][0] < 2:
        notes.append("scale vote inconclusive (fewer than 2 dimensions agree): local bindings kept")
        return pref
    r0 = best[1]
    for d in dims:
        lst = per.get(id(d))
        if not lst:
            continue
        ok = [(w, b) for b, w in lst if abs(b.dim.value / b.px / r0 - 1) <= tol_of(b)]
        if ok:
            w, b = max(ok, key=lambda t: t[0])
            b.agreed = True
            d.status, d.reason = "read", ""
            if b.kind == "circle" and d.count > 1 and len(b.prims) != d.count:
                d.reason = f"label says {d.count}x, {len(b.prims)} similar circles found"
            out.append(b)
        else:
            # keep the local choice so consensus reports it as an outlier with its numbers
            loc = [b for b, w in lst if w == 2.0]
            if loc:
                out.append(loc[0])
            elif d.status == "read":
                d.status, d.reason = "unbound", "no drawn geometry matches this value at the voted scale"
    # pcd / chamfer use their local choice
    out += [b for b in pref if b.dim.kind in ("pcd", "chamfer")]
    notes.append(f"scale vote: {best[0][0]} of {len(per)} dimensions agree at {r0:.4f} mm/px")
    return out
