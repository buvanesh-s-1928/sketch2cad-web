"""Hand-drawn clean-up: turn wobbly strokes into the clean geometry the sketch intends.

Steps (all in page pixels, y down; nothing here invents a feature, it only regularises what was
drawn, and every change larger than a tolerance is flagged):

1. thin / light strokes -> annotation (dimension, extension and leader lines), by stroke width and
   darkness against the outline's (drafting convention: dimension lines are drawn thin);
2. barely-curved "arcs" (wobble) -> lines;
3. co-circular pieces -> one circle (>= 300 deg coverage), doubled loops -> one circle;
4. collinear / retraced lines -> one line;
5. residual rotation of the whole drawing removed, near horizontal / vertical lines snapped
   (test_dev `solver.snap_to_orthogonal`, `merge_collinear_segments` ideas);
6. corners closed: endpoints within 2% of the drawing size meet at the lines' intersection
   (overshoots trimmed, gaps closed), lines end exactly on arcs they touch;
7. holes of nearly equal size made equal (a pattern of holes is drawn with one size in mind).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .gtools import fit_circle_taubin, fit_line, line_line_intersection
from .rejoin import rejoin
from .vectorize import Prim, dp_eps


@dataclass
class Cleaned:
    outline: list[Prim]
    annotation: list[Prim]  # thin strokes: dimension / extension / leader lines
    rotation_deg: float  # rotation applied about `pivot` (page px) to straighten the drawing
    pivot: tuple[float, float]
    size: float
    notes: list[str] = field(default_factory=list)


def _wmedian(v: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, 0.5 * c[-1])])


def classify_strokes(prims: list[Prim], notes: list[str], is_annotation=None,
                     dimension_sets=None) -> tuple[list[Prim], list[Prim]]:
    """`_split_strokes`, then also move to annotation the strokes that `dimension_sets(prims, thin)`
    finds arranged as a dimension line, extension lines or a leader (a rule that needs no second pen;
    `thin` are the lines the pen rules have already taken)."""
    out, ann = _split_strokes(prims, notes, is_annotation)
    found = dimension_sets(prims, ann) if dimension_sets is not None else None
    if found is None or not found.any():
        return out, ann
    flagged = {id(p) for p, f in zip(prims, found) if f}
    for p in out:
        if id(p) in flagged:
            p.layer = "DIM"
            if p.kind == "line":
                ann.append(p)
    return [p for p in out if id(p) not in flagged], ann


def _split_strokes(prims: list[Prim], notes: list[str],
                   is_annotation=None) -> tuple[list[Prim], list[Prim]]:
    """Split strokes into outline vs annotation. With a stroke classifier (`is_annotation(prims)`
    -> bool per stroke) it decides from drafting cues; otherwise only thin / light lines are
    annotation. Reference = the length-weighted upper-quartile stroke of all curves and long lines
    (outlines dominate length)."""
    if len(prims) < 3:
        return prims, []
    mask = is_annotation(prims) if is_annotation is not None else None
    if mask is not None:
        out, ann = [], []
        for p, a in zip(prims, mask):
            if not a:
                out.append(p)
                continue
            p.layer = "DIM"
            if p.kind == "line":
                ann.append(p)
        n = int(np.sum(mask))
        if n:
            notes.append(f"{n} strokes recognised as dimension / extension / leader / centre lines")
        return out, ann
    L = np.array([p.length for p in prims])
    W = np.array([p.width for p in prims])
    D = np.array([p.dark for p in prims])
    curve = np.array([p.kind != "line" for p in prims])
    ref_mask = curve | (L >= np.percentile(L, 60))
    ref_w = _wmedian(W[ref_mask], L[ref_mask])
    ref_d = _wmedian(D[ref_mask], L[ref_mask]) if D.any() else 0.0
    out, ann = [], []
    for p in prims:
        thin = p.width < 0.72 * ref_w
        light = ref_d > 0 and p.dark < 0.75 * ref_d
        if p.kind == "line" and ((thin and light) or (ref_d > 0 and p.dark < 0.55 * ref_d)):
            p.layer = "DIM"
            ann.append(p)
        else:
            out.append(p)
    if ann:
        notes.append(f"{len(ann)} thin/light strokes treated as dimension/annotation lines "
                     f"(outline stroke ~{ref_w:.1f} px, darkness {ref_d:.0f})")
    return out, ann


def _refit_line(p: Prim) -> Prim:
    c, d, _, rms = fit_line(p.support)
    t = (p.support - c) @ d
    q = Prim("line", tuple(c + d * t.min()), tuple(c + d * t.max()), rmse=rms, layer=p.layer,
             flags=p.flags, support=p.support, width=p.width, dark=p.dark)
    # keep the original direction of travel
    if math.dist(q.p1, p.p1) > math.dist(q.p2, p.p1):
        q.p1, q.p2 = q.p2, q.p1
    return q


def flatten_wobble(prims: list[Prim], size: float) -> list[Prim]:
    out = []
    for p in prims:
        if p.kind == "arc" and (p.sweep_px() < 30 or p.r > 0.8 * size):
            flat = _refit_line(p)
            flat.rim = (*p.c, p.r)
            out.append(flat)
        else:
            out.append(p)
    return out


def merge_circles(prims: list[Prim], notes: list[str], min_sweep: float) -> list[Prim]:
    curves = [p for p in prims if p.kind in ("arc", "circle")]
    rest = [p for p in prims if p.kind == "line"]
    used = [False] * len(curves)
    out: list[Prim] = []
    merged = 0
    for i, a in enumerate(curves):
        if used[i]:
            continue
        group = [a]
        used[i] = True
        for j in range(i + 1, len(curves)):
            b = curves[j]
            if used[j]:
                continue
            tol = max(4.0, 0.08 * max(a.r, b.r))
            if math.dist(a.c, b.c) <= tol and abs(a.r - b.r) <= max(4.0, 0.12 * max(a.r, b.r)):
                group.append(b)
                used[j] = True
        if len(group) == 1 and a.kind == "circle":
            out.append(a)
            continue
        pts = np.concatenate([g.support for g in group])
        fit = fit_circle_taubin(pts)
        if fit is None:
            out += group
            continue
        cx, cy, r, rmse = fit
        # only pixels lying on the circle count: the outline of a slot also surrounds a centre, but its
        # pixels are not at one distance from it
        on = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r) <= max(3.0, 0.08 * r)
        ang = np.degrees(np.arctan2(pts[on, 1] - cy, pts[on, 0] - cx)) % 360
        cover = np.unique((ang // 5).astype(int)).size * 5
        if any(g.kind == "circle" for g in group) or (cover >= min_sweep and on.mean() >= 0.9):
            out.append(Prim("circle", c=(cx, cy), r=r, rmse=rmse, support=pts,
                            width=float(np.mean([g.width for g in group])),
                            dark=float(np.mean([g.dark for g in group])),
                            flags=(["closed from arcs"] if cover < 355 and len(group) > 1 else [])))
            merged += len(group) - 1
        else:
            out += group
    if merged:
        notes.append(f"{merged} arc/circle pieces merged into full circles")
    return rest + out


def fix_turned_arcs(prims: list[Prim], notes: list[str], slack: float = 60.0) -> list[Prim]:
    """Joining corners moves an arc's ends; on a small arc an end can pass the middle point that says
    which way round it goes, and it is then drawn the long way, over places with no ink. An arc that
    would sweep far more than the pixels it was fitted to becomes the straight line between its ends."""
    out, turned = [], 0
    for p in prims:
        if p.kind == "arc" and p.support is not None and len(p.support) > 2:
            ang = np.sort(np.degrees(np.arctan2(p.support[:, 1] - p.c[1], p.support[:, 0] - p.c[0])) % 360)
            span = 360.0 - float(np.max(np.diff(np.concatenate([ang, [ang[0] + 360.0]]))))
            if p.sweep_px() > span + slack:
                turned += 1
                if math.dist(p.p1, p.p2) > 1.0:
                    out.append(Prim("line", p.p1, p.p2, rmse=p.rmse, support=p.support, layer=p.layer,
                                    flags=p.flags, width=p.width, dark=p.dark))
                continue
        out.append(p)
    if turned:
        notes.append(f"{turned} small curves that would have been drawn the long way round were straightened")
    return out


def capped(value: float, chars: float, char_height: float) -> float:
    """A tolerance proportional to the drawing size, but never more than `chars` character heights
    (0 = no cap). On a sheet holding several views the whole drawing is far larger than any one part,
    and a share of it bridges gaps and swallows edges that have nothing to do with each other."""
    return value if chars <= 0 else min(value, chars * (char_height or 20.0))


def merge_collinear(lines: list[Prim], join: float) -> list[Prim]:
    lines = list(lines)
    i = 0
    while i < len(lines):
        j = i + 1
        while j < len(lines):
            a, b = lines[i], lines[j]
            da = np.subtract(a.p2, a.p1)
            db = np.subtract(b.p2, b.p1)
            la, lb = np.hypot(*da), np.hypot(*db)
            ok = la > 1e-6 and lb > 1e-6 and abs(da @ db) / (la * lb) >= math.cos(math.radians(6))
            if ok:
                u = da / la
                ta = sorted([0.0, la])
                tb = sorted([(np.subtract(b.p1, a.p1)) @ u, (np.subtract(b.p2, a.p1)) @ u])
                ok = max(tb[0] - ta[1], ta[0] - tb[1]) <= join
            if ok:
                sup = np.concatenate([a.support, b.support])
                _c, _d, mx, _rms = fit_line(sup)
                span = max(ta[1], tb[1]) - min(ta[0], tb[0])
                ok = mx <= max(5.0, 0.6 * (a.width + b.width), 0.008 * span)
                # The gap above is measured only along the pieces. Two short ones lying side by side,
                # far apart, would still fit a line running across from one to the other.
                along = da / la if la >= lb else db / lb
                step = (np.add(b.p1, b.p2) - np.add(a.p1, a.p2)) / 2
                aside = abs(float(step[0] * along[1] - step[1] * along[0]))
                ok = ok and aside <= max(5.0, 0.6 * (a.width + b.width), 0.008 * span)
            if ok:
                m = Prim("line", support=sup, layer=a.layer, width=max(a.width, b.width),
                         dark=max(a.dark, b.dark), flags=a.flags + b.flags)
                lines[i] = _refit_line(m)
                del lines[j]
                if len(lines) <= 400:
                    i, j = 0, 1  # rescan all pairs: a merged line may now reach others
                else:
                    j = i + 1  # dense sheets: local rescan only (bounded runtime)
            else:
                j += 1
        i += 1
    return lines


def _rotate(p: Prim, R: np.ndarray, piv: np.ndarray) -> Prim:
    f = lambda q: tuple(R @ (np.asarray(q) - piv) + piv)  # noqa: E731
    p.p1, p.p2, p.c, p.pm = f(p.p1), f(p.p2), f(p.c), f(p.pm)
    if p.support is not None:
        p.support = (p.support - piv) @ R.T + piv
    return p


def straighten(prims: list[Prim], notes: list[str]) -> tuple[float, np.ndarray]:
    lines = [p for p in prims if p.kind == "line" and p.length > 20]
    if not lines:
        return 0.0, np.zeros(2)
    res, w = [], []
    for p in lines:
        a = math.degrees(math.atan2(p.p2[1] - p.p1[1], p.p2[0] - p.p1[0]))
        r = (a + 45) % 90 - 45
        res.append(r)
        w.append(p.length)
    res, w = np.array(res), np.array(w)
    near = np.abs(res) < 2.5
    if w[near].sum() < 0.4 * w.sum():
        return 0.0, np.zeros(2)
    rot = _wmedian(res[near], w[near])
    pts = np.concatenate([p.support for p in prims])
    piv = pts.mean(axis=0)
    if abs(rot) < 0.1:
        return 0.0, piv
    t = math.radians(-rot)
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    for p in prims:
        _rotate(p, R, piv)
    notes.append(f"drawing straightened by {-rot:.2f} deg")
    return -rot, piv


def snap_orthogonal(lines: list[Prim], tol_deg: float) -> int:
    n = 0
    for p in lines:
        dx, dy = p.p2[0] - p.p1[0], p.p2[1] - p.p1[1]
        a = abs(math.degrees(math.atan2(dy, dx))) % 180
        if min(a, 180 - a) <= tol_deg:
            y = (p.p1[1] + p.p2[1]) / 2
            p.p1, p.p2 = (p.p1[0], y), (p.p2[0], y)
            n += 1
        elif abs(a - 90) <= tol_deg:
            x = (p.p1[0] + p.p2[0]) / 2
            p.p1, p.p2 = (x, p.p1[1]), (x, p.p2[1])
            n += 1
    return n


def merge_axis_pieces(lines: list[Prim], join: float, size: float,
                      across: float | None = None) -> tuple[list[Prim], int]:
    """A long hand-drawn edge comes out as several snapped pieces at slightly different heights
    (correlated wobble). Horizontal (vertical) pieces that overlap or nearly touch along their axis
    and lie within ~1.5% of the drawing size across it are one edge: merged at the
    length-weighted position."""
    def axis(p):
        if abs(p.p1[1] - p.p2[1]) < 1e-6:
            return 0
        if abs(p.p1[0] - p.p2[0]) < 1e-6:
            return 1
        return None

    tol = max(6.0, 0.015 * size if across is None else across)
    lines = list(lines)
    merged = 0
    changed = True
    while changed:
        changed = False
        for i in range(len(lines)):
            a = lines[i]
            ax = axis(a)
            if ax is None:
                continue
            k = ax  # coordinate along the line
            for j in range(i + 1, len(lines)):
                b = lines[j]
                if axis(b) != ax:
                    continue
                if abs(a.p1[1 - k] - b.p1[1 - k]) > tol:
                    continue
                alo, ahi = sorted((a.p1[k], a.p2[k]))
                blo, bhi = sorted((b.p1[k], b.p2[k]))
                gap = max(blo - ahi, alo - bhi)
                if gap > join:
                    continue
                la, lb = a.length, b.length
                pos = (a.p1[1 - k] * la + b.p1[1 - k] * lb) / max(la + lb, 1e-9)
                lo, hi = min(alo, blo), max(ahi, bhi)
                p1 = [0.0, 0.0]
                p2 = [0.0, 0.0]
                p1[k], p2[k], p1[1 - k], p2[1 - k] = lo, hi, pos, pos
                lines[i] = Prim("line", tuple(p1), tuple(p2), layer=a.layer,
                                support=np.concatenate([a.support, b.support]),
                                width=max(a.width, b.width), dark=max(a.dark, b.dark), flags=a.flags + b.flags)
                del lines[j]
                merged += 1
                changed = True
                break
            if changed:
                break
    return lines, merged


def _proj_on_line(q, p: Prim):
    a = np.asarray(p.p1)
    d = np.subtract(p.p2, p.p1)
    L2 = d @ d
    t = ((np.asarray(q) - a) @ d) / L2 if L2 > 1e-12 else 0.0
    return tuple(a + d * t), t


def close_corners(prims: list[Prim], join: float, notes: list[str], of_length: float = 0.0) -> None:
    """Endpoints within `join` of each other meet: line-line at the intersection of the infinite
    lines, line-arc at the arc's end point projected onto the line. Dangling line ends near another
    line's body are extended / trimmed to it (T-junctions)."""
    ends = []  # (prim index, which end 1|2, point)
    for i, p in enumerate(prims):
        if p.kind in ("line", "arc"):
            ends += [(i, 1, p.p1), (i, 2, p.p2)]
    n = len(ends)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    # how far each primitive's ends may move: `of_length` limits it to a share of its own length, so
    # a short edge (a slot end, a small step) is not dragged somewhere else
    reach = [join if of_length <= 0 else min(join, max(4.0, of_length * p.length)) for p in prims]
    for a in range(n):
        for b in range(a + 1, n):
            if ends[a][0] != ends[b][0] and math.dist(ends[a][2], ends[b][2]) <= min(reach[ends[a][0]],
                                                                                    reach[ends[b][0]]):
                parent[find(a)] = find(b)
    clusters: dict[int, list[int]] = {}
    for k in range(n):
        clusters.setdefault(find(k), []).append(k)
    moved = 0
    for ks in clusters.values():
        members = [ends[k] for k in ks]
        if len(members) < 2:
            continue
        lines = [m for m in members if prims[m[0]].kind == "line"]
        arcs = [m for m in members if prims[m[0]].kind == "arc"]
        if arcs:
            target = np.mean([m[2] for m in arcs], axis=0)
            for i, which, _ in arcs:
                p = prims[i]
                # move the arc end onto the circle at the target's angle
                ang = math.atan2(target[1] - p.c[1], target[0] - p.c[0])
                q = (p.c[0] + p.r * math.cos(ang), p.c[1] + p.r * math.sin(ang))
                if which == 1:
                    p.p1 = q
                else:
                    p.p2 = q
                target = np.asarray(q)
            for i, which, _ in lines:
                q, _t = _proj_on_line(target, prims[i])
                if which == 1:
                    prims[i].p1 = q
                else:
                    prims[i].p2 = q
                moved += 1
            continue
        # lines only: least-squares intersection of the infinite lines
        A, bvec = [], []
        for i, _, _ in lines:
            p = prims[i]
            d = np.subtract(p.p2, p.p1)
            L = np.hypot(*d)
            if L < 1e-9:
                continue
            nrm = np.array([-d[1], d[0]]) / L
            A.append(nrm)
            bvec.append(nrm @ np.asarray(p.p1))
        A = np.array(A)
        if len(A) < 2 or np.linalg.matrix_rank(A, tol=0.2) < 2:
            target = np.mean([m[2] for m in lines], axis=0)
        else:
            target = np.linalg.lstsq(A, np.array(bvec), rcond=None)[0]
            if max(math.dist(target, m[2]) for m in lines) > 2 * join:
                target = np.mean([m[2] for m in lines], axis=0)
        for i, which, _ in lines:
            # each line keeps its own direction: its end goes to the target's projection on it
            q, _t = _proj_on_line(target, prims[i])
            if which == 1:
                prims[i].p1 = q
            else:
                prims[i].p2 = q
            moved += 1
    # T-junctions: a free line end near another line's body
    deg = {}
    for ks in clusters.values():
        for k in ks:
            deg[(ends[k][0], ends[k][1])] = len(ks)
    lines_idx = [i for i, p in enumerate(prims) if p.kind == "line"]
    for i in lines_idx:
        p = prims[i]
        for which in (1, 2):
            if deg.get((i, which), 1) > 1:
                continue
            e = p.p1 if which == 1 else p.p2
            for j in lines_idx:
                if j == i:
                    continue
                q = prims[j]
                hit = line_line_intersection(p.p1, p.p2, q.p1, q.p2)
                if hit is None:
                    continue
                pt, _t1, t2 = hit
                if -0.02 <= t2 <= 1.02 and math.dist(pt, e) <= reach[i]:
                    if which == 1:
                        p.p1 = pt
                    else:
                        p.p2 = pt
                    moved += 1
                    break
    if moved:
        notes.append(f"{moved} line ends joined at corners / T-junctions")


def equalize_holes(prims: list[Prim], notes: list[str]) -> None:
    circles = sorted([p for p in prims if p.kind == "circle"], key=lambda p: p.r)
    groups: list[list[Prim]] = []
    for c in circles:
        if groups and abs(c.r - np.median([g.r for g in groups[-1]])) <= 0.10 * c.r:
            groups[-1].append(c)
        else:
            groups.append([c])
    for g in groups:
        if len(g) >= 2:
            r = float(np.median([c.r for c in g]))
            for c in g:
                if abs(c.r - r) > 0.5:
                    c.flags.append(f"radius equalised with {len(g) - 1} similar holes")
                c.r = r
    k = sum(len(g) for g in groups if len(g) >= 2)
    if k:
        notes.append(f"{k} circles in {sum(1 for g in groups if len(g) >= 2)} equal-size groups")


def drop_text_loops(prims: list[Prim], text_boxes, ch: float, notes: list[str], value_boxes=None) -> list[Prim]:
    """A small loop standing in a row (or column) of lettering is an O or a 0, not a hole; so is one
    inside a value the reader found, when it is small for that value's box. Boxes are (x, y, w, h)."""

    def in_lettering(p: Prim) -> bool:
        if 2 * p.r <= 1.4 * ch:
            for x, y, w, h in text_boxes or []:
                row = h <= 2 * ch and x - ch <= p.c[0] <= x + w + ch and y - 0.2 * ch <= p.c[1] <= y + h + 0.2 * ch
                column = (w <= 2 * ch and h > 1.5 * w  # vertical text runs down the page
                          and x - 0.2 * ch <= p.c[0] <= x + w + 0.2 * ch and y - ch <= p.c[1] <= y + h + ch)
                if row or column:
                    return True
        return any(x <= p.c[0] <= x + w and y <= p.c[1] <= y + h and 2 * p.r <= min(1.4 * ch, 0.8 * min(w, h))
                   for x, y, w, h in value_boxes or [])

    out = [p for p in prims if not (p.kind == "circle" and in_lettering(p))]
    if len(out) < len(prims):
        notes.append(f"{len(prims) - len(out)} letter loops removed from the geometry (not holes)")
    return out


def drop_label_ink(prims: list[Prim], boxes, ch: float, notes: list[str]) -> list[Prim]:
    """Strokes lying mostly inside a label's box (from the reader) are leftover text, when they are
    short enough to be lettering. A reader's box is often large enough to take in the line beside the
    value, which may be a part edge."""
    if not boxes:
        return prims
    out, n = [], 0
    for p in prims:
        sp = p.support
        inside = np.zeros(len(sp), bool)
        for x0, y0, w, h in boxes:
            m = 0.3 * ch
            inside |= (sp[:, 0] >= x0 - m) & (sp[:, 0] <= x0 + w + m) & (sp[:, 1] >= y0 - m) & (sp[:, 1] <= y0 + h + m)
        if inside.mean() > 0.6 and p.kind != "circle" and p.length <= 3 * ch:
            n += 1
            continue
        out.append(p)
    if n:
        notes.append(f"{n} strokes inside dimension labels removed (text remnants)")
    return out


def centre_lines(outline: list[Prim], notes: list[str]) -> tuple[list[Prim], list[Prim]]:
    """Straight lines along an axis through a circle's (or arc's) centre that run past its rim on both
    sides are centre lines, not edges. A centre line drawn in the part's own pen is cut by the ring it
    crosses and by its dashes, so the lines lying along the axis count together: the row is taken when
    it reaches past the rim on both sides and covers at least half of the stretch across the circle
    (the two halves of an edge broken by a notch do not cover it)."""
    curves = [p for p in outline if p.kind in ("circle", "arc")]
    lines = [p for p in outline if p.kind == "line" and p.length >= 1.0]
    centre: set[int] = set()
    for c in curves:
        ctr, r = np.array(c.c, float), c.r
        tol = max(3.0, 0.12 * r)
        for seed in lines:
            if id(seed) in centre or math.dist(_proj_on_line(c.c, seed)[0], c.c) > tol:
                continue
            u = (np.array(seed.p2, float) - seed.p1) / seed.length
            n = np.array([-u[1], u[0]])
            row = []
            for p in lines:
                a, b = np.array(p.p1, float) - ctr, np.array(p.p2, float) - ctr
                far = max(abs(a @ u), abs(b @ u))
                if abs(a @ n) <= tol + 0.02 * far and abs(b @ n) <= tol + 0.02 * far:  # both ends on the axis
                    row.append((float(min(a @ u, b @ u)), float(max(a @ u, b @ u)), p))
            if min(s for s, _, _ in row) > -0.9 * r or max(e for _, e, _ in row) < 0.9 * r:
                continue
            covered, reach = 0.0, -r
            for s0, e0, _ in sorted(row, key=lambda t: t[0]):  # union of the stretches inside the circle
                s0, e0 = max(s0, reach), min(e0, r)
                if e0 > s0:
                    covered += e0 - s0
                    reach = e0
            if covered >= 0.5 * 2 * r:
                centre |= {id(p) for _, _, p in row}
    keep, cen = [], []
    for p in outline:
        if id(p) in centre:
            p.layer = "CENTER"
            cen.append(p)
        else:
            keep.append(p)
    if cen:
        notes.append(f"{len(cen)} lines through circle centres moved to the CENTER layer")
    return keep, cen


def drop_islands(outline: list[Prim], size: float, notes: list[str], longest: float | None = None) -> list[Prim]:
    """Small clusters of strokes not connected to the part (arrowheads, stray marks)."""
    items = [p for p in outline if p.kind != "circle"]
    n = len(items)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            a, b = items[i], items[j]
            if min(math.dist(x, y) for x in (a.p1, a.p2) for y in (b.p1, b.p2)) < 3.0:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    drop = set()
    for g in groups.values():
        if sum(items[i].length for i in g) < (0.06 * size if longest is None else longest):
            drop.update(id(items[i]) for i in g)
    if drop:
        notes.append(f"{len(drop)} small stray strokes not connected to the part removed")
    return [p for p in outline if id(p) not in drop]


def concentric(outline: list[Prim], notes: list[str], min_sweep: float = 120.0) -> None:
    """A hole drawn inside a boss/end arc is meant to be concentric with it. A boss wraps round its
    hole; a corner fillet of 90 degrees merely passes near one, so arcs sweeping less than `min_sweep`
    degrees keep the centre they were fitted with."""
    n = 0
    for c in [p for p in outline if p.kind == "circle"]:
        for a in [p for p in outline if p.kind == "arc" and p.sweep_px() >= min_sweep]:
            if a.r > c.r and math.dist(a.c, c.c) <= 0.25 * a.r:
                a.c = c.c
                d = np.hypot(a.support[:, 0] - c.c[0], a.support[:, 1] - c.c[1])
                a.r = float(np.median(d))
                for attr in ("p1", "p2", "pm"):
                    q = getattr(a, attr)
                    ang = math.atan2(q[1] - c.c[1], q[0] - c.c[0])
                    setattr(a, attr, (c.c[0] + a.r * math.cos(ang), c.c[1] + a.r * math.sin(ang)))
                a.flags.append("made concentric with the hole inside it")
                n += 1
    if n:
        notes.append(f"{n} arcs made concentric with their holes")


def _tangents(c1, r1, c2, r2):
    dx, dy = c2[0] - c1[0], c2[1] - c1[1]
    d = math.hypot(dx, dy)
    out = []
    for kind in ("outer", "inner"):
        k = (r1 - r2) if kind == "outer" else (r1 + r2)
        if d <= abs(k) + 1e-9:
            continue
        al, be = math.atan2(dy, dx), math.acos(k / d)
        sg = 1 if kind == "outer" else -1
        for s_ in (1, -1):
            nx, ny = math.cos(al + s_ * be), math.sin(al + s_ * be)
            out.append(((c1[0] + r1 * nx, c1[1] + r1 * ny), (c2[0] + sg * r2 * nx, c2[1] + sg * r2 * ny)))
    return out


def tangent_lines(outline: list[Prim], join: float, notes: list[str]) -> None:
    """A line running from one arc to another is drawn as their common tangent: make it exact
    and end the arcs at the tangent points."""
    arcs = [p for p in outline if p.kind == "arc"]
    n = 0
    for ln in [p for p in outline if p.kind == "line"]:
        ends = []
        for e in (ln.p1, ln.p2):
            best = None
            for a in arcs:
                dd = min(math.dist(e, a.p1), math.dist(e, a.p2))
                if dd <= 1.5 * join and (best is None or dd < best[0]):
                    best = (dd, a)
            ends.append(best[1] if best else None)
        a1, a2 = ends
        if a1 is None or a2 is None or a1 is a2:
            continue
        cand = _tangents(a1.c, a1.r, a2.c, a2.r)
        if not cand:
            continue
        t1, t2 = min(cand, key=lambda t: math.dist(t[0], ln.p1) + math.dist(t[1], ln.p2))
        if math.dist(t1, ln.p1) > 2 * join or math.dist(t2, ln.p2) > 2 * join:
            continue
        ang_drawn = math.atan2(ln.p2[1] - ln.p1[1], ln.p2[0] - ln.p1[0])
        ang_tan = math.atan2(t2[1] - t1[1], t2[0] - t1[0])
        if abs((ang_tan - ang_drawn + math.pi) % (2 * math.pi) - math.pi) > math.radians(10):
            continue  # the tangent would change the drawn line: not the same line
        for a, t in ((a1, t1), (a2, t2)):
            if math.dist(a.p1, t) <= math.dist(a.p2, t):
                a.p1 = t
            else:
                a.p2 = t
        ln.p1, ln.p2 = t1, t2
        ln.flags.append("made tangent to both arcs")
        n += 1
    if n:
        notes.append(f"{n} lines made exactly tangent to the arcs they join")


def beautify(prims: list[Prim], cfg: dict, char_height: float,
             label_boxes: list[tuple[float, float, float, float]] | None = None,
             is_annotation=None, text_boxes=None, dimension_sets=None) -> Cleaned:
    bcfg = cfg["beautify"]
    notes: list[str] = []
    if not prims:
        return Cleaned([], [], 0.0, (0.0, 0.0), 1.0, ["no geometry found"])
    pts = np.concatenate([p.support for p in prims])
    size = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
    join = max(6.0, capped(bcfg["join_frac"] * size, bcfg.get("join_cap_chars", 0), char_height))

    traced = prims
    prims = drop_label_ink(prims, label_boxes, char_height or 20.0, notes)
    prims = drop_text_loops(prims, [*(text_boxes or []), *(label_boxes or [])], char_height or 20.0, notes,
                            label_boxes)
    prims = flatten_wobble(prims, size)
    outline, ann = classify_strokes(prims, notes, is_annotation, dimension_sets)
    if bcfg.get("rejoin", False):  # a flattened arc keeps its pixels, so strokes are told apart by those
        kept = {id(p.support) for p in outline}
        outline = rejoin(outline, [p for p in traced if id(p.support) not in kept], size, notes,
                         min_tol=dp_eps(cfg.get("vectorize", {}), size))
    outline = merge_circles(outline, notes, bcfg["circle_min_sweep"])
    lines = [p for p in outline if p.kind == "line"]
    curves = [p for p in outline if p.kind != "line"]
    lines = merge_collinear(lines, join)
    ann = merge_collinear(ann, join)
    outline = lines + curves
    rot, piv = straighten(outline + ann, notes)
    lines = merge_collinear(lines, join)
    ann = merge_collinear(ann, join)
    k = snap_orthogonal(lines, bcfg["snap_deg"]) + snap_orthogonal(ann, bcfg["snap_deg"])
    if k:
        notes.append(f"{k} lines snapped to horizontal/vertical")
    across = capped(0.015 * size, bcfg.get("across_cap_chars", 0), char_height)
    lines, km = merge_axis_pieces(lines, join, size, across)
    if km:
        notes.append(f"{km} wavy edge pieces merged into straight edges")
    outline = lines + curves
    close_corners(outline, join, notes, bcfg.get("join_of_length", 0))
    # drop crumbs: very short outline lines with a free end
    min_len = max(capped(0.02 * size, bcfg.get("crumb_cap_chars", 0), char_height), 1.0 * char_height)
    keep = []
    dropped = 0
    def connected(e, me) -> bool:
        return any(q is not me and q.kind != "circle" and min(math.dist(e, q.p1), math.dist(e, q.p2)) < 1.5
                   for q in outline)

    for p in outline:
        if p.kind == "line" and (p.length < 1.0 or (p.length < min_len and not (
                connected(p.p1, p) and connected(p.p2, p)))):
            dropped += 1
            continue
        keep.append(p)
    if dropped:
        notes.append(f"{dropped} very short strokes dropped (< {min_len:.0f} px)")
    outline = keep
    outline, cen = centre_lines(outline, notes)
    outline = drop_islands(outline, size, notes, capped(0.06 * size, bcfg.get("island_cap_chars", 0), char_height))
    equalize_holes(outline, notes)
    concentric(outline, notes, bcfg.get("concentric_min_sweep", 120.0))
    tangent_lines(outline, join, notes)
    outline = fix_turned_arcs(outline, notes)
    return Cleaned(outline, ann + cen, rot, tuple(piv), size, notes)
