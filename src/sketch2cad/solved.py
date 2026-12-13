"""Run the constraint solver on a traced drawing and turn its answer into a `Drawing` (mm, y up).

The pipeline's cleaned outline is in straightened page pixels, y down; the solver wants y up. The
labels' boxes are in page pixels before the straightening rotation (as in `bind`). Nothing here
looks at what the shape is.
"""

from __future__ import annotations

import math
from typing import Any

from .bind import _rot
from .export import DimOut, Drawing
from .geometry import Arc, Circle, Line
from .gtools import ccw_arc_through
from .read import Dim
from .solve import InArc, InLabel, InLine, Options, Solution, solve
from .vectorize import Prim

KINDS = ("linear", "diameter", "radius")


def _label_axis(d: Dim, anchor, box) -> str:
    """h: the size is measured along x. The reader's direction when it gave one; otherwise the text's own
    shape (tall: vertical) and the side of the part it stands on (above/below: horizontal)."""
    if d.direction.startswith("horiz"):
        return "h"
    if d.direction.startswith("vert"):
        return "v"
    if d.bbox:
        w, h = d.bbox[2] - d.bbox[0], d.bbox[3] - d.bbox[1]
        if h > 1.6 * w:
            return "v"
    if anchor is not None and box is not None:
        ox = max(box[0] - anchor[0], anchor[0] - box[2], 0.0)
        oy = max(box[1] - anchor[1], anchor[1] - box[3], 0.0)
        return "v" if ox > oy else "h"
    return "h"


def _dimension_span(d: Dim, anchor, axis: str, annotation: list[Prim]) -> tuple[float, float] | None:
    """Where the dimension line carrying this label runs along its axis (solver coordinates, y up).
    The line is the straight annotation stroke along the axis that passes closest beside the text; the
    pieces the text breaks it into are joined. Its ends are where the size is measured from and to."""
    if anchor is None or not d.bbox:
        return None
    ts = max(8.0, min(d.bbox[2] - d.bbox[0], d.bbox[3] - d.bbox[1]))  # text height
    tl = max(d.bbox[2] - d.bbox[0], d.bbox[3] - d.bbox[1])  # text length
    segs = []
    for p in annotation:
        if p.kind != "line":
            continue
        (x1, y1), (x2, y2) = (p.p1[0], -p.p1[1]), (p.p2[0], -p.p2[1])
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        if L < 1.0:
            continue
        if axis == "h" and abs(dy) <= 0.12 * L:
            segs.append((min(x1, x2), max(x1, x2), (y1 + y2) / 2))
        elif axis == "v" and abs(dx) <= 0.12 * L:
            segs.append((min(y1, y2), max(y1, y2), (x1 + x2) / 2))
    if not segs:
        return None
    along, across = (anchor[0], anchor[1]) if axis == "h" else (anchor[1], anchor[0])
    best, bd = None, None
    for lo, hi, off in segs:
        if along < lo - 1.5 * tl or along > hi + 1.5 * tl:
            continue
        gap = abs(off - across)
        if gap > 3.0 * ts:
            continue
        key = (gap, -(hi - lo))
        if bd is None or key < bd:
            best, bd = (lo, hi, off), key
    if best is None:
        return None
    off0 = best[2]
    pieces = sorted((lo, hi) for lo, hi, off in segs if abs(off - off0) <= max(3.0, 0.4 * ts))
    lo, hi = best[0], best[1]
    grew = True
    while grew:
        grew = False
        for a, b in pieces:
            if (a < lo and a >= lo - 1.6 * tl - ts) or (b > hi and b <= hi + 1.6 * tl + ts) or (a < lo and b > lo) or (b > hi and a < hi):
                nlo, nhi = min(lo, a), max(hi, b)
                if (nlo, nhi) != (lo, hi):
                    lo, hi, grew = nlo, nhi, True
    return (lo, hi) if hi - lo > 2 * ts else None


def build(outline: list[Prim], dims: list[Dim], rot: float, piv, opts: Options | None = None,
          annotation: list[Prim] | None = None) -> tuple[Drawing, Solution, dict[str, Any]] | None:
    """(Drawing, Solution, info) or None when there is nothing to solve."""
    lines: list[InLine] = []
    arcs: list[InArc] = []
    for p in outline:
        if p.kind == "line":
            lines.append(InLine((p.p1[0], -p.p1[1]), (p.p2[0], -p.p2[1])))
        else:
            c = (p.c[0], -p.c[1])
            if p.kind == "circle":
                arcs.append(InArc(c, p.r, 0.0, 360.0, full=True))
            else:
                a0, a1 = ccw_arc_through(c, (p.p1[0], -p.p1[1]), (p.p2[0], -p.p2[1]), (p.pm[0], -p.pm[1]))
                arcs.append(InArc(c, p.r, a0 % 360.0, a1 % 360.0))
    if not lines and not arcs:
        return None
    pts = [q for l in lines for q in (l.p1, l.p2)] + [a.c for a in arcs]
    box = (min(q[0] for q in pts), min(q[1] for q in pts), max(q[0] for q in pts), max(q[1] for q in pts))

    labels: list[InLabel] = []
    label_dim: list[Dim] = []
    for d in dims:
        if d.status == "rejected" or d.kind not in KINDS or not (d.value == d.value) or d.value <= 0:
            continue
        anchor = None
        if d.bbox:
            cx_, cy_ = _rot(((d.bbox[0] + d.bbox[2]) / 2, (d.bbox[1] + d.bbox[3]) / 2), rot, piv)
            anchor = (cx_, -cy_)
        axis = _label_axis(d, anchor, box) if d.kind == "linear" else None
        span = _dimension_span(d, anchor, axis, annotation) if (annotation and axis) else None
        labels.append(InLabel(d.kind, float(d.value), anchor, axis, max(1, int(d.count)), span))
        label_dim.append(d)
    if not labels:
        return None

    sol = solve(lines, arcs, labels, opts)
    if not (sol.lines or sol.arcs or sol.circles):
        return None

    # shift so the drawing starts at (0, 0)
    xs = [q[0] for l in sol.lines for q in l] + [c[0] for c, *_ in sol.arcs] + [c[0] for c, _ in sol.circles]
    ys = [q[1] for l in sol.lines for q in l] + [c[1] for c, *_ in sol.arcs] + [c[1] for c, _ in sol.circles]
    ox, oy = min(xs), min(ys)

    def sh(q):
        return (q[0] - ox, q[1] - oy)

    dr = Drawing()
    ids: dict[tuple[str, int], str] = {}
    n = 0
    for k, (a, b) in enumerate(sol.lines):
        ids[("line", k)] = f"E{n}"
        dr.entities.append((f"E{n}", Line(sh(a), sh(b), "OUTLINE")))
        n += 1
    for k, (c, r, a0, a1) in enumerate(sol.arcs):
        ids[("arc", k)] = f"E{n}"
        dr.entities.append((f"E{n}", Arc(sh(c), r, a0, a1, "OUTLINE")))
        n += 1
    for k, (c, r) in enumerate(sol.circles):
        ids[("circle", k)] = f"E{n}"
        dr.entities.append((f"E{n}", Circle(sh(c), r, "OUTLINE")))
        n += 1
    for eid, e in list(dr.entities):  # centre marks
        if isinstance(e, Circle):
            ext = e.radius + max(2.0, 0.15 * e.radius)
            cx_, cy_ = e.center
            dr.entities.append((f"C{eid}h", Line((cx_ - ext, cy_), (cx_ + ext, cy_), "CENTER")))
            dr.entities.append((f"C{eid}v", Line((cx_, cy_ - ext), (cx_, cy_ + ext), "CENTER")))

    size_extent = max(max(xs) - ox, max(ys) - oy, 1.0)
    emap = dict(dr.entities)
    bound_labels: set[int] = set()
    for sz in sol.sizes:
        d = label_dim[sz["label"]]
        bound_labels.add(sz["label"])
        if sz["kind"] == "linear":
            p1, p2 = sh(sz["p1"]), sh(sz["p2"])
            off = sz["offset"]
            if sz["axis"] == "h":
                y = (off - oy) if off is not None else max(p1[1], p2[1]) + 0.08 * size_extent
                dr.dims.append(DimOut("linear", d.text, p1=p1, p2=p2, base=(p1[0], y), angle=0))
            else:
                x = (off - ox) if off is not None else max(p1[0], p2[0]) + 0.08 * size_extent
                dr.dims.append(DimOut("linear", d.text, p1=p1, p2=p2, base=(x, p1[1]), angle=90))
            d.bound = []
        else:
            ent = sol.arc_entity.get(sz["arc"])
            eid = ids[ent] if ent else ""
            e = emap.get(eid)
            if e is not None:
                lab = sol.label_pos.get(sz["label"])
                ang = 45.0
                if lab is not None:
                    ang = math.degrees(math.atan2(lab[1] - oy - e.center[1], lab[0] - ox - e.center[0]))
                    if isinstance(e, Arc) and (ang - e.start_angle) % 360 > (e.end_angle - e.start_angle) % 360:
                        ang = e.start_angle + ((e.end_angle - e.start_angle) % 360) / 2
                dr.dims.append(DimOut("diameter" if sz["kind"] == "diameter" else "radius", d.text,
                                      center=e.center, radius=e.radius, angle=ang, entity=eid))
            d.bound = [eid]
        d.status = "bound"
        d.measured_px = None
    for i, d in enumerate(label_dim):
        if i in bound_labels:
            continue
        d.status = "unbound"
        d.reason = d.reason or "no pair of features on the drawing fits this size"
        lab = sol.label_pos.get(i)
        if lab is not None:
            dr.dims.append(DimOut("text", d.text, base=sh(lab)))
    info = {"scale_mm_per_px": sol.scale, "rotation_deg": sol.rotation_deg, "report": sol.report,
            "origin": (ox, oy)}
    return dr, sol, info
