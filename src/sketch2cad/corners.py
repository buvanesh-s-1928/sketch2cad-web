"""Rounded corners that the tracer lost.

A hand-drawn fillet of a few millimetres is a hooked stroke a few dozen pixels long. The tracer turns
it into a stub, a short diagonal or a square corner, and then the two edges that run into it end in the
wrong place and nothing about that corner can be matched or sized.

The ink still tells the truth: the pixels the tracer fitted its stubs and diagonals to lie on the arc.
For every corner where a horizontal and a vertical outline edge meet, take the pixels of the short pieces
inside the corner box and fit the circle tangent to both edges to them (one free number, the radius). A
rounded corner fits with a residual of about the pen's wobble; the pixels of a chamfer lie on a straight
chord and fit a straight line as well as they fit a circle, so they are left alone. When it fits, the
stubs go and the two edges are trimmed to a tangent arc. Nothing here looks at what the part is.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .vectorize import Prim


def _axis_kind(p: Prim) -> str | None:
    dx, dy = abs(p.p2[0] - p.p1[0]), abs(p.p2[1] - p.p1[1])
    if p.length < 1.0:
        return None
    if dy <= 0.08 * dx:
        return "h"
    if dx <= 0.08 * dy:
        return "v"
    return None



def _line_resid(P: np.ndarray) -> float:
    c = P - P.mean(axis=0)
    w = np.linalg.svd(c, compute_uv=False)
    return float(w[1] / math.sqrt(len(P)))


def fillet_corners(outline: list[Prim], notes: list[str] | None = None,
                   max_frac: float = 0.09, min_px: float = 7.0) -> list[Prim]:
    """The outline (straightened page px, y down) with rounded corners put back where the ink shows them."""
    lines = [p for p in outline if p.kind == "line" and _axis_kind(p)]
    if len(lines) < 2:
        return outline
    pts = [q for p in outline if p.kind != "circle" for q in (p.p1, p.p2)]
    a = np.array(pts)
    D = float(np.hypot(*np.ptp(a, axis=0)))
    G = max_frac * D
    hs = [p for p in lines if _axis_kind(p) == "h"]
    vs = [p for p in lines if _axis_kind(p) == "v"]
    made: list[Prim] = []
    drop: set[int] = set()
    done: list[tuple[float, float]] = []

    def toward(p: Prim, v):
        """The end of line p nearest v, and the unit step from v along p into the part."""
        e_near, e_far = (p.p1, p.p2) if math.dist(p.p1, v) <= math.dist(p.p2, v) else (p.p2, p.p1)
        d = (e_far[0] - v[0], e_far[1] - v[1])
        n = math.hypot(*d)
        return e_near, (d[0] / n, d[1] / n)

    for A in hs:
        for B in vs:
            d1 = (A.p2[0] - A.p1[0], A.p2[1] - A.p1[1])
            d2 = (B.p2[0] - B.p1[0], B.p2[1] - B.p1[1])
            den = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(den) < 1e-9:
                continue
            k = ((B.p1[0] - A.p1[0]) * d2[1] - (B.p1[1] - A.p1[1]) * d2[0]) / den
            v = (A.p1[0] + k * d1[0], A.p1[1] + k * d1[1])  # where the two edge lines cross
            ea, ua = toward(A, v)
            eb, ub = toward(B, v)
            if math.dist(ea, v) > G or math.dist(eb, v) > G:
                continue  # not a corner: one edge runs on past the other
            if min(A.length, B.length) < 2.0 * min_px or any(math.dist(v, d) < 0.5 * G for d in done):
                continue
            # pixels of the short pieces inside the corner box (the box is where a fillet up to G could lie)
            box = 1.15 * G
            near_q = [q for q in outline if q is not A and q is not B and q.kind != "circle"
                      and all(abs(e[0] - v[0]) <= box and abs(e[1] - v[1]) <= box for e in (q.p1, q.p2))
                      and q.length <= 1.8 * box]
            if not near_q:
                continue
            P = np.concatenate([np.asarray(q.support, float) for q in near_q if q.support is not None])
            # coordinates in the corner's own frame: u along A, w along B, both into the part
            rel = P - np.array(v)
            u = rel @ np.array(ua)
            w = rel @ np.array(ub)
            keep = (u > -3) & (w > -3) & (u < box) & (w < box)
            u, w = u[keep], w[keep]
            if len(u) < 10:
                continue
            best = None
            for R in np.arange(min_px, G + 0.5, 1.0):
                err = np.abs(np.hypot(u - R, w - R) - R)
                m = float(np.mean(err))
                if best is None or m < best[0]:
                    best = (m, float(R))
            m, R = best
            on_arc = np.abs(np.hypot(u - R, w - R) - R) <= max(2.5, 0.12 * R)
            # they must cover most of the arc, and lie nearer the corner than the chord would
            ang = np.degrees(np.arctan2(w - R, u - R))[on_arc]
            cover = np.unique((ang // 8).astype(int)).size * 8 if on_arc.any() else 0
            pts_on = np.c_[u, w][on_arc]
            if on_arc.sum() < 10 or m > max(2.0, 0.1 * R) or cover < 45 or R > G:
                continue
            if _line_resid(pts_on) <= m + 0.6:
                continue  # as straight as it is round: a chamfer
            dg = (ua[0] + ub[0], ua[1] + ub[1])
            n = math.hypot(*dg)
            dg = (dg[0] / n, dg[1] / n)
            c = (v[0] + (ua[0] + ub[0]) * R, v[1] + (ua[1] + ub[1]) * R)
            p1 = (v[0] + ua[0] * R, v[1] + ua[1] * R)  # tangent point on A
            p2 = (v[0] + ub[0] * R, v[1] + ub[1] * R)  # tangent point on B
            pm = (c[0] - dg[0] * R, c[1] - dg[1] * R)
            for q in near_q:
                drop.add(id(q))
            for L, newp in ((A, p1), (B, p2)):
                if math.dist(L.p1, v) <= math.dist(L.p2, v):
                    L.p1 = newp
                else:
                    L.p2 = newp
            made.append(Prim("arc", p1=p1, p2=p2, c=c, r=R, pm=pm, rmse=m, flags=["fillet from ink"],
                             support=np.array([p1, pm, p2], float), width=A.width, dark=A.dark))
            done.append(v)
    if not made:
        return outline
    if notes is not None:
        notes.append(f"{len(made)} rounded corners put back from the ink (radius "
                     f"{', '.join(f'{m.r:.0f}' for m in made[:6])} px)")
    return [p for p in outline if id(p) not in drop] + made
