"""Exact 2D construction helpers (pure math, no I/O).

Adapted from the udhayan branch (`my_agent/sketchcad_agent/geometry_tools.py`), which was checked
correct in the audit; plus the Taubin circle fit from test_dev (`core/geometry/curve_fitting.py`).
"""

from __future__ import annotations

import math

import numpy as np

Pt = tuple[float, float]


def unit(v: Pt) -> Pt:
    n = math.hypot(v[0], v[1])
    return (0.0, 0.0) if n < 1e-12 else (v[0] / n, v[1] / n)


def angle_of(c: Pt, p: Pt) -> float:
    """Direction from c to p in degrees [0, 360)."""
    return math.degrees(math.atan2(p[1] - c[1], p[0] - c[0])) % 360.0


def line_line_intersection(p1: Pt, p2: Pt, p3: Pt, p4: Pt) -> tuple[Pt, float, float] | None:
    """Intersection of the infinite lines p1-p2 and p3-p4: (point, t on line 1, t on line 2)."""
    d1 = (p2[0] - p1[0], p2[1] - p1[1])
    d2 = (p4[0] - p3[0], p4[1] - p3[1])
    det = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(det) < 1e-11:
        return None
    dx, dy = p3[0] - p1[0], p3[1] - p1[1]
    t1 = (dx * d2[1] - dy * d2[0]) / det
    t2 = (dx * d1[1] - dy * d1[0]) / det
    return (p1[0] + t1 * d1[0], p1[1] + t1 * d1[1]), t1, t2


def fillet_two_lines(corner: Pt, away1: Pt, away2: Pt, radius: float) -> dict | None:
    """Fillet of `radius` between two lines meeting at `corner`; away1/away2 point along each line
    away from the corner. Returns centre, tangent points and CCW start/end angles."""
    u1, u2 = unit(away1), unit(away2)
    full = math.acos(max(-1.0, min(1.0, u1[0] * u2[0] + u1[1] * u2[1])))
    half = full / 2
    if not (1e-3 < half < math.pi / 2 - 1e-3):
        return None
    t = radius / math.tan(half)
    bis = unit((u1[0] + u2[0], u1[1] + u2[1]))
    d = radius / math.sin(half)
    c = (corner[0] + bis[0] * d, corner[1] + bis[1] * d)
    t1 = (corner[0] + u1[0] * t, corner[1] + u1[1] * t)
    t2 = (corner[0] + u2[0] * t, corner[1] + u2[1] * t)
    a, b = angle_of(c, t1), angle_of(c, t2)
    if (b - a) % 360 > 180:
        a, b = b, a
    return {"center": c, "radius": radius, "t1": t1, "t2": t2, "start": a, "end": b}


def circle_line_intersections(center: Pt, radius: float, p1: Pt, p2: Pt) -> list[Pt]:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    fx, fy = p1[0] - center[0], p1[1] - center[1]
    a = dx * dx + dy * dy
    b = 2 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - radius * radius
    disc = b * b - 4 * a * c
    if a < 1e-12 or disc < 0:
        return []
    s = math.sqrt(disc)
    return [(p1[0] + t * dx, p1[1] + t * dy) for t in ((-b - s) / (2 * a), (-b + s) / (2 * a))]


def ccw_arc_through(center: Pt, pa: Pt, pb: Pt, via: Pt) -> tuple[float, float]:
    """(start, end) angles of the CCW arc between pa and pb that passes through `via`."""
    a, b, v = angle_of(center, pa), angle_of(center, pb), angle_of(center, via)
    if (v - a) % 360 <= (b - a) % 360:
        return a, b
    return b, a


def centre_for_radius(center: Pt, pa: Pt, pb: Pt, radius: float) -> Pt | None:
    """The centre that keeps an arc's two ends when its radius is changed, on the same side of the
    chord as before; None if no circle of that radius passes through both."""
    mx, my = (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2
    vx, vy = pb[0] - pa[0], pb[1] - pa[1]
    chord = math.hypot(vx, vy)
    if chord < 1e-9 or radius < chord / 2:
        return None
    nx, ny = -vy / chord, vx / chord
    side = 1.0 if (center[0] - mx) * nx + (center[1] - my) * ny >= 0 else -1.0
    d = side * math.sqrt(radius * radius - chord * chord / 4)
    return mx + d * nx, my + d * ny


def fit_circle_taubin(points: np.ndarray) -> tuple[float, float, float, float] | None:
    """Taubin algebraic circle fit: (cx, cy, r, rmse) or None if degenerate. Stable on short arcs."""
    if len(points) < 4:
        return None
    x = points[:, 0].astype(float)
    y = points[:, 1].astype(float)
    mx, my = x.mean(), y.mean()
    u, v = x - mx, y - my
    z = u * u + v * v
    zm = z.mean()
    if zm < 1e-9:
        return None
    mxx, myy, mxy = (u * u).mean(), (v * v).mean(), (u * v).mean()
    mxz, myz = (u * z).mean(), (v * z).mean()
    denom = 2.0 * (mxx * myy - mxy * mxy)
    if abs(denom) < 1e-9:
        return None
    uc = (mxz * myy - myz * mxy) / denom
    vc = (myz * mxx - mxz * mxy) / denom
    r2 = uc * uc + vc * vc + zm
    if r2 <= 0:
        return None
    r = math.sqrt(r2)
    cx, cy = uc + mx, vc + my
    d = np.hypot(x - cx, y - cy)
    return cx, cy, r, float(np.sqrt(np.mean((d - r) ** 2)))


def fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Total least squares line: (point on line, unit direction, max |dist|, rms dist)."""
    p = points.astype(float)
    c = p.mean(axis=0)
    q = p - c
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    d = vt[0]
    n = np.array([-d[1], d[0]])
    dist = q @ n
    return c, d, float(np.abs(dist).max()), float(np.sqrt(np.mean(dist**2)))
