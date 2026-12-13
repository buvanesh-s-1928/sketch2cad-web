"""Page restoration: find the paper, rectify it, even out light, remove paper lines, binarise.

Ported and condensed from test_dev `core/vision/enhancer.py` (DocumentEnhancer: quad localisation,
perspective warp, background-division illumination, Sauvola binarisation, speck removal), with two
additions the audit asked for:

* **crop guard**: a page quad is accepted only if it contains >= 98% of the ink found on the whole
  photo; otherwise the full frame is kept (test_dev cropped away half a drawing on tinted photos);
* **paper-line removal**: ruled / graph lines are long, thin, light and on a regular grid; they are
  removed before binarisation so they are never traced as geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class Restored:
    page_bgr: np.ndarray  # rectified colour page
    gray: np.ndarray  # illumination-normalised, paper lines removed (uint8, ink dark)
    ink: np.ndarray  # bool mask, True = ink
    H: np.ndarray  # 3x3 homography: input image px -> page px
    notes: list[str] = field(default_factory=list)


def order_points(pts: np.ndarray) -> np.ndarray:
    """[top-left, top-right, bottom-right, bottom-left]."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
                    np.float32)


def _corner_angles(q: np.ndarray) -> list[float]:
    out = []
    for i in range(4):
        v1, v2 = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        c = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
        out.append(math.degrees(math.acos(max(-1.0, min(1.0, c)))))
    return out


def stroke_ink(gray: np.ndarray, step: int = 30) -> np.ndarray:
    """Thin dark strokes relative to their local background (solid dark areas such as a desk are
    not counted). Used by the crop guard."""
    bg = cv2.medianBlur(gray, 31).astype(np.int16)
    return (bg - gray.astype(np.int16)) > step


def _quad_candidates(bgr: np.ndarray, cfg: dict[str, Any]) -> tuple[list[np.ndarray], float]:
    h, w = bgr.shape[:2]
    scale = min(1.0, cfg["proxy_long_side"] / max(h, w))
    proxy = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    gray = cv2.cvtColor(proxy, cv2.COLOR_BGR2GRAY)
    area = gray.shape[0] * gray.shape[1]
    cands: list[np.ndarray] = []

    def consider(cnt: np.ndarray) -> None:
        if cv2.contourArea(cnt) < cfg["min_page_area"] * area:
            return
        hull = cv2.convexHull(cnt)
        peri = cv2.arcLength(hull, True)
        for eps in np.linspace(0.01, 0.05, 9):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                q = order_points(approx)
                if all(60 <= a <= 120 for a in _corner_angles(q)):
                    cands.append(q / scale)
                    return

    # (1) bright paper against a darker desk: Otsu on a blurred copy
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, paper = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
        consider(c)
    # (2) strong edges only (paper/desk step; faint ruled lines and soft shadows stay below)
    edges = cv2.Canny(blur, 40, 120)
    edges = cv2.morphologyEx(cv2.dilate(edges, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE,
                             np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        consider(c)
    q = _hough_quad(edges)
    if q is not None and cv2.contourArea(q) >= cfg["min_page_area"] * area:
        cands.append(q / scale)
    return cands, scale


def _hough_quad(edges: np.ndarray) -> np.ndarray | None:
    """Page sides = the outermost long straight strong edges; a side with no edge (the paper runs
    off the photo) is taken as the photo border."""
    h, w = edges.shape
    segs = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=80, minLineLength=int(0.2 * min(h, w)),
                           maxLineGap=15)
    if segs is None:
        return None
    hor, ver = [], []
    for x1, y1, x2, y2 in segs.reshape(-1, 4).astype(float):
        (hor if abs(x2 - x1) >= abs(y2 - y1) else ver).append((x1, y1, x2, y2))

    def side(group, coord, pick_min, border):
        # coord(seg) = position across the side direction, evaluated at the image centre line
        if not group:
            return border
        vals = [coord(g) for g in group]
        i = int(np.argmin(vals) if pick_min else np.argmax(vals))
        ref = vals[i]
        sel = [g for g, v in zip(group, vals) if abs(v - ref) < 8]
        pts = [(g[0], g[1]) for g in sel] + [(g[2], g[3]) for g in sel]
        p = np.array(pts, float)
        c = p.mean(axis=0)
        _, _, vt = np.linalg.svd(p - c)
        d = vt[0]
        return (c, c + d * 100)

    def y_at_mid(g):
        x1, y1, x2, y2 = g
        return y1 + (y2 - y1) * ((w / 2 - x1) / (x2 - x1 + 1e-9))

    def x_at_mid(g):
        x1, y1, x2, y2 = g
        return x1 + (x2 - x1) * ((h / 2 - y1) / (y2 - y1 + 1e-9))

    top_h = [g for g in hor if y_at_mid(g) < h / 2]
    bot_h = [g for g in hor if y_at_mid(g) >= h / 2]
    lef_v = [g for g in ver if x_at_mid(g) < w / 2]
    rig_v = [g for g in ver if x_at_mid(g) >= w / 2]
    missing = sum(not g for g in (top_h, bot_h, lef_v, rig_v))
    if missing > 1:
        return None
    T = side(top_h, y_at_mid, True, (np.array([0.0, 0.0]), np.array([w, 0.0])))
    B = side(bot_h, y_at_mid, False, (np.array([0.0, h - 1.0]), np.array([w, h - 1.0])))
    L = side(lef_v, x_at_mid, True, (np.array([0.0, 0.0]), np.array([0.0, h])))
    R = side(rig_v, x_at_mid, False, (np.array([w - 1.0, 0.0]), np.array([w - 1.0, h])))
    from .gtools import line_line_intersection as lli

    corners = []
    for a, b in ((T, L), (T, R), (B, R), (B, L)):
        r = lli(tuple(a[0]), tuple(a[1]), tuple(b[0]), tuple(b[1]))
        if r is None:
            return None
        corners.append(r[0])
    q = np.array(corners, np.float32)
    if not all(60 <= a <= 120 for a in _corner_angles(q)):
        return None
    return q


def boundary_sharpness(gray: np.ndarray, q: np.ndarray, off: float = 5.0) -> float:
    """Share of the quad's boundary where the inside is clearly brighter than the outside just
    across the line (a paper edge on a desk). Soft shadow edges and drawing hulls fail this."""
    h, w = gray.shape
    g = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    centroid = q.mean(axis=0)
    good = total = 0
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = (b - a) / (np.linalg.norm(b - a) + 1e-9)
        n = np.array([-d[1], d[0]])
        if np.dot(centroid - (a + b) / 2, n) < 0:
            n = -n  # inward normal
        for t in np.linspace(0.05, 0.95, 60):
            p = a + (b - a) * t
            pi, po = p + n * off, p - n * off
            if not (0 <= po[0] < w - 1 and 0 <= po[1] < h - 1 and 0 <= pi[0] < w - 1 and 0 <= pi[1] < h - 1):
                continue  # the page runs off the photo here
            total += 1
            good += int(g[int(pi[1]), int(pi[0])] - g[int(po[1]), int(po[0])] > 20)
    return good / total if total >= 40 else 0.0


def _page_size(q: np.ndarray) -> tuple[int, int]:
    """Output size of the rectified page: mean of opposite sides (the true aspect ratio of a
    photographed rectangle needs the camera's focal length, which we do not know; the residual
    error is absorbed later by per-axis scale from the written dimensions)."""
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return int(round(w)), int(round(h))


def find_page(bgr: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, tuple[int, int], list[str]]:
    """(homography photo -> rectified page, page size, notes); identity + photo size if no
    trustworthy page outline is found."""
    h, w = bgr.shape[:2]
    notes: list[str] = []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ink = stroke_ink(gray)
    cands, _ = _quad_candidates(bgr, cfg)
    cands = sorted(cands, key=cv2.contourArea, reverse=True)
    for q in cands:
        qa = cv2.contourArea(q)
        if qa > 0.97 * w * h:
            continue  # the "page" is the whole photo: nothing to rectify
        sharp = boundary_sharpness(gray, q)
        if sharp < 0.85:
            notes.append(f"page outline candidate rejected: only {sharp:.0%} of its edge is a paper edge")
            continue
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, q.astype(np.int32), 1)
        mask = cv2.erode(mask, np.ones((9, 9), np.uint8))  # paper edge itself is not ink
        inside = int((ink & (mask > 0)).sum())
        # ink outside the quad but within ~1% of the frame border is the desk/photo edge, not drawing
        border = np.zeros((h, w), bool)
        b = max(4, int(0.01 * max(h, w)))
        border[:b, :] = border[-b:, :] = True
        border[:, :b] = border[:, -b:] = True
        mask_dil = cv2.dilate(mask, np.ones((25, 25), np.uint8)) > 0
        outside = int((ink & ~mask_dil & ~border).sum())
        share = inside / max(1, inside + outside)
        if share < cfg["crop_guard_ink"]:
            notes.append(f"page outline rejected by crop guard: it holds {share:.1%} of the ink")
            continue
        pw, ph = _page_size(q)
        dst = np.float32([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]])
        H = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
        notes.append(f"page found and rectified to {pw}x{ph} px (holds {share:.1%} of the ink)")
        return H, (pw, ph), notes
    notes.append("no page outline found: full frame kept")
    return np.eye(3), (w, h), notes


def normalize_illumination(bgr: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Max-channel grey (coloured ink stays dark, coloured paper lines go light), divided by a
    large median-filter background (shadows, gradients; robust to sparse ink and paper lines), so
    that paper is ~250 everywhere."""
    gray = bgr.max(axis=2).astype(np.uint8)
    h, w = gray.shape
    s = min(1.0, 600 / max(h, w))
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ks = max(15, int(cfg["bg_kernel_frac"] * min(small.shape))) | 1
    bg = cv2.medianBlur(small, ks)
    bg = cv2.GaussianBlur(bg, (0, 0), ks / 4)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    norm = gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1) * 250.0
    return np.clip(norm, 0, 255).astype(np.uint8)


def flatten_paper(bgr: np.ndarray) -> np.ndarray:
    """Colour copy of the page with shadows and paper tint divided out (white paper, ink kept in
    its own colour): used only for display."""
    h, w = bgr.shape[:2]
    s = min(1.0, 600 / max(h, w))
    small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ks = max(15, int(0.05 * min(small.shape[:2]))) | 1
    out = np.empty_like(bgr)
    for c in range(3):
        bg = cv2.medianBlur(small[:, :, c], ks)
        bg = cv2.resize(cv2.GaussianBlur(bg, (0, 0), ks / 4), (w, h), interpolation=cv2.INTER_LINEAR)
        out[:, :, c] = np.clip(bgr[:, :, c].astype(np.float32) / np.maximum(bg, 1) * 250, 0, 255)
    return out


def paper_line_angle(gray: np.ndarray) -> tuple[float, float]:
    """Dominant tilt (degrees, +-3) of long faint straight lines, from the sharpest row-projection
    profile of the faint-ink mask; returns (angle, peak strength). Strength ~1 means no lines."""
    s = min(1.0, 900 / max(gray.shape))
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    faint = ((small < 240) & (small > 120)).astype(np.float32)
    h, w = faint.shape
    best, best_a, base = 0.0, 0.0, None
    for a in np.arange(-3.0, 3.01, 0.05):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        r = cv2.warpAffine(faint, M, (w, h))
        prof = r.sum(axis=1)
        v = float(prof.var())
        if abs(a) < 1e-9:
            base = v
        if v > best:
            best, best_a = v, a
    return float(best_a), best / max(base or 1e-9, 1e-9)


def remove_paper_lines(gray: np.ndarray, notes: list[str]) -> np.ndarray:
    """Ruled and graph lines on the deskewed page are faint and run along whole rows/columns at a
    regular spacing. A row (column) whose faint-pixel share is a clear outlier of the profile is a
    paper line; its non-dark pixels (+-2 px) are lifted to paper. Dark ink is never touched, and a
    single long drawing edge is not enough (paper has many lines)."""
    faint = (gray < 242) & (gray > 110)
    dark = gray < 150
    out = gray.copy()
    found = 0
    for axis in (0, 1):  # 0: horizontal lines (rows), 1: vertical lines (columns)
        prof = faint.mean(axis=1 if axis == 0 else 0)
        base = float(np.median(prof))
        thr = max(0.15, base + 4 * float(np.median(np.abs(prof - base))) + 0.05)
        rows = np.where(prof > thr)[0]
        if len(rows) < 4:
            continue
        sel = np.zeros(len(prof), bool)
        for d in (-2, -1, 0, 1, 2):
            sel[np.clip(rows + d, 0, len(prof) - 1)] = True
        m = sel[:, None] if axis == 0 else sel[None, :]
        kill = np.broadcast_to(m, gray.shape) & ~dark
        out[kill] = 255
        found += len(rows)
    if found:
        notes.append(f"removed paper lines ({found} rows/columns)")
    return out


def binarize(gray: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Paper is ~250 after normalisation. Strong ink (< strong) seeds; weaker pixels (< weak) are
    kept only when connected to strong ink (hysteresis). Faint paper lines (~210-235) never seed,
    so they vanish without being traced. Specks are dropped."""
    strong = gray < cfg.get("strong_ink", 175)
    weak = gray < cfg.get("weak_ink", 205)
    n, lab = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    ink = keep[lab]
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8)) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    small = st[:, cv2.CC_STAT_AREA] < cfg["min_speck_area"]
    small[0] = False
    ink[small[lab]] = False
    return ink


def restore(bgr: np.ndarray, cfg: dict[str, Any]) -> Restored:
    rcfg = cfg["restore"]
    H, (pw, ph), notes = find_page(bgr, rcfg)
    if np.allclose(H, np.eye(3)):
        page = bgr.copy()
    else:
        page = cv2.warpPerspective(bgr, H, (pw, ph), flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
    gray = normalize_illumination(page, rcfg)
    ang, strength = paper_line_angle(gray)
    if abs(ang) >= 0.15:
        hh, ww = gray.shape
        R = cv2.getRotationMatrix2D((ww / 2, hh / 2), ang, 1.0)
        gray = cv2.warpAffine(gray, R, (ww, hh), flags=cv2.INTER_LINEAR, borderValue=255)
        page = cv2.warpAffine(page, R, (ww, hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        H = np.vstack([R, [0, 0, 1]]) @ H
        notes.append(f"page deskewed by {ang:.1f} deg (paper/drawing lines)")
    if strength > 1.5:
        notes.append("ruled/graph paper detected: faint paper lines are excluded by the ink threshold")
    ink = binarize(gray, rcfg)
    # ink lying mostly in a thin band along the page border is the paper edge / desk, not drawing
    hh, ww = ink.shape
    b = max(6, int(0.02 * max(hh, ww)))
    band = np.zeros_like(ink)
    band[:b, :] = band[-b:, :] = True
    band[:, :b] = band[:, -b:] = True
    n, lab = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
    in_band = np.bincount(lab[band & ink], minlength=n)
    size = np.bincount(lab[ink], minlength=n)
    drop = in_band > 0.5 * np.maximum(size, 1)
    drop[0] = False
    if drop.any():
        ink[drop[lab]] = False
    return Restored(page, gray, ink, H, notes)
