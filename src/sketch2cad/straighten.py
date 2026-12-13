"""Turn a tilted sketch upright before a model reads it.

`estimate_tilt` finds how far the drawing is turned from the page axes (from every traced stroke, dimension and
centre lines included), `straighten` turns the picture back on white with nothing cropped. Photos are usually
traced on the rectified page, so `photo_tilt` converts a tilt measured on the page into the photo's own frame.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

MIN_TILT = 2.0  # degrees: less than this is left alone
MIN_CLEAR = 0.35  # share of stroke length that must agree on one direction (mod 90) to trust it
BAND = 4.0  # degrees either side of the peak that count as agreeing


def _segments(strokes: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Direction (degrees, folded into [-45, 45)) and length of every straight piece of every stroke."""
    ang, w = [], []
    for s in strokes:
        s = np.asarray(s, float)
        if len(s) < 2:
            continue
        d = np.diff(s, axis=0)
        n = np.hypot(d[:, 0], d[:, 1])
        keep = n > 1e-6
        ang.append(np.degrees(np.arctan2(d[keep, 1], d[keep, 0])))
        w.append(n[keep])
    if not ang:
        return np.zeros(0), np.zeros(0)
    a, w = np.concatenate(ang), np.concatenate(w)
    return ((a + 45.0) % 90.0) - 45.0, w


def estimate_tilt(strokes: list[np.ndarray]) -> float:
    """Degrees to turn the picture counter-clockwise (as seen) to make the drawing upright, 0 if unclear or small.

    Strokes are polylines in image px (y down). Short segments of a curve spread over all directions and so
    add only a flat floor; straight edges make the peak. The peak is refined on the segments near it."""
    ang, w = _segments(strokes)
    if len(w) == 0 or w.sum() <= 0:
        return 0.0
    grid = np.arange(-45.0, 45.0, 0.25)
    d = np.abs(((grid[:, None] - ang[None, :] + 45.0) % 90.0) - 45.0)
    score = (np.exp(-0.5 * (d / 1.5) ** 2) * w[None, :]).sum(1)
    peak = float(grid[int(np.argmax(score))])
    for _ in range(3):
        off = ((ang - peak + 45.0) % 90.0) - 45.0
        sel = np.abs(off) <= BAND
        if not sel.any():
            break
        peak += float(np.average(off[sel], weights=w[sel]))
    off = np.abs(((ang - peak + 45.0) % 90.0) - 45.0)
    if w[off <= BAND].sum() / w.sum() < MIN_CLEAR or abs(peak) < MIN_TILT:
        return 0.0
    return float(((peak + 45.0) % 90.0) - 45.0)


def photo_tilt(tilt_page: float, H: np.ndarray, shape: tuple[int, int]) -> float:
    """A tilt measured on the page (the photo mapped by the 3x3 H) as the same tilt in the photo."""
    if tilt_page == 0.0:
        return 0.0
    h, w = shape[:2]
    c = np.array([w / 2, h / 2, 1.0])
    p0 = H @ c
    p0 = p0[:2] / p0[2]
    eps = 1.0
    cols = []
    for e in ((eps, 0.0), (0.0, eps)):
        p = H @ (c + np.array([e[0], e[1], 0.0]))
        cols.append((p[:2] / p[2] - p0) / eps)
    J = np.array(cols).T
    t = math.radians(tilt_page)
    v = np.linalg.solve(J, np.array([math.cos(t), math.sin(t)]))
    return float(math.degrees(math.atan2(v[1], v[0])))


def straighten(img: np.ndarray, tilt: float) -> np.ndarray:
    """The picture turned counter-clockwise by `tilt` degrees on a white canvas big enough to keep every corner."""
    if abs(tilt) < 1e-3:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), tilt, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(math.ceil(h * sin + w * cos)), int(math.ceil(h * cos + w * sin))
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    white = (255,) * (img.shape[2] if img.ndim == 3 else 1)
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=white)
