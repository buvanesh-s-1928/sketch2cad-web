"""Pen width measured to a fraction of a pixel, and the test "was this drawn with two pens?".

Drafting practice (ISO 128) draws part edges with a wide pen and dimension, extension, leader,
centre and hatch lines with one about half as wide. At normal resolution those are about 3 px and
1.5 px, and a width read from a binary mask comes out the same for both. The grey page still holds
the difference: across a stroke, the *area* under the darkness profile divided by its *depth* is the
stroke's width, whatever the anti-aliasing or blur did to its edges.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import map_coordinates

PAPER = 250.0  # restored pages have paper at about this grey


def _normals(p, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Points along a fitted primitive and the unit normal at each (page px)."""
    if p.kind == "line":
        a, b = np.array(p.p1, float), np.array(p.p2, float)
        d = b - a
        L = float(np.hypot(*d))
        if L < 1e-6:
            return np.zeros((0, 2)), np.zeros((0, 2))
        t = np.linspace(0.1, 0.9, n_samples)[:, None]
        pts = a + d * t
        nrm = np.repeat(np.array([[-d[1], d[0]]]) / L, n_samples, axis=0)
        return pts, nrm
    c = np.array(p.c, float)
    sup = np.asarray(p.support, float)
    if sup is None or len(sup) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2))
    idx = np.linspace(0, len(sup) - 1, n_samples).astype(int)
    v = sup[idx] - c
    r = np.hypot(v[:, 0], v[:, 1])[:, None]
    nrm = v / np.maximum(r, 1e-6)
    radius = p.r if p.r > 0 else float(np.median(r))
    return c + nrm * radius, nrm


def profile(gray: np.ndarray, p, half: float = 6.0, step: float = 0.25, n_samples: int = 24) -> tuple[float, float]:
    """(area, peak) of the darkness profile across a stroke, medians over its cross-sections. Each
    section is limited to the dark run through its middle, so a neighbouring line or letter a few
    pixels away is not counted. (0, 0) when the stroke cannot be measured."""
    pts, nrm = _normals(p, n_samples)
    if not len(pts):
        return 0.0, 0.0
    off = np.arange(-half, half + step / 2, step)
    xy = pts[:, None, :] + nrm[:, None, :] * off[None, :, None]
    val = map_coordinates(gray.astype(np.float32), [xy[..., 1].ravel(), xy[..., 0].ravel()], order=1,
                          mode="constant", cval=PAPER).reshape(len(pts), len(off))
    dark = np.clip(PAPER - val, 0, None)
    mid = len(off) // 2
    reach = max(1, int(round(2.0 / step)))  # the fitted centre may sit up to 2 px off the ink
    areas, peaks = [], []
    for row in dark:
        peak_at = mid - reach + int(np.argmax(row[mid - reach:mid + reach + 1]))
        peak = float(row[peak_at])
        if peak < 40:  # no ink here: a gap in a dashed or broken stroke
            continue
        floor = 0.1 * peak
        lo = peak_at
        while lo > 0 and row[lo - 1] > floor:
            lo -= 1
        hi = peak_at
        while hi < len(row) - 1 and row[hi + 1] > floor:
            hi += 1
        if (hi - lo) * step >= 1.9 * half:  # solid area or a line running along the section
            continue
        areas.append(float(row[lo:hi + 1].sum()) * step)
        peaks.append(peak)
    if len(areas) < max(3, n_samples // 6):
        return 0.0, 0.0
    return float(np.median(areas)), float(np.median(peaks))


def widths(gray: np.ndarray, prims) -> np.ndarray:
    """Stroke widths in page px: ink area across the stroke divided by the darkness of full ink.
    Full-ink darkness is read from the drawing itself (a high percentile of the stroke peaks,
    weighted by length), because a line thinner than a pixel never reaches full black: its peak is
    faded, but the amount of ink across it still says how wide it was."""
    if not len(prims):
        return np.zeros(0)
    prof = np.array([profile(gray, p) for p in prims])
    area, peak = prof[:, 0], prof[:, 1]
    ok = peak > 0
    if not ok.any():
        return np.zeros(len(prims))
    length = np.array([p.length for p in prims])
    order = np.argsort(peak[ok])
    cum = np.cumsum(length[ok][order])
    full = float(peak[ok][order][np.searchsorted(cum, 0.85 * cum[-1])])
    return np.where(ok, area / max(full, 1.0), 0.0)


def two_pen_threshold(widths: np.ndarray, lengths: np.ndarray, min_ratio: float = 1.5,
                      min_share: float = 0.10, max_valley: float = 0.5, min_strokes: int = 4,
                      clean_ratio: float = 1.35, clean_valley: float = 0.2) -> float | None:
    """The width below which a stroke was drawn with a thinner pen than the part edges, or None when
    the drawing does not clearly use more than one pen.

    Pens show up as peaks in the length-weighted distribution of log width (a sheet may have three:
    part edges, annotation, and the border or title block). A peak counts if it holds at least
    `min_share` of the drawn length. The cut is a deep valley under the part pen, towards a peak at
    least `min_ratio` thinner. Drafting pens
    that mean different things differ by about 2x, while one hand-held pen varies by less, so a smaller
    difference is not a second pen. Each side of the cut needs `min_strokes` strokes: a handful of
    strokes makes a lumpy distribution that proves nothing.

    In a small image blur pushes thin and wide strokes towards each other, so two real pens can come
    out less than `min_ratio` apart. Such a pair still counts, down to `clean_ratio`, when the valley
    between them is nearly empty, which one unsteady pen does not produce."""
    ok = widths > 0
    if ok.sum() < 6:
        return None
    x = np.log(widths[ok])
    w = lengths[ok].astype(float)
    w = w / w.sum()
    grid = np.arange(x.min() - 0.2, x.max() + 0.2, 0.02)
    dens = (np.exp(-0.5 * ((grid[:, None] - x[None, :]) / 0.07) ** 2) * w[None, :]).sum(axis=1)

    def share(g: float) -> float:
        return float(w[np.abs(x - g) <= 0.12].sum())

    peaks = [i for i in range(1, len(grid) - 1)
             if dens[i] >= dens[i - 1] and dens[i] > dens[i + 1] and share(grid[i]) >= min_share]
    # The part pen is the heaviest peak that has a clearly thinner one below it: merged parallel
    # lines and thread symbols make wide peaks, and text makes very thin ones, but both are light.
    # The cut goes just under the part pen, at the valley towards the nearest thinner pen.
    for high in sorted(peaks, key=lambda i: -share(grid[i])):
        for low in reversed([i for i in peaks if grid[high] - grid[i] >= math.log(clean_ratio)]):
            cut = low + int(np.argmin(dens[low:high + 1]))
            depth = dens[cut] / min(dens[low], dens[high])
            if depth > (max_valley if grid[high] - grid[low] >= math.log(min_ratio) else clean_valley):
                continue
            below = x < grid[cut]
            if w[below].sum() < min_share or w[~below].sum() < min_share:
                continue
            if below.sum() < min_strokes or (~below).sum() < min_strokes:
                continue
            return float(math.exp(grid[cut]))
    return None


def annotation_mask(gray: np.ndarray, prims, notes: list[str] | None = None) -> np.ndarray | None:
    """True for strokes drawn with the thinner pen (dimension, extension, leader, centre, hatch and
    hidden lines); None when the drawing does not clearly use two pens, so another rule decides.
    Strokes whose width cannot be measured are kept as part edges."""
    w = widths(gray, prims)
    length = np.array([p.length for p in prims])
    thr = two_pen_threshold(w, length) if len(prims) else None
    if thr is None:
        return None
    if notes is not None:
        notes.append(f"two pen widths found: strokes under {thr:.2f} px are treated as annotation")
    return (w > 0) & (w < thr)
