"""Sheet layout: find the drawing frame and the title block so they are not traced as part edges.

Drawing sheets (ISO 5457) carry a frame a small margin inside the paper, with zone letters and
numbers outside it, and a title block ruled as a grid that sits against the frame, usually in the
lower right corner. Both are found from long straight lines in the ink; nothing is removed unless a
frame is really there, so a bare sketch is left alone.
"""

from __future__ import annotations

import cv2
import numpy as np

MARGIN = 0.12  # a frame line lies within this share of the page from its edge
SPAN = 0.80  # and runs along at least this share of the page


def _long_lines(ink: np.ndarray, length: int, horizontal: bool) -> np.ndarray:
    """Pixels on straight runs of at least `length` along one axis (1 px gaps bridged)."""
    k = np.ones((1, 3) if horizontal else (3, 1), np.uint8)
    closed = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, k)
    # a slightly tilted line (a deskew residue) still counts: thicken across before opening
    across = np.ones((3, 1) if horizontal else (1, 3), np.uint8)
    closed = cv2.dilate(closed, across)
    kernel = np.ones((1, length) if horizontal else (length, 1), np.uint8)
    return (cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel) > 0) & ink


def find_frame(ink: np.ndarray) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) of the frame, or None unless at least three of its sides are there."""
    h, w = ink.shape
    sides: dict[str, int] = {}
    hor = _long_lines(ink, int(SPAN * 0.5 * w), True)
    ver = _long_lines(ink, int(SPAN * 0.5 * h), False)
    rows = np.nonzero(hor.sum(axis=1) >= SPAN * w)[0]
    cols = np.nonzero(ver.sum(axis=0) >= SPAN * h)[0]
    top, bottom = rows[rows < MARGIN * h], rows[rows > (1 - MARGIN) * h]
    left, right = cols[cols < MARGIN * w], cols[cols > (1 - MARGIN) * w]
    if len(top):
        sides["y0"] = int(top.max())
    if len(bottom):
        sides["y1"] = int(bottom.min())
    if len(left):
        sides["x0"] = int(left.max())
    if len(right):
        sides["x1"] = int(right.min())
    if len(sides) < 3:
        return None
    return sides.get("x0", 0), sides.get("y0", 0), sides.get("x1", w - 1), sides.get("y1", h - 1)


def find_tables(ink: np.ndarray, frame) -> list[tuple[int, int, int, int]]:
    """Ruled grids (title block, revision table) that touch the frame from inside."""
    x0, y0, x1, y1 = frame
    h, w = ink.shape
    cell = max(15, int(0.02 * w))
    hor = _long_lines(ink, cell, True)
    ver = _long_lines(ink, cell, False)
    pad = 5
    # take the frame itself out, so it does not join every table that touches it into one
    for m in (hor, ver):
        for y in (y0, y1):
            m[max(0, y - pad):y + pad + 1, :] = False
        for x in (x0, x1):
            m[:, max(0, x - pad):x + pad + 1] = False
        m[:y0], m[y1:], m[:, :x0], m[:, x1:] = False, False, False, False
    grid = cv2.dilate((hor | ver).astype(np.uint8), np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
    out = []
    reach = pad + 6
    for i in range(1, n):
        bx, by, bw, bh = (int(v) for v in st[i, :4])
        if bw * bh > 0.45 * (x1 - x0) * (y1 - y0) or bw < 0.08 * w or bh < 0.03 * h:
            continue
        if not (bx <= x0 + reach or by <= y0 + reach or bx + bw >= x1 - reach or by + bh >= y1 - reach):
            continue
        sub = lab[by:by + bh, bx:bx + bw] == i
        rows = _runs((hor[by:by + bh, bx:bx + bw] & sub).sum(axis=1) >= 0.25 * bw)
        cols = _runs((ver[by:by + bh, bx:bx + bw] & sub).sum(axis=0) >= 0.25 * bh)
        if rows >= 3 and cols >= 2:  # a grid, not a single part edge meeting the frame
            out.append((bx, by, bx + bw, by + bh))
    return out


def _runs(flags: np.ndarray) -> int:
    f = flags.astype(np.int8)
    return int(((np.diff(np.concatenate([[0], f])) == 1)).sum())


def sheet_mask(ink: np.ndarray, notes: list[str] | None = None) -> np.ndarray:
    """True where the ink belongs to the sheet itself: frame, zone markers outside it, title block
    and other tables ruled against the frame."""
    mask = np.zeros(ink.shape, bool)
    frame = find_frame(ink)
    if frame is None:
        return mask
    x0, y0, x1, y1 = frame
    band = max(4, int(0.003 * ink.shape[1]))
    mask[:y0 + band], mask[max(0, y1 - band):] = True, True
    mask[:, :x0 + band], mask[:, max(0, x1 - band):] = True, True
    tables = find_tables(ink, frame)
    for tx0, ty0, tx1, ty1 in tables:
        # a table runs to the frame it touches
        tx1 = x1 if x1 - tx1 < 0.03 * ink.shape[1] else tx1
        ty1 = y1 if y1 - ty1 < 0.03 * ink.shape[0] else ty1
        mask[ty0:ty1 + 1, tx0:tx1 + 1] = True
    if notes is not None:
        notes.append(f"sheet frame found; its border and {len(tables)} table(s) are not traced")
    return mask


def shaded_mask(page_bgr: np.ndarray, notes: list[str] | None = None) -> np.ndarray:
    """Shaded pictorial views (rendered 3D pictures): large patches of mid tone with a gradient. A
    drawing is lines on paper, so a smoothly shaded area is a picture; a flat solid fill (a filled
    section) has no gradient and is kept. Read from the page as photographed: evening out the light
    would also even out the shading. Patches touching the page edge (a desk around a photographed
    sheet) or covering much of the page are left alone."""
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    paper = float(np.percentile(gray, 80))
    mid = ((gray > 40) & (gray < paper - 18)).astype(np.uint8)
    k = max(5, int(0.004 * w)) | 1  # wider than any drawn line
    solid = cv2.morphologyEx(mid, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    joined = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((3 * k, 3 * k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    mask = np.zeros(gray.shape, bool)
    found = 0
    for i in range(1, n):
        x, y, bw, bh = (int(v) for v in st[i, :4])
        area = int(st[i, cv2.CC_STAT_AREA])
        edge = x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2
        if area < 0.003 * h * w or edge or bw * bh > 0.35 * h * w or min(bw, bh) < 0.06 * min(h, w):
            continue
        filled = (lab[y:y + bh, x:x + bw] == i) & (solid[y:y + bh, x:x + bw] > 0)
        if filled.sum() < 0.25 * bw * bh:
            continue  # lines drawn close together or a ring-shaped stain, not a filled picture
        tones = gray[y:y + bh, x:x + bw][filled]
        if tones.size < 50 or np.percentile(tones, 90) - np.percentile(tones, 10) < 30:
            continue  # one flat tone: a solid fill, not a shaded picture
        pad = 2 * k
        mask[max(0, y - pad):y + bh + pad, max(0, x - pad):x + bw + pad] = True
        found += 1
    if found and notes is not None:
        notes.append(f"{found} shaded picture(s) found; they are not traced")
    return mask
