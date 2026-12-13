"""Split the ink into geometry and annotation before vectorising.

* **light strokes** (dimension / extension / leader / centre lines drawn thinner and lighter than
  the outline, as is drafting practice) are below the main ink threshold in `restore`; they are
  recovered here from the grey page as the annotation-line mask;
* **text**: clusters of small components laid out in a row (or a column for rotated labels);
  with the VLM on, also every component inside a label bounding box it returned;
* **arrowheads and specks**: small isolated components that are not round.
  Arrowheads that touch the geometry remain as short skeleton spurs and are pruned in `vectorize`.

Removed ink is returned as masks (for reading and binding), never thrown away.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .gtools import fit_circle_taubin
from .vectorize import find_circles, skeletonize


@dataclass
class Separated:
    geometry: np.ndarray  # bool
    text: np.ndarray  # bool
    marks: np.ndarray  # bool: arrowheads, specks
    light: np.ndarray  # bool: thin light annotation strokes (dimension / centre lines)
    text_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)  # x, y, w, h
    char_height: float = 0.0
    notes: list[str] = field(default_factory=list)


def _is_round(lab: np.ndarray, i: int, st: np.ndarray) -> bool:
    """A closed (or nearly closed) round loop: a drawn hole, not a glyph or an arrowhead."""
    x, y, w, h = st[i, :4]
    if min(w, h) < 6 or max(w, h) / max(1, min(w, h)) > 1.5:
        return False
    sub = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return False
    pts = max(cnts, key=len).reshape(-1, 2).astype(float)
    fit = fit_circle_taubin(pts)
    if fit is None:
        return False
    cx, cy, r, rmse = fit
    if rmse > 0.12 * r + 0.8:
        return False
    # the ink must go round: angular coverage of the component pixels around the centre
    ys, xs = np.nonzero(sub)
    ang = np.degrees(np.arctan2(ys - cy, xs - cx)) % 360
    cover = np.unique((ang // 10).astype(int)).size * 10
    hollow = sub[int(round(cy)) - 1:int(round(cy)) + 2, int(round(cx)) - 1:int(round(cx)) + 2].sum() == 0
    return cover >= 300 and hollow


def _broken_rings(ink: np.ndarray, lab: np.ndarray, st: np.ndarray, cand: list[int],
                  max_r: float) -> set[int]:
    """Small components that together make up a drawn hole: a ring cut into pieces by its centre
    lines is several small components, each of which would otherwise read as a speck or a letter.
    The tracer's circle finder (>= 300 deg of ink on one rim) decides; components lying on a verified
    rim are returned."""
    if len(cand) < 2:
        return set()
    mask = np.isin(lab, np.array(cand)) & ink
    if mask.sum() < 30:
        return set()
    ys, xs = np.nonzero(ink)
    size = float(max(xs.max() - xs.min(), ys.max() - ys.min(), 1))
    circles, _ = find_circles(skeletonize(mask), size)
    found: set[int] = set()
    for c in circles:
        if c.r > max_r:
            continue
        cx, cy = c.c
        pad = int(c.r + 6)
        x0, y0 = max(0, int(cx) - pad), max(0, int(cy) - pad)
        sub = lab[y0:int(cy) + pad + 1, x0:int(cx) + pad + 1]
        yy, xx = np.nonzero(np.isin(sub, np.array(cand)))
        if not len(yy):
            continue
        ids = sub[yy, xx]
        d = np.abs(np.hypot(xx + x0 - cx, yy + y0 - cy) - c.r)
        band = max(3.0, 0.15 * c.r + 2.0)
        for i in np.unique(ids):
            sel = ids == i
            if (d[sel] <= band).mean() >= 0.6:
                found.add(int(i))
    return found


def drop_paper_grid(light: np.ndarray) -> tuple[np.ndarray, int]:
    """The faint layer without the ruled or graph lines of the paper; also returns how many were
    found. Paper lines are as faint as a faint dimension line, but a row (or column) holding one
    stands out right across the page, and the rows that do are regularly spaced. A drawing's own
    lines are few and fall where the drawing needs them."""
    out = light.copy()
    found = 0
    for axis in (1, 0):  # rows first (mean over columns), then columns
        prof = light.mean(axis=axis)
        # a line a pixel or two wide may straddle rows
        wide = np.maximum(np.maximum(prof, np.roll(prof, 1)), np.roll(prof, -1))
        base = float(np.median(wide))
        thr = max(0.12, base + 4 * float(np.median(np.abs(wide - base))) + 0.04)
        hot = np.nonzero(wide > thr)[0]
        if not len(hot):
            continue
        runs = np.split(hot, np.nonzero(np.diff(hot) > 2)[0] + 1)
        at = np.array([r[int(np.argmax(prof[r]))] for r in runs], float)
        if len(at) < 6:
            continue
        # fit one spacing and offset to the rows that stand out, letting a few not belong
        period, offset = float(np.median(np.diff(at))), 0.0
        for _ in range(2):
            if period < 6:
                break
            turn = np.exp(2j * np.pi * at / period).mean()
            offset = float(np.angle(turn)) * period / (2 * np.pi)
            k = np.round((at - offset) / period)
            on = np.abs(at - offset - k * period) <= max(2.0, 0.15 * period)
            if len(np.unique(k[on])) >= 2:
                period, offset = (float(v) for v in np.polyfit(k[on], at[on], 1))
        if period < 6:
            continue
        on = np.abs(at - offset - np.round((at - offset) / period) * period) <= max(2.0, 0.15 * period)
        if on.mean() < 0.8:
            continue  # not regularly spaced: these are the drawing's own lines
        # every position on the grid, including lines too broken by the drawing to stand out
        positions = np.arange(np.mod(offset, period), len(prof), period)
        kill = np.zeros(len(prof), bool)
        for d in (-2, -1, 0, 1, 2):
            kill[np.clip(np.round(np.concatenate([positions, at[on]])).astype(int) + d, 0, len(prof) - 1)] = True
        if axis == 1:
            out[kill, :] = False
        else:
            out[:, kill] = False
        found += len(positions)
    return out, found


def separate(gray: np.ndarray, ink: np.ndarray, cfg: dict[str, Any],
             label_boxes: list[tuple[float, float, float, float]] | None = None) -> Separated:
    scfg = cfg["separate"]
    notes: list[str] = []
    h, w = ink.shape
    n, lab, st, cen = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    hmin, hmax = scfg["text_height_px"]

    # ---- candidate small components
    small = [i for i in range(1, n) if max(st[i, 2], st[i, 3]) <= 2.2 * hmax and st[i, 3] >= 4]
    round_ = {i for i in small if _is_round(lab, i, st)}
    round_ |= _broken_rings(ink, lab, st, [i for i in small if i not in round_], 1.1 * hmax)
    # character height = median height of small, non-round components of plausible size
    hs = [st[i, 3] for i in small if i not in round_ and hmin <= st[i, 3] <= hmax]
    ch = float(np.median(hs)) if hs else 0.5 * (hmin + hmax)

    # ---- text: small components chained into rows (horizontal) or columns (rotated text)
    cand = [i for i in small if max(st[i, 2], st[i, 3]) <= 2.0 * ch and i not in round_]
    parent = {i: i for i in cand}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for ai, a in enumerate(cand):
        xa, ya, wa, ha = st[a, :4]
        for b in cand[ai + 1:]:
            xb, yb, wb, hb = st[b, :4]
            gx = max(0, max(xa, xb) - min(xa + wa, xb + wb))
            gy = max(0, max(ya, yb) - min(ya + ha, yb + hb))
            oy = min(ya + ha, yb + hb) - max(ya, yb)
            ox = min(xa + wa, xb + wb) - max(xa, xb)
            row = gx <= 0.9 * ch and oy >= 0.35 * min(ha, hb)
            col = gy <= 0.9 * ch and ox >= 0.35 * min(wa, wb)
            if row or col:
                parent[find(a)] = find(b)
    groups: dict[int, list[int]] = {}
    for i in cand:
        groups.setdefault(find(i), []).append(i)

    is_text = np.zeros(n, bool)
    boxes: list[tuple[int, int, int, int]] = []
    for g in groups.values():
        if len(g) < 2:
            continue
        x0 = min(st[i, 0] for i in g)
        y0 = min(st[i, 1] for i in g)
        x1 = max(st[i, 0] + st[i, 2] for i in g)
        y1 = max(st[i, 1] + st[i, 3] for i in g)
        is_text[g] = True
        boxes.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))

    # ---- label boxes from the VLM: every small component inside one is text
    if label_boxes:
        for bx, by, bw, bh in label_boxes:
            for i in small:
                if i in round_:
                    continue
                cx, cy = cen[i]
                if bx - 0.2 * bw <= cx <= bx + 1.2 * bw and by - 0.3 * bh <= cy <= by + 1.3 * bh:
                    is_text[i] = True

    # ---- marks: remaining small isolated non-round components (arrowheads, specks)
    is_mark = np.zeros(n, bool)
    for i in small:
        if is_text[i] or i in round_:
            continue
        if max(st[i, 2], st[i, 3]) <= 1.6 * ch:
            is_mark[i] = True

    text = is_text[lab]
    marks = is_mark[lab]
    geometry = ink & ~text & ~marks

    # ---- light annotation strokes: darker than paper but not part of the main ink
    near = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    light = (gray < 232) & ~near
    nl, llab, lst, _ = cv2.connectedComponentsWithStats(light.astype(np.uint8), connectivity=8)
    m = 4
    border = ((lst[:, 0] <= m) | (lst[:, 1] <= m) | (lst[:, 0] + lst[:, 2] >= w - m)
              | (lst[:, 1] + lst[:, 3] >= h - m))
    keep = (np.maximum(lst[:, 2], lst[:, 3]) >= 0.8 * ch) & (lst[:, cv2.CC_STAT_AREA] >= 10) & ~border
    keep[0] = False
    light = keep[llab]
    light, grid = drop_paper_grid(light)
    if grid:
        notes.append(f"{grid} ruled / graph paper lines left out of the faint lines")

    notes.append(f"separated: {len(boxes)} text groups (char height ~{ch:.0f} px), "
                 f"{int(is_mark.sum())} arrowheads/specks, {len(round_)} small round loops kept")
    return Separated(geometry, text, marks, light, boxes, ch, notes)
