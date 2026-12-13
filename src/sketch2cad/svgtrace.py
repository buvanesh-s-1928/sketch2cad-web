"""Use an image-to-SVG model's drawing in place of our own trace (benchmarks; nothing here calls a model).

`svgread` says which shapes of the answer are part edges and which are annotation, and where the texts
are. This puts them on the page the pipeline works on, as the same things the tracer would have made:

* strokes (`vectorize.Prim`, page px): exact lines, circles and arcs where the SVG is exact; a curve, and a
  polyline of many tiny steps (a traced-looking line), go through the tracer's own chain fitter, so a wavy
  run becomes the fewest lines and arcs; a few long straight pieces stay as the lines they are. Annotation
  strokes carry `layer == "DIM"`, which is how `pipeline.convert(inject=...)` hands the classes on.
* the labels (`read.Dim`) from the texts, parsed with the reader's own label grammar; a text that is not a
  dimension (a title, a note) is kept as a rejected one, as the reader does.
* the page's mapping: the model sees the picture padded to a centred square (`PIL.ImageOps.pad`) and draws on
  its viewBox; image px = (viewBox fraction * long side) - padding offset; then the page homography.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .gtools import fit_circle_taubin
from .read import Dim, parse_label_full
from .svgread import SvgDoc, SvgShape, parse_svg
from .vectorize import Prim, fit_chain

DENSE = 0.012  # a straight run whose pieces are mostly shorter than this share of the drawing is a traced line
SAMPLE_PX = 2.5  # spacing of the points a stroke carries as its "pixels"
CHAR_OF_FONT = 0.72  # height of a digit, as a share of the font size


@dataclass
class Injected:
    dims: list[Dim]
    prims: list[Prim]  # layer "DIM" = annotation
    char_height: float
    notes: list[str] = field(default_factory=list)
    cleanup: bool = True  # False: the strokes are used as given
    doc: SvgDoc | None = None


class PageMap:
    """SVG user units -> page px, for an image of `size` (w, h) the model saw padded to a square."""

    def __init__(self, doc: SvgDoc, size: tuple[int, int], loaded: tuple[int, int], H: np.ndarray):
        vx, vy, vw, vh = doc.view
        w, h = size
        side = max(w, h)
        self.v0 = np.array([vx, vy])
        self.vsize = np.array([vw, vh])
        self.side = side
        self.pad = np.array([(side - w) / 2, (side - h) / 2])
        self.to_loaded = np.array([loaded[0] / w, loaded[1] / h])
        self.H = H
        a = self.points(np.array([[vx + vw / 2, vy + vh / 2], [vx + vw / 2 + 1, vy + vh / 2]]))
        self.unit_px = float(np.hypot(*(a[1] - a[0])))  # page px per user unit

    def frame(self, size: tuple[int, int]) -> tuple[float, float, float, float]:
        """The image's area inside the viewBox, user units (for svgread rule 2)."""
        w, h = size
        f0 = self.pad / self.side
        f1 = (self.pad + [w, h]) / self.side
        x0, y0 = self.v0 + f0 * self.vsize
        x1, y1 = self.v0 + f1 * self.vsize
        return float(x0), float(y0), float(x1), float(y1)

    def points(self, pts: np.ndarray) -> np.ndarray:
        img = ((pts - self.v0) / self.vsize * self.side - self.pad) * self.to_loaded
        return cv2.perspectiveTransform(np.float32(img).reshape(-1, 1, 2), self.H).reshape(-1, 2).astype(float)


def _densify(p: np.ndarray, step: float = SAMPLE_PX) -> np.ndarray:
    out = [p[:1]]
    for a, b in zip(p[:-1], p[1:]):
        n = max(1, int(math.dist(a, b) / step))
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.concatenate(out)


def _line(a: np.ndarray, b: np.ndarray, layer: str, width: float) -> Prim | None:
    if math.dist(a, b) < 1.0:
        return None
    return Prim("line", tuple(a), tuple(b), support=_densify(np.array([a, b])), layer=layer, width=width, dark=200.0)


def _runs(straight: np.ndarray) -> list[tuple[int, int, bool]]:
    """(first point, last point, straight) of each run of segments of one kind."""
    out, i = [], 0
    while i < len(straight):
        j = i
        while j + 1 < len(straight) and straight[j + 1] == straight[i]:
            j += 1
        out.append((i, j + 1, bool(straight[i])))
        i = j + 1
    return out


def prims_of(shape: SvgShape, page: PageMap, vcfg: dict, size: float, dense_len: float) -> list[Prim]:
    layer = "OUTLINE" if shape.role == "part" else "DIM"
    width = shape.stroke_width * page.unit_px
    out: list[Prim] = []
    if shape.circle is not None:
        cx, cy, r = shape.circle
        t = np.linspace(0, 2 * math.pi, 49)[:-1]
        pts = page.points(np.c_[cx + r * np.cos(t), cy + r * np.sin(t)])
        fit = fit_circle_taubin(pts)
        if fit is not None:
            c = (fit[0], fit[1])
            t = np.linspace(0, 2 * math.pi, max(16, int(2 * math.pi * fit[2] / SAMPLE_PX)))
            sup = np.c_[c[0] + fit[2] * np.cos(t), c[1] + fit[2] * np.sin(t)]
            return [Prim("circle", c=c, r=fit[2], rmse=fit[3], support=sup, layer=layer, width=width, dark=200.0)]
    for sp in shape.subpaths:
        pts = page.points(sp.pts)
        straight = sp.straight if sp.straight is not None and len(sp.straight) == len(pts) - 1 else np.ones(
            len(pts) - 1, bool)
        for i, j, is_straight in _runs(straight):
            run = pts[i:j + 1]
            closed_all = sp.closed and i == 0 and j == len(pts) - 1
            seg = np.hypot(*np.diff(run, axis=0).T)
            if is_straight and len(run) >= 2 and not (len(seg) >= 4 and float(np.median(seg)) < dense_len):
                new = [_line(a, b, layer, width) for a, b in zip(run[:-1], run[1:])]
                out += [n for n in new if n is not None]
                continue
            chain = _densify(run)
            if len(chain) < 3 and not closed_all:
                n = _line(run[0], run[-1], layer, width)
                out += [n] if n is not None else []
                continue
            for p in fit_chain(chain, closed_all, vcfg, size):
                p.layer, p.width, p.dark = layer, width, 200.0
                out.append(p)
    return out


def injection(content: str, size: tuple[int, int], cfg: dict, cleanup: bool = True):
    """The `inject` argument of `pipeline.convert` for a model answer `content` about an image of `size` (w, h)."""
    doc_holder: list[SvgDoc] = []

    def make(bgr: np.ndarray, restored) -> Injected:
        h, w = bgr.shape[:2]
        # the frame of rule 2 needs the page map, which needs the viewBox: read the viewBox first
        first = parse_svg(content)
        page = PageMap(first, size, (w, h), restored.H)
        doc = parse_svg(content, page.frame(size))
        doc_holder.append(doc)
        return build(doc, page, cfg, cleanup)

    return make


def build(doc: SvgDoc, page: PageMap, cfg: dict, cleanup: bool = True) -> Injected:
    vcfg = cfg["vectorize"]
    part_pts = [page.points(sp.pts) for s in doc.geometry for sp in s.subpaths]
    allp = np.concatenate(part_pts) if part_pts else np.zeros((1, 2))
    size = float(max(np.ptp(allp[:, 0]), np.ptp(allp[:, 1]), 1.0))
    dense_len = DENSE * size
    prims: list[Prim] = []
    for s in doc.shapes:
        prims += prims_of(s, page, vcfg, size, dense_len)
    dims: list[Dim] = []
    heights = []
    for t in doc.texts:
        box = page.points(t.box())
        x0, y0 = box.min(axis=0)
        x1, y1 = box.max(axis=0)
        heights.append(CHAR_OF_FONT * t.size * page.unit_px)
        bbox = (float(x0), float(y0), float(x1), float(y1))
        p = parse_label_full(t.text)
        if p is None:
            dims.append(Dim(t.text, float("nan"), "unknown", status="rejected",
                            reason="text does not match the dimension grammar", bbox=bbox))
        else:
            dims.append(Dim(t.text, p["value"], p["kind"], p["count"], bbox=bbox))
    ch = float(np.median([h for t, h in zip(doc.texts, heights) if parse_label_full(t.text)] or heights or [0.0]))
    n_ann = sum(p.layer == "DIM" for p in prims)
    notes = [f"svg: {len(doc.geometry)} part shapes, {len(doc.annotation)} annotation shapes, {len(doc.texts)} texts "
             f"-> {len(prims) - n_ann} part strokes, {n_ann} annotation"]
    notes += [f"svg: {n}" for n in doc.notes]
    return Injected(dims, prims, ch, notes, cleanup, doc)


def page_polylines(doc: SvgDoc, page: PageMap) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """(part, annotation) shapes as polylines in page px (for the script fit and masks)."""
    def lines(shapes: list[SvgShape]) -> list[np.ndarray]:
        return [page.points(sp.pts) for s in shapes for sp in s.subpaths if len(sp.pts) > 1]

    return lines(doc.geometry), lines(doc.annotation)
