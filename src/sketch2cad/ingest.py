"""Load a drawing (PDF / PNG / JPG / TIFF / BMP) into a grayscale page image.

The original file is never modified; its SHA-256 identifies the job. PDFs are rasterised with
pypdfium2 (BSD/Apache) at a chosen DPI, so pixel → paper-mm is known exactly. For images the
DPI is read from the file metadata when present; otherwise paper size is unknown.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
PDF_EXT = {".pdf"}
MM_PER_INCH = 25.4


class IngestError(ValueError):
    pass


@dataclass
class Page:
    gray: np.ndarray  # uint8, ink dark on light
    px_per_mm: float | None  # paper scale, if known (PDF render DPI or image metadata)
    dpi: float | None
    source_kind: str  # "pdf" | "image"
    page_index: int
    page_count: int
    source_sha256: str
    has_vector_content: bool = False  # PDF page contains vector paths (a born-digital drawing)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _image_dpi(path: Path) -> float | None:
    try:
        from PIL import Image  # optional (installed with the OCR extra)
    except ImportError:
        return None
    try:
        with Image.open(path) as im:
            dpi = im.info.get("dpi")
    except Exception:  # noqa: BLE001 - metadata is best effort
        return None
    if not dpi:
        return None
    x = float(dpi[0])
    # 72/96 dpi are screen defaults written by many tools, not a real scan resolution.
    return x if x >= 100 else None


def load_page(path: str | Path, page: int = 0, dpi: float = 300.0) -> Page:
    path = Path(path)
    if not path.is_file():
        raise IngestError(f"file not found: {path}")
    ext = path.suffix.lower()
    digest = sha256_file(path)

    if ext in PDF_EXT:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        try:
            n = len(pdf)
            if not 0 <= page < n:
                raise IngestError(f"page {page + 1} requested, PDF has {n} page(s)")
            pg = pdf[page]
            bitmap = pg.render(scale=dpi / 72.0, grayscale=True)
            arr = bitmap.to_numpy()
            gray = arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
            has_vec = any(obj.type == pdfium.raw.FPDF_PAGEOBJ_PATH for obj in pg.get_objects())
        finally:
            pdf.close()
        return Page(
            np.ascontiguousarray(gray), dpi / MM_PER_INCH, dpi, "pdf", page, n, digest, has_vec
        )

    if ext in IMAGE_EXT:
        if page != 0:
            raise IngestError("images have a single page")
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)  # applies EXIF orientation
        if img is None:
            raise IngestError(f"could not decode image: {path.name}")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found = _image_dpi(path)
        return Page(gray, found / MM_PER_INCH if found else None, found, "image", 0, 1, digest)

    raise IngestError(f"unsupported file type {ext!r}; use PDF, PNG, JPG, TIFF or BMP")


def page_count(path: str | Path) -> int:
    path = Path(path)
    if path.suffix.lower() in PDF_EXT:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        try:
            return len(pdf)
        finally:
            pdf.close()
    return 1


STROKE_STEP = 30  # grey levels a stroke differs from its local background
LIGHT_MARGIN = 1.5  # light strokes must outnumber dark ones this much to call a page light-on-dark
SHEET_MIN_AREA = 0.08  # the drawing sheet's frame covers at least this share of the screenshot
SHEET_INSET = 4  # px cut inside the frame, so its border lines are not traced as part edges
SHEET_MIN_SIDE = 1500  # a cut sheet smaller than this (long side, px) is enlarged to it


def light_on_dark(gray: np.ndarray) -> bool:
    """Are the thin strokes lighter than the paper around them? The page's overall brightness
    cannot tell: a photo of dark ink on grey-blue card is as dark overall as a dark-mode screen.
    So compare each pixel with its local background (a median over ~20 px) and count the
    strokes that stand out darker against those that stand out lighter."""
    bg = cv2.medianBlur(gray, 21).astype(np.int16)
    diff = gray.astype(np.int16) - bg
    dark = int((diff < -STROKE_STEP).sum())
    light = int((diff > STROKE_STEP).sum())
    return light > LIGHT_MARGIN * max(dark, 1)


def normalise(gray: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Make any input look like ink on paper: dark on light, and only the drawing.

    * A light-on-dark page (a CAD program in dark mode, a photo of a screen) is inverted.
    * On such a screenshot the drawing sheet sits among toolbars and panels, which the tracer
      would read as geometry; the page is cut to the sheet's frame, the largest four-cornered
      outline. Only screenshots are cut: on paper, the largest rectangle can be the part itself.

    Returns the page and a note per change made."""
    notes: list[str] = []
    if not light_on_dark(gray):
        return gray, notes
    gray = 255 - gray
    notes.append("light lines on a dark background (a screenshot?): colours inverted")
    h, w = gray.shape
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        if cw * ch < SHEET_MIN_AREA * w * h or cw > 0.97 * w or ch > 0.97 * h:
            continue
        if len(cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)) != 4:
            continue
        if best is None or cw * ch > best[2] * best[3]:
            best = (x, y, cw, ch)
    if best is not None:
        x, y, cw, ch = best
        k = SHEET_INSET
        gray = np.ascontiguousarray(gray[y + k : y + ch - k, x + k : x + cw - k])
        notes.append(
            f"cut to the drawing sheet ({cw} x {ch} px of {w} x {h}): the rest is the program"
        )
        long_side = max(gray.shape)
        if long_side < SHEET_MIN_SIDE:  # a sheet shown small on screen: 1-px lines break up
            k2 = SHEET_MIN_SIDE / long_side
            gray = cv2.resize(gray, None, fx=k2, fy=k2, interpolation=cv2.INTER_CUBIC)
            notes.append(f"the sheet is small on screen ({long_side} px): enlarged {k2:.1f}x")
    return gray, notes
