"""The second drawing of a sketch: a model-written script, fitted to the ink.

`pipeline.convert` traces the ink. With `engine: both` it also asks the model to redraw the part as a
script (drawloop), puts that script on the ink (scriptfit) and writes it beside the traced drawing as
`<name>.script.*`. Our code cannot tell reliably which of the two is right, so the user is shown both.
Nothing here may lose the traced drawing: every failure is returned as a note, never raised.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .drawloop import draw_loop
from .export import Drawing, write_drawing_json, write_dxf, write_svg
from .geometry_model import check_sizes
from .scriptfit import changes_text, fit_script

STEP = 3.0  # px between the points of a traced stroke handed to the fit


def prim_polyline(p: Any, step: float = STEP) -> np.ndarray:
    """A traced stroke (line, arc or circle of beautify) as a polyline in the cleaned frame."""
    if p.kind == "line":
        a, b = np.array(p.p1, float), np.array(p.p2, float)
        k = max(2, int(np.linalg.norm(b - a) / step) + 1)
        return a + (b - a) * np.linspace(0, 1, k)[:, None]
    if p.kind == "circle":
        a0, sweep = 0.0, 2 * math.pi
    else:
        a1 = math.atan2(p.p1[1] - p.c[1], p.p1[0] - p.c[0])
        a2 = math.atan2(p.p2[1] - p.c[1], p.p2[0] - p.c[0])
        am = math.atan2(p.pm[1] - p.c[1], p.pm[0] - p.c[0])
        sweep = (a2 - a1) % (2 * math.pi)
        if (am - a1) % (2 * math.pi) > sweep:  # the arc runs the other way round
            sweep -= 2 * math.pi
        a0 = a1
    r = p.r if p.r > 0 else math.dist(p.c, p.p1)
    n = max(8, int(abs(sweep) * r / step) + 1)
    ang = a0 + np.linspace(0, sweep, n)
    return np.c_[p.c[0] + r * np.cos(ang), p.c[1] + r * np.sin(ang)]


def to_page(pts: np.ndarray, rotation_deg: float, pivot: tuple[float, float]) -> np.ndarray:
    """The cleaned frame back to page pixels: undo the straightening turn."""
    a = math.radians(-rotation_deg)
    ca, sa = math.cos(a), math.sin(a)
    x, y = pts[:, 0] - pivot[0], pts[:, 1] - pivot[1]
    return np.c_[pivot[0] + ca * x - sa * y, pivot[1] + sa * x + ca * y]


def add_sizes(dr: Drawing, dims: list) -> list[dict]:
    """True DXF dimensions for the written sizes the drawing contains. Returns each size's record
    (text, kind, value, status "bound" or "unbound", the entities it was found on)."""
    records = [{"text": d.text, "kind": d.kind, "value": d.value, "count": getattr(d, "count", 1) or 1,
                "status": "read", "reason": "", "bound": [], "bbox": None}
               for d in dims if d.status != "rejected"]
    part = [e for _, e in dr.entities if e.layer == "OUTLINE"]
    check_sizes(records, [part], dr)
    return records


def make(bgr: np.ndarray, ink: np.ndarray, gray: np.ndarray, dims: list, cl: Any, cfg: dict[str, Any],
         cache: Path) -> tuple[Drawing | None, dict[str, Any], str]:
    """(drawing, info for the report, note). The drawing is None when no script could be made; the
    note then says why in plain words."""
    result = draw_loop(bgr, ink, gray, dims, cfg, cache, rounds=1)
    if result.best is None:
        why = result.error or next((a.error for a in result.attempts if a.error), "")
        return None, {}, f"no second drawing: the model's script could not be used ({why or 'no answer'})"
    content = result.attempts[result.best].content.split("</think>")[-1]
    part = [to_page(prim_polyline(p), cl.rotation_deg, cl.pivot) for p in cl.outline]
    ann = [to_page(prim_polyline(p), cl.rotation_deg, cl.pivot) for p in cl.annotation]
    fit = fit_script(content, ink, part, ann, dims)
    dr = fit.drawing
    sizes = add_sizes(dr, dims)
    info = {"fitted": fit.fitted, "quality": round(float(fit.quality), 3),
            "original_quality": round(float(fit.original_quality), 3), "fit_note": fit.note,
            "changes": changes_text(fit.changes) if fit.fitted else "the script was kept as written",
            "sizes_found": [r["text"] for r in sizes if r["status"] == "bound"],
            "sizes_missing": [r["text"] for r in sizes if r["status"] != "bound"],
            "dimensions": [{k: r[k] for k in ("text", "kind", "value", "status", "reason", "bound")}
                          for r in sizes], "attempts": len(result.attempts),
            "entities": len(dr.entities)}
    return dr, info, ""


def write(dr: Drawing, info: dict[str, Any], out_dir: Path, name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Write `<name>.script.dxf/.svg/.drawing.json` and return the report's `alternative` entry."""
    write_dxf(dr, out_dir / f"{name}.script.dxf", cfg)
    write_svg(dr, out_dir / f"{name}.script.svg", cfg)
    write_drawing_json(dr, out_dir / f"{name}.script.drawing.json", {"units": "mm"})
    return {"kind": "script", "units": "mm", **info,
            "files": {"dxf": f"{name}.script.dxf", "svg": f"{name}.script.svg",
                      "drawing": f"{name}.script.drawing.json"}}


def alternative(bgr: np.ndarray, ink: np.ndarray, gray: np.ndarray, dims: list, cl: Any, cfg: dict[str, Any],
                cache: Path, out_dir: Path, name: str) -> tuple[dict[str, Any] | None, str]:
    """(`alternative` entry, "") or (None, a plain note). Never raises."""
    try:
        dr, info, note = make(bgr, ink, gray, dims, cl, cfg, cache)
        if dr is None:
            return None, note
        return write(dr, info, out_dir, name, cfg), ""
    except Exception as e:  # noqa: BLE001 - the traced drawing must never be lost to this
        for ext in (".dxf", ".svg", ".drawing.json"):  # no half-written second drawing
            (out_dir / f"{name}.script{ext}").unlink(missing_ok=True)
        return None, f"no second drawing: the script could not be drawn ({type(e).__name__})"
