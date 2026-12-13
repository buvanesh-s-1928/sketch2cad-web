"""DXF writing (LINE/ARC/CIRCLE only, fixed layers, mm) and reading (for ground truth and checks)."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import ezdxf
from ezdxf import recover

from .geometry import PRIMITIVES, Arc, Circle, Entity, Line, Polyline, ReadReport

FLATTEN_SAGITTA_MM = 0.01


class DxfWriteError(ValueError):
    pass


def write_dxf(entities: Iterable[Entity], path: str | os.PathLike[str], cfg: dict[str, Any]) -> Path:
    """Write primitives to a DXF. Rejects anything that is not LINE/ARC/CIRCLE on a known layer.

    The file is written to a temporary name first and then moved into place, so a crash never
    leaves a half-written DXF behind.
    """
    dcfg = cfg["dxf"]
    layers: dict[str, list[Any]] = dcfg["layers"]
    doc = ezdxf.new(dcfg["version"], setup=["linetypes"])
    doc.header["$INSUNITS"] = int(dcfg["insunits"])
    doc.header["$MEASUREMENT"] = 1  # metric
    for name, (color, linetype) in layers.items():
        doc.layers.add(name, color=int(color), linetype=str(linetype))
    msp = doc.modelspace()

    for e in entities:
        if not isinstance(e, PRIMITIVES):
            raise DxfWriteError(f"only LINE/ARC/CIRCLE may be written, got {type(e).__name__}")
        if e.layer not in layers:
            raise DxfWriteError(f"unknown layer {e.layer!r}; allowed: {sorted(layers)}")
        attribs = {"layer": e.layer}
        if isinstance(e, Line):
            msp.add_line(e.start, e.end, dxfattribs=attribs)
        elif isinstance(e, Circle):
            msp.add_circle(e.center, e.radius, dxfattribs=attribs)
        else:
            msp.add_arc(e.center, e.radius, e.start_angle, e.end_angle, dxfattribs=attribs)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".dxf", dir=out.parent)
    os.close(fd)
    try:
        doc.saveas(tmp)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return out


# ---------------------------------------------------------------- reading


def _xy(v: Any) -> tuple[float, float]:
    return (float(v[0]), float(v[1]))


def _angle(center: tuple[float, float], p: tuple[float, float]) -> float:
    return math.degrees(math.atan2(p[1] - center[1], p[0] - center[0])) % 360.0


def _convert(e: Any, layer: str) -> Entity | None:
    """One DXF primitive → our entity in WCS. Handles mirrored (extrusion -Z) arcs and circles."""
    kind = e.dxftype()
    if kind == "LINE":
        return Line(_xy(e.dxf.start), _xy(e.dxf.end), layer)
    if kind in ("CIRCLE", "ARC"):
        ocs = e.ocs()
        center = _xy(ocs.to_wcs(e.dxf.center))
        radius = float(e.dxf.radius)
        if kind == "CIRCLE":
            return Circle(center, radius, layer)
        sp, ep = _xy(e.start_point), _xy(e.end_point)  # WCS
        if e.dxf.extrusion[2] < 0:  # mirrored: the CCW arc in WCS runs end → start
            sp, ep = ep, sp
        return Arc(center, radius, _angle(center, sp), _angle(center, ep), layer)
    return None


def read_dxf(
    path: str | os.PathLike[str] | bytes,
    block_layer: Callable[[str], str | None] | None = None,
) -> tuple[list[Entity], ReadReport]:
    """Read modelspace geometry from a DXF (file path or raw bytes).

    - LINE/ARC/CIRCLE are kept as-is.
    - LWPOLYLINE/POLYLINE are exploded into LINE/ARC.
    - SPLINE/ELLIPSE are flattened into a Polyline (ground truth only).
    - INSERT (blocks) are exploded; `block_layer(block_name)` may assign a layer to their contents.
    - Everything else (TEXT, DIMENSION, HATCH, ...) is skipped and counted in the report.
    """
    import io

    data = path if isinstance(path, bytes) else Path(path).read_bytes()
    doc, _auditor = recover.read(io.BytesIO(data))
    report = ReadReport()
    out: list[Entity] = []

    def visit(entity: Any, forced_layer: str | None, depth: int) -> None:
        kind = entity.dxftype()
        layer = forced_layer or str(entity.dxf.layer)
        if kind in ("LINE", "ARC", "CIRCLE"):
            conv = _convert(entity, layer)
            if conv is not None:
                out.append(conv)
                ReadReport._bump(report.kept, kind)
            return
        if kind in ("LWPOLYLINE", "POLYLINE"):
            for v in entity.virtual_entities():
                conv = _convert(v, layer)
                if conv is not None:
                    out.append(conv)
            ReadReport._bump(report.converted, kind)
            return
        if kind in ("SPLINE", "ELLIPSE"):
            pts = tuple(_xy(p) for p in entity.flattening(FLATTEN_SAGITTA_MM))
            if len(pts) >= 2:
                out.append(Polyline(pts, False, layer))
                ReadReport._bump(report.converted, kind)
            else:
                ReadReport._bump(report.skipped, kind)
            return
        if kind == "INSERT" and depth < 8:
            name = str(entity.dxf.name)
            inner = (block_layer(name) if block_layer else None) or forced_layer
            for v in entity.virtual_entities():
                visit(v, inner, depth + 1)
            ReadReport._bump(report.converted, "INSERT")
            return
        ReadReport._bump(report.skipped, kind)

    for entity in doc.modelspace():
        visit(entity, None, 0)
    return out, report
