"""Write the result: DXF R2010 (mm, fixed layers, true DIMENSION entities), layered SVG, report.

Extends viswes `dxf_io.write_dxf` (atomic write, layer table from config).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ezdxf

from .geometry import Arc, Circle, Entity, Line

# line styles ezdxf's standard set does not include: name -> (description, [total length, dash, gap, ...])
LINETYPES = {"HIDDEN": ("Hidden __ __ __ __ __", [9.525, 6.35, -3.175])}


@dataclass
class DimOut:
    """A dimension to draw, already in mm."""

    kind: str  # linear | diameter | radius | text
    text: str
    p1: tuple[float, float] = (0.0, 0.0)
    p2: tuple[float, float] = (0.0, 0.0)
    base: tuple[float, float] = (0.0, 0.0)  # linear: a point on the dimension line
    angle: float = 0.0  # linear: 0 = horizontal, 90 = vertical; radial: leader angle
    center: tuple[float, float] = (0.0, 0.0)
    radius: float = 0.0
    entity: str = ""


@dataclass
class Drawing:
    entities: list[tuple[str, Entity]] = field(default_factory=list)  # (id, entity)
    dims: list[DimOut] = field(default_factory=list)


def _atomic_save(doc: Any, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".dxf", dir=out.parent)
    os.close(fd)
    try:
        doc.saveas(tmp)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def write_dxf(dr: Drawing, path: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    dcfg = cfg["dxf"]
    doc = ezdxf.new(dcfg["version"], setup=True)  # linetypes + standard styles + dimstyles
    doc.header["$INSUNITS"] = int(dcfg["insunits"])
    doc.header["$MEASUREMENT"] = 1
    doc.header["$LUNITS"] = 2
    for name, (color, linetype) in dcfg["layers"].items():
        # AutoCAD discards the whole file if a layer names a line style the file does not define
        lt = str(linetype)
        if lt not in doc.linetypes:
            if lt.upper() not in LINETYPES:
                raise ValueError(f"layer {name}: unknown line style {lt!r} (add its pattern to LINETYPES)")
            description, pattern = LINETYPES[lt.upper()]
            doc.linetypes.add(lt, pattern=pattern, description=description)
        if name not in doc.layers:
            doc.layers.add(name, color=int(color), linetype=str(linetype))
    th = float(dcfg.get("text_height", 3.5))
    ds = doc.dimstyles.duplicate_entry("EZDXF", "SK2CAD")
    ds.dxf.dimtxt = th
    ds.dxf.dimasz = th * 0.8
    ds.dxf.dimexe = th * 0.4
    ds.dxf.dimexo = th * 0.3
    ds.dxf.dimgap = th * 0.25
    ds.dxf.dimdec = 2
    ds.dxf.dimzin = 8  # suppress trailing zeros: 120 not 120.00
    ds.dxf.dimtad = 1
    ds.dxf.dimlunit = 2
    msp = doc.modelspace()
    for _eid, e in dr.entities:
        at = {"layer": e.layer}
        if isinstance(e, Line):
            msp.add_line(e.start, e.end, dxfattribs=at)
        elif isinstance(e, Circle):
            msp.add_circle(e.center, e.radius, dxfattribs=at)
        elif isinstance(e, Arc):
            msp.add_arc(e.center, e.radius, e.start_angle, e.end_angle, dxfattribs=at)
    n_dim = n_text = 0
    for d in dr.dims:
        at = {"layer": "DIM"}
        if d.kind == "linear":
            dim = msp.add_linear_dim(base=d.base, p1=d.p1, p2=d.p2, angle=d.angle, dimstyle="SK2CAD",
                                     text=d.text or "<>", dxfattribs=at)
            dim.render()
            n_dim += 1
        elif d.kind == "diameter":
            dim = msp.add_diameter_dim(center=d.center, radius=d.radius, angle=d.angle,
                                       dimstyle="SK2CAD", text=d.text or "<>", dxfattribs=at)
            dim.render()
            n_dim += 1
        elif d.kind == "radius":
            dim = msp.add_radius_dim(center=d.center, radius=d.radius, angle=d.angle,
                                     dimstyle="SK2CAD", text=d.text or "<>", dxfattribs=at)
            dim.render()
            n_dim += 1
        else:
            msp.add_text(d.text, height=th, dxfattribs={"layer": "TEXT", "insert": d.base})
            n_text += 1
    _atomic_save(doc, path)
    auditor = ezdxf.readfile(path).audit()
    if auditor.errors or auditor.fixes:
        # a file the checker has to repair is a file CAD programs may refuse: never hand it out
        problems = "; ".join(e.message for e in [*auditor.errors, *auditor.fixes][:5])
        Path(path).unlink(missing_ok=True)
        raise RuntimeError(f"the DXF failed its integrity check: {problems}")
    return {"dimensions": n_dim, "texts": n_text, "audit_errors": len(auditor.errors),
            "audit_fixes": len(auditor.fixes)}


def drawing_bbox(dr: Drawing, margin: float = 15.0) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) in mm (y up) around everything drawn, with a margin."""
    pts = []
    for _, e in dr.entities:
        if isinstance(e, Line):
            pts += [e.start, e.end]
        else:
            pts += [(e.center[0] - e.radius, e.center[1] - e.radius), (e.center[0] + e.radius, e.center[1] + e.radius)]
    for d in dr.dims:
        pts += [d.base, d.p1, d.p2] if d.kind in ("linear", "text") else [d.center]
    if not pts:
        pts = [(0, 0), (10, 10)]
    return (min(p[0] for p in pts) - margin, min(p[1] for p in pts) - margin,
            max(p[0] for p in pts) + margin, max(p[1] for p in pts) + margin)


def write_drawing_json(dr: Drawing, path: Path, extra: dict[str, Any] | None = None) -> None:
    """Plain geometry for the web viewer (it draws from data; nothing here is markup)."""
    ents = []
    for eid, e in dr.entities:
        d: dict[str, Any] = {"id": eid, "layer": e.layer}
        if isinstance(e, Line):
            d.update(type="line", p1=[round(v, 4) for v in e.start], p2=[round(v, 4) for v in e.end])
        elif isinstance(e, Circle):
            d.update(type="circle", c=[round(v, 4) for v in e.center], r=round(e.radius, 4))
        else:
            d.update(type="arc", c=[round(v, 4) for v in e.center], r=round(e.radius, 4),
                     a0=round(e.start_angle, 4), a1=round(e.end_angle, 4))
        ents.append(d)
    dims = [{"kind": d.kind, "text": d.text, "p1": list(d.p1), "p2": list(d.p2), "base": list(d.base),
             "angle": d.angle, "c": list(d.center), "r": d.radius, "entity": d.entity} for d in dr.dims]
    out = {"bbox": list(drawing_bbox(dr)), "entities": ents, "dims": dims}
    out.update(extra or {})
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


def drawing_from_json(data: dict[str, Any], removed: set[str] | None = None) -> Drawing:
    """The drawing written by `write_drawing_json`, without the entities in `removed` (a person
    deleting lines that should not be there). A removed circle takes its centre marks with it, and a
    dimension on a removed entity goes too."""
    gone = set(removed or ())
    gone |= {f"C{eid}{axis}" for eid in gone for axis in "hv"}
    dr = Drawing()
    for d in data["entities"]:
        if d["id"] in gone:
            continue
        if d["type"] == "line":
            e: Entity = Line(tuple(d["p1"]), tuple(d["p2"]), d["layer"])
        elif d["type"] == "circle":
            e = Circle(tuple(d["c"]), d["r"], d["layer"])
        else:
            e = Arc(tuple(d["c"]), d["r"], d["a0"], d["a1"], d["layer"])
        dr.entities.append((d["id"], e))
    for d in data["dims"]:
        if d["entity"] and d["entity"] in gone:
            continue
        dr.dims.append(DimOut(d["kind"], d["text"], tuple(d["p1"]), tuple(d["p2"]), tuple(d["base"]),
                              d["angle"], tuple(d["c"]), d["r"], d["entity"]))
    return dr


def write_svg(dr: Drawing, path: Path, cfg: dict[str, Any]) -> None:
    import svgwrite

    pts = []
    for _, e in dr.entities:
        if isinstance(e, Line):
            pts += [e.start, e.end]
        else:
            pts += [(e.center[0] - e.radius, e.center[1] - e.radius), (e.center[0] + e.radius, e.center[1] + e.radius)]
    for d in dr.dims:
        pts += [d.base, d.p1, d.p2] if d.kind in ("linear", "text") else [d.center]
    if not pts:
        pts = [(0, 0), (10, 10)]
    x0 = min(p[0] for p in pts) - 15
    x1 = max(p[0] for p in pts) + 15
    y0 = min(p[1] for p in pts) - 15
    y1 = max(p[1] for p in pts) + 15
    W, H = x1 - x0, y1 - y0
    svg = svgwrite.Drawing(str(path), size=(f"{W:.1f}mm", f"{H:.1f}mm"), viewBox=f"0 0 {W:.3f} {H:.3f}")
    T = lambda p: (p[0] - x0, y1 - p[1])  # noqa: E731 - mm y-up -> svg y-down
    style = {"OUTLINE": ("#111", 0.5, None), "CENTER": ("#c0392b", 0.25, "6,1.5,1,1.5"),
             "HIDDEN": ("#777", 0.3, "3,1.5"), "INFERRED": ("#8e44ad", 0.4, "2,1"),
             "DIM": ("#1e8449", 0.25, None), "TEXT": ("#b9770e", 0.25, None)}
    groups = {}
    for name, (col, w, dash) in style.items():
        g = svg.g(id=name, stroke=col, fill="none", stroke_width=w)
        if dash:
            g["stroke-dasharray"] = dash
        groups[name] = g
    for eid, e in dr.entities:
        g = groups.get(e.layer, groups["OUTLINE"])
        if isinstance(e, Line):
            g.add(svg.line(T(e.start), T(e.end), id=eid))
        elif isinstance(e, Circle):
            g.add(svg.circle(T(e.center), e.radius, id=eid))
        elif isinstance(e, Arc):
            s, en = e.start_point, e.end_point
            large = 1 if e.sweep > 180 else 0
            g.add(svg.path(d=f"M {T(s)[0]:.3f} {T(s)[1]:.3f} A {e.radius:.3f} {e.radius:.3f} 0 {large} 0 "
                             f"{T(en)[0]:.3f} {T(en)[1]:.3f}", id=eid))
    th = float(cfg["dxf"].get("text_height", 3.5))
    for d in dr.dims:
        if d.kind == "linear":
            g = groups["DIM"]
            if d.angle == 0:
                a, b = (d.p1[0], d.base[1]), (d.p2[0], d.base[1])
            else:
                a, b = (d.base[0], d.p1[1]), (d.base[0], d.p2[1])
            g.add(svg.line(T(d.p1), T(a)))
            g.add(svg.line(T(d.p2), T(b)))
            g.add(svg.line(T(a), T(b)))
            m = T(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
            g.add(svg.text(d.text, insert=(m[0], m[1] - 1), font_size=th, fill="#1e8449", stroke="none",
                           text_anchor="middle"))
        elif d.kind in ("diameter", "radius"):
            g = groups["DIM"]
            ang = math.radians(d.angle)
            rim = (d.center[0] + d.radius * math.cos(ang), d.center[1] + d.radius * math.sin(ang))
            out = (d.center[0] + (d.radius + 8) * math.cos(ang), d.center[1] + (d.radius + 8) * math.sin(ang))
            g.add(svg.line(T(rim), T(out)))
            g.add(svg.text(d.text, insert=T(out), font_size=th, fill="#1e8449", stroke="none"))
        else:
            groups["TEXT"].add(svg.text(d.text, insert=T(d.base), font_size=th, fill="#b9770e", stroke="none"))
    for g in groups.values():
        svg.add(g)
    svg.save()


def write_report(report: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
