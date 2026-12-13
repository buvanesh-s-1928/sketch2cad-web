"""Second engine: a fine-tuned vision model reads the sheet and answers with the geometry itself.

Selected with `engine: model`. The model's answer is data only: JSON in the format of
`docs/MODEL_OUTPUT.md`, checked number by number and turned into the same DXF / SVG / report as the
classic pipeline. Nothing in it is ever executed, and every drawing is marked as model-drawn so
that people check it.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .export import DimOut, Drawing, write_drawing_json, write_dxf, write_report, write_svg
from .geometry import Arc, Circle, Line
from .ingest import sha256_file
from .read import _encode, parse_label_full, post_chat

PROMPT = """This is a photo or scan of a hand-drawn engineering sketch. Return the part geometry as one JSON object and nothing else.
{"views":[{"name":"front","offset":[x,y],"entities":[...],"hidden":[...]}],"dimensions":[{"text":"as written","kind":"linear|diameter|radius|chamfer|pcd|angle","value":number}]}
Entities: {"type":"line","p1":[x,y],"p2":[x,y]} | {"type":"circle","center":[x,y],"radius":r} | {"type":"arc","center":[x,y],"radius":r,"start_angle":deg,"end_angle":deg}
Units are millimetres, true to the written dimensions. x points right, y points up. Arcs run counter-clockwise from start_angle to end_angle. Each view has its own origin at its lower-left corner; offset places that origin on the sheet, in millimetres.
"entities" are the visible part edges only (no dimension, extension, leader or centre lines); "hidden" are hidden edges."""

MAX_ENTITIES = 3000
MAX_DIMENSIONS = 500
MAX_COORD = 1e5


class BadAnswer(ValueError):
    """The model's answer cannot be turned into a drawing."""


def _num(v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise BadAnswer("not a number")
    f = float(v)
    if not math.isfinite(f) or abs(f) > MAX_COORD:
        raise BadAnswer("number out of range")
    return f


def _pt(v: Any, dx: float, dy: float) -> tuple[float, float]:
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise BadAnswer("not a point")
    return _num(v[0]) + dx, _num(v[1]) + dy


def _entity(e: Any, layer: str, dx: float, dy: float):
    if not isinstance(e, dict):
        raise BadAnswer("entity is not an object")
    kind = e.get("type")
    if kind == "line":
        a, b = _pt(e.get("p1"), dx, dy), _pt(e.get("p2"), dx, dy)
        if math.dist(a, b) < 1e-6:
            raise BadAnswer("line of zero length")
        return Line(a, b, layer)
    if kind in ("circle", "arc"):
        c, r = _pt(e.get("center"), dx, dy), _num(e.get("radius"))
        if r <= 0:
            raise BadAnswer("radius must be positive")
        if kind == "circle":
            return Circle(c, r, layer)
        return Arc(c, r, _num(e.get("start_angle")) % 360, _num(e.get("end_angle")) % 360, layer)
    raise BadAnswer(f"unknown entity type {str(kind)[:20]!r}")


def extract_json(content: str) -> dict:
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        raise BadAnswer("no JSON object in the answer")
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise BadAnswer(f"the JSON does not parse (cut off or malformed): {e.msg}") from None
    if not isinstance(data, dict):
        raise BadAnswer("the answer is not a JSON object")
    return data


def build_drawing(data: dict) -> tuple[Drawing, list[dict], list[str]]:
    """(drawing, dimension records, notes). Single bad entities are skipped and counted; an answer
    with no usable edge is an error."""
    views = data.get("views")
    if views is None and "entities" in data:  # one view written without the wrapper
        views = [data]
    if not isinstance(views, list) or not views:
        raise BadAnswer("no views")
    dr = Drawing()
    skipped, count, right = 0, 0, 0.0
    groups: list[list] = []  # the entities of each view
    for v in views:
        if not isinstance(v, dict):
            skipped += 1
            continue
        try:
            dx, dy = _pt(v["offset"], 0.0, 0.0) if "offset" in v else (None, 0.0)
        except BadAnswer:
            dx, dy = None, 0.0
        placed: list = []
        for key, layer in (("entities", "OUTLINE"), ("hidden", "HIDDEN")):
            items = v.get(key) or []
            for e in items if isinstance(items, list) else []:
                count += 1
                if count > MAX_ENTITIES:
                    raise BadAnswer(f"more than {MAX_ENTITIES} entities")
                try:
                    placed.append(_entity(e, layer, dx or 0.0, dy))
                except BadAnswer:
                    skipped += 1
        if not placed:
            continue
        xs = [p[0] for e in placed for p in ((e.start, e.end) if isinstance(e, Line) else
                                             ((e.center[0] - e.radius, 0), (e.center[0] + e.radius, 0)))]
        if dx is None and dr.entities:  # no position given: place the view to the right of the others
            shift = right + 20.0 - min(xs)
            placed = [_shifted(e, shift) for e in placed]
            xs = [x + shift for x in xs]
        right = max(right, max(xs))
        groups.append(placed)
        for e in placed:
            dr.entities.append((f"E{len(dr.entities)}", e))
    if not any(e.layer == "OUTLINE" for _, e in dr.entities):
        raise BadAnswer("no usable part edges")

    records = []
    items = data.get("dimensions") or []
    for d in (items if isinstance(items, list) else [])[:MAX_DIMENSIONS]:
        if not isinstance(d, dict):
            continue
        text = re.sub(r"[\x00-\x1f\x7f]", "", str(d.get("text", "")))[:80].strip()
        parsed = parse_label_full(text) if text else None
        try:
            value = parsed["value"] if parsed else _num(d.get("value"))
        except BadAnswer:
            continue
        kind = parsed["kind"] if parsed else str(d.get("kind", "linear"))[:12].lower()
        records.append({"text": text or f"{value:g}", "kind": kind, "value": value,
                        "count": parsed["count"] if parsed else 1,
                        "status": "read", "reason": "", "bound": [], "bbox": None})
    check_sizes(records, groups, dr)
    notes = [f"{len(dr.entities)} entities drawn by the model from {len(views)} view(s)"]
    if skipped:
        notes.append(f"{skipped} unusable entries in the model's answer were skipped")
    return dr, records, notes


def check_sizes(records: list[dict], groups: list[list], dr: Drawing) -> None:
    """Does the model's geometry contain each written size? A size it does is "bound" (and gets a
    true DIMENSION entity); one it does not is flagged, which catches invented or mis-sized shapes."""
    ids = {id(e): i for i, e in dr.entities}
    lanes: dict[tuple[int, int], int] = {}
    for d in records:
        v, kind = d["value"], d["kind"]
        tol = max(0.05, 0.002 * abs(v))
        if kind in ("diameter", "radius"):
            want = v / 2 if kind == "diameter" else v
            hits = [e for g in groups for e in g
                    if isinstance(e, Circle if kind == "diameter" else (Arc, Circle)) and abs(e.radius - want) <= tol]
            if hits:
                e = hits[0]
                angle = 45.0 if isinstance(e, Circle) else (e.start_angle + e.sweep / 2) % 360
                dr.dims.append(DimOut(kind, d["text"], center=e.center, radius=e.radius, angle=angle,
                                      entity=ids[id(e)]))
                d.update(status="bound", bound=[ids[id(h)] for h in hits[: max(1, d["count"])]])
                continue
        elif kind == "linear":
            if _add_linear(d, groups, dr, tol, ids, lanes):
                continue
        else:
            d["reason"] = "this kind of size is not checked against the drawing"
            continue
        d.update(status="unbound", reason="nothing in the drawing has this size")


def _add_linear(d: dict, groups: list[list], dr: Drawing, tol: float, ids: dict, lanes: dict) -> bool:
    """A horizontal or vertical distance (or a straight edge's length) equal to the value. Several
    pairs of points can be that far apart by chance, so the likeliest meaning wins: the view's
    overall size, then one whole edge, then two corners, then anything involving a hole centre."""
    v = d["value"]
    best = None  # (rank, view, axis, point, point, entity ids)
    for gi, g in enumerate(groups):
        pts = []  # (point, entity id, is a centre)
        for e in g:
            if isinstance(e, Line):
                pts += [(e.start, ids[id(e)], False), (e.end, ids[id(e)], False)]
            else:
                pts.append((e.center, ids[id(e)], True))
        ext = _extent(g)
        for axis in (0, 1):
            lo, hi = ext[0][axis], ext[1][axis]
            order = sorted(pts, key=lambda t: t[0][axis])
            vals = np.array([t[0][axis] for t in order])
            for i, (pa, ea, ca) in enumerate(order):
                j0 = int(np.searchsorted(vals, vals[i] + v - tol))
                for pb, eb, cb in order[j0:]:
                    if pb[axis] - pa[axis] > v + tol:
                        break
                    if ca or cb:
                        rank = 3
                    elif pa[axis] - lo <= tol and hi - pb[axis] <= tol:
                        rank = 0
                    elif ea == eb:
                        rank = 1
                    else:
                        rank = 2
                    if best is None or rank < best[0]:
                        best = (rank, gi, axis, pa, pb, sorted({ea, eb}))
            if hi - lo > 0 and abs(hi - lo - v) <= tol and (best is None or best[0] > 0):
                # overall size reached by a curve rather than a corner: bound, nothing to anchor to
                best = (0, gi, axis, None, None, [])
    if best is None or best[0] > 1:
        for g in groups:  # a slanted edge of that length beats a chance pair of points
            for e in g:
                if isinstance(e, Line) and abs(e.length - v) <= tol:
                    d.update(status="bound", bound=[ids[id(e)]])
                    return True
    if best is None:
        return False
    _, gi, axis, pa, pb, bound = best
    d.update(status="bound", bound=bound)
    if pa is not None:
        lane = lanes.get((gi, axis), 0)
        lanes[(gi, axis)] = lane + 1
        low = _extent(groups[gi])[0][1 - axis] - 10.0 - 8.0 * lane
        base = (pa[0], low) if axis == 0 else (low, pa[1])
        dr.dims.append(DimOut("linear", d["text"], p1=pa, p2=pb, base=base, angle=90.0 * axis))
    return True


def _extent(g: list) -> tuple[tuple[float, float], tuple[float, float]]:
    pts = []
    for e in g:
        if isinstance(e, Line):
            pts += [e.start, e.end]
        elif isinstance(e, Circle):
            pts += [(e.center[0] - e.radius, e.center[1] - e.radius), (e.center[0] + e.radius, e.center[1] + e.radius)]
        else:
            pts += [e.start_point, e.end_point]
            pts += [e.point_at(a) for a in (0, 90, 180, 270) if (a - e.start_angle) % 360 <= e.sweep]
    return ((min(p[0] for p in pts), min(p[1] for p in pts)), (max(p[0] for p in pts), max(p[1] for p in pts)))


def _shifted(e, dx: float):
    if isinstance(e, Line):
        return Line((e.start[0] + dx, e.start[1]), (e.end[0] + dx, e.end[1]), e.layer)
    c = (e.center[0] + dx, e.center[1])
    if isinstance(e, Circle):
        return Circle(c, e.radius, e.layer)
    return Arc(c, e.radius, e.start_angle, e.end_angle, e.layer)


def ask(img: np.ndarray, gcfg: dict, cache_dir: Path) -> tuple[str | None, dict]:
    """The model's raw answer (cached by image + prompt + model) and metadata."""
    b64, _ = _encode(img, int(gcfg["long_side"]))
    prompt = gcfg.get("prompt") or PROMPT
    key = hashlib.sha256((b64 + prompt + gcfg["model"]).encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cf = cache_dir / f"{key}.json"
    meta: dict[str, Any] = {"used": True, "model": gcfg["model"], "url": gcfg["url"], "cached": cf.exists()}
    if cf.exists():
        rec = json.loads(cf.read_text(encoding="utf-8"))
    else:
        payload = {"model": gcfg["model"], "temperature": 0.0, "max_tokens": int(gcfg["max_tokens"]),
                   "messages": [{"role": "user", "content": [
                       {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                       {"type": "text", "text": prompt}]}]}
        rec, error = post_chat(gcfg, payload)
        if rec is None:
            meta["error"] = error
            return None, meta
    meta["seconds"] = rec.get("seconds")
    try:
        extract_json(rec["content"])
        if not meta["cached"]:  # only answers that parse are kept, so a bad one can be asked again
            cf.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    except BadAnswer:
        pass
    return rec["content"], meta


def convert_with_model(path: Path, img: np.ndarray, out_dir: Path, cfg: dict[str, Any], name: str,
                       progress=None) -> tuple[dict | None, str | None]:
    """(report, None) on success, (None, reason) when the model gave nothing usable."""
    step = progress or (lambda _stage: None)
    gcfg = cfg["geometry_model"]
    t0 = time.perf_counter()
    cache = Path(gcfg["cache_dir"])
    if not cache.is_absolute():
        cache = out_dir.parent / cache
    step("read")
    content, meta = ask(img, gcfg, cache)
    t_model = time.perf_counter() - t0
    if content is None:
        return None, meta.get("error") or "no answer"
    step("size")
    try:
        dr, dims, notes = build_drawing(extract_json(content))
    except BadAnswer as e:
        return None, str(e)
    for d in dims:
        d.setdefault("measured_px", None)
    missing = sum(d["status"] == "unbound" for d in dims)
    step("write")
    dxf_info = write_dxf(dr, out_dir / f"{name}.dxf", cfg)
    write_svg(dr, out_dir / f"{name}.svg", cfg)
    write_drawing_json(dr, out_dir / f"{name}.drawing.json", {"units": "mm"})
    total = time.perf_counter() - t0
    report = {
        "tool": f"sketch2cad {__version__}",
        "engine": "model",
        "input": {"file": path.name, "sha256": sha256_file(path), "size_px": [int(img.shape[1]), int(img.shape[0])]},
        "units": "mm",
        "scale": {"mm_per_px_x": None, "mm_per_px_y": None, "method": "model: geometry given in mm",
                  "dimensions_used": sum(d["status"] == "bound" for d in dims),
                  "dimensions_rejected": sum(d["status"] == "unbound" for d in dims)},
        "vlm": meta,
        "dimensions": dims,
        "entities": [{"id": i, "layer": e.layer, "type": type(e).__name__.lower()} for i, e in dr.entities],
        "counts": {"outline": sum(e.layer == "OUTLINE" for _, e in dr.entities)},
        "dxf": dxf_info,
        "flags": ["MODEL-DRAWN: check every line and size against the sketch", *(
            [f"{missing} written size(s) are not present in the drawn geometry: check them"] if missing else [])],
        "notes": notes,
        "timings_s": {"read": round(t_model, 3), "total": round(total, 3),
                      "total_excl_vlm": round(total - t_model, 3)},
        "outputs": {"dxf": f"{name}.dxf", "svg": f"{name}.svg"},
    }
    write_report(report, out_dir / f"{name}.report.json")
    return report, None
