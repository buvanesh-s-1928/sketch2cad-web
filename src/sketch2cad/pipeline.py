"""convert(image) -> DXF + SVG + report.json. Every result is computed from the input image."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import __version__, corners, dimsets, judge, layout, live, pen, strokes
from . import solved as solved_mod
from .beautify import Cleaned, beautify
from .bind import Scale, _light_segments, axis_remap, bind, consensus
from .export import DimOut, Drawing, drawing_bbox, write_drawing_json, write_dxf, write_report, write_svg
from .geometry import Arc, Circle, Line
from .geometry_model import convert_with_model
from .gtools import ccw_arc_through, centre_for_radius
from .ingest import IMAGE_EXT, PDF_EXT, sha256_file
from .read import Dim, read_dimensions
from .restore import flatten_paper, restore
from .separate import Separated, separate
from .solve import Options as SolverOptions
from .vectorize import vectorize

SHALLOW_ARC = 150.0  # degrees


def load_bgr(path: Path, cfg: dict[str, Any]) -> np.ndarray:
    ext = path.suffix.lower()
    if ext in PDF_EXT:
        from .ingest import load_page

        page = load_page(path, 0, cfg["ingest"]["pdf_dpi"])
        img = cv2.cvtColor(page.gray, cv2.COLOR_GRAY2BGR)
    elif ext in IMAGE_EXT:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"could not decode image: {path.name}")
    else:
        raise ValueError(f"unsupported file type {ext!r}")
    m = int(cfg["ingest"].get("max_long_side", 2400))
    if max(img.shape[:2]) > m:
        s = m / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


STAGES = ("page", "read", "trace", "size", "write")  # what `progress` is called with, in order


def convert(path: str | Path, out_dir: str | Path, cfg: dict[str, Any], use_vlm: bool = True,
            scale_mm_per_px: float | None = None, progress=None, name: str | None = None,
            underlay: bool = False, page_dump: bool = False, observe=None, inject=None) -> dict[str, Any]:
    """Run the whole pipeline. `progress(stage)` is called as each stage in STAGES starts;
    `observe(kind, data)` gets each stage's intermediate result for a live view (live.py);
    `underlay=True` also writes the rectified photo aligned to the drawing (for the web viewer);
    `page_dump=True` writes the traced outline in input-image pixels (for the benchmarks);
    `inject(bgr, restored)` (benchmarks) supplies the strokes, the stroke classes and the read labels from
    elsewhere (svgtrace.Injected), so the page ink is not traced and no model is asked; everything after the
    trace (clean-up, binding, solver, export) runs as usual."""
    step = progress or (lambda _stage: None)
    show = live.observer(observe)
    path, out_dir = Path(path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = name or path.stem
    T: dict[str, float] = {}
    t0 = t = time.perf_counter()

    def lap(k: str) -> None:
        nonlocal t
        now = time.perf_counter()
        T[k] = round(now - t, 3)
        t = now

    notes: list[str] = []
    flags: list[str] = []
    step("page")
    bgr = load_bgr(path, cfg)
    if cfg.get("engine", "classic") == "model" and use_vlm:
        report, reason = convert_with_model(path, bgr, out_dir, cfg, name, progress)
        if report is not None:
            return report
        if not cfg["geometry_model"].get("fallback", True):
            raise RuntimeError(f"geometry model gave no usable drawing: {reason}")
        flags.append(f"geometry model gave no usable drawing ({reason}); lines were traced without it, "
                     "so no sizes were read")
        use_vlm = False
    usvg_meta: dict[str, Any] | None = None
    sha = sha256_file(path)
    lap("load")
    r = restore(bgr, cfg)
    show("page", lambda: live.page_event(bgr, r.page_bgr, r.H, r.notes, out_dir, name))
    notes += r.notes
    if inject is None and cfg.get("engine", "classic") in ("usvg", "full"):
        started = time.perf_counter()
        inject, usvg_meta = _usvg_route(bgr, r, cfg, out_dir, step, flags)
        T["usvg"] = round(time.perf_counter() - started, 3)
        t = time.perf_counter()  # the lap clock: the route's wait is not part of the next stage
    framed = False  # a formal drawing sheet (with a frame), not a bare sketch
    inj = inject(bgr, r) if inject is not None else None
    if inj is not None and not any(p.layer != "DIM" for p in inj.prims):
        flags.append("the drawing from the Unlimited-SVG model holds no part lines; the lines were traced the "
                     "classic way")
        inj = None
    if inj is None and cfg.get("pipeline", {}).get("sheet_layout", False):
        framed = layout.find_frame(r.ink) is not None
        sheet = layout.sheet_mask(r.ink, notes) | layout.shaded_mask(r.page_bgr, notes)
        if sheet.any():
            r.ink = r.ink & ~sheet
            r.gray = np.where(sheet, np.uint8(250), r.gray)
    lap("restore")

    dims: list[Dim] = []
    vmeta: dict[str, Any] = {"used": False}
    if inj is not None:
        dims, vmeta = inj.dims, {"used": True, "injected": True}
    elif use_vlm and cfg["vlm"].get("enabled", True):
        step("read")
        cache = Path(cfg["vlm"]["cache_dir"])
        if not cache.is_absolute():
            cache = out_dir.parent / cache
        dims, vmeta = read_dimensions(bgr, cfg["vlm"], cache, r.H)
        vmeta["used"] = True
        if vmeta.get("error"):
            flags.append(f"vision model unavailable or unreadable answer: {vmeta['error']}")
        elif vmeta.get("cut_off"):
            flags.append("the reader's answer was cut off: some written sizes are probably missing")
    lap("read")
    show("labels", lambda: live.labels_event(dims, bool(vmeta.get("used")), vmeta.get("error")))

    step("trace")
    boxes = [(d.bbox[0], d.bbox[1], d.bbox[2] - d.bbox[0], d.bbox[3] - d.bbox[1]) for d in dims if d.bbox]
    if inj is not None:
        none = np.zeros(r.ink.shape, bool)
        sep = Separated(none, none, none, none, [tuple(int(v) for v in b) for b in boxes], inj.char_height,
                        list(inj.notes))
        prims = inj.prims
    else:
        sep = separate(r.gray, r.ink, cfg, boxes)
        prims, _sk = vectorize(sep.geometry, cfg, sep.char_height, r.gray)
    notes += sep.notes
    lap("separate")
    # page aspect from the drawn circles (a photographed page's true aspect is unknown)
    if inj is None and cfg.get("pipeline", {}).get("circle_aspect", False) and any("rectified" in n for n in r.notes):
        k = circle_aspect(prims)
        if k is not None and abs(k - 1) > 0.015:
            S = np.diag([1.0, k, 1.0])
            hh, ww = r.gray.shape
            nh = int(round(hh * k))
            r.page_bgr = cv2.resize(r.page_bgr, (ww, nh), interpolation=cv2.INTER_LINEAR)
            r.gray = cv2.resize(r.gray, (ww, nh), interpolation=cv2.INTER_LINEAR)
            r.ink = cv2.resize(r.ink.astype(np.uint8), (ww, nh), interpolation=cv2.INTER_NEAREST) > 0
            r.H = S @ r.H
            for d in dims:
                if d.bbox:
                    d.bbox = (d.bbox[0], d.bbox[1] * k, d.bbox[2], d.bbox[3] * k)
            boxes = [(d.bbox[0], d.bbox[1], d.bbox[2] - d.bbox[0], d.bbox[3] - d.bbox[1]) for d in dims if d.bbox]
            notes.append(f"page aspect corrected by {k:.3f} in y (drawn circles were elliptical)")
            sep = separate(r.gray, r.ink, cfg, boxes)
            prims, _sk = vectorize(sep.geometry, cfg, sep.char_height, r.gray)
            show("page", lambda: live.page_event(bgr, r.page_bgr, r.H, r.notes, out_dir, name))
    lap("vectorize")
    show("strokes", lambda: live.strokes_event(prims))  # before clean-up moves their ends
    classify = None
    two_pens = False  # width alone told part edges from the annotation
    scfg = cfg.get("strokes", {})
    judge_mode = scfg.get("judge", "off")
    if inj is not None:  # the strokes arrive classified (layer DIM = annotation)
        def classify(ps):
            return np.array([p.layer == "DIM" for p in ps], bool)
    elif judge_mode == "pens":
        def classify(ps):
            nonlocal two_pens
            mask = pen.annotation_mask(r.gray, ps, notes)
            two_pens = mask is not None
            return mask
    elif judge_mode == "network":
        def classify(ps):
            return strokes.annotation_mask(ps, r.ink, boxes, sep.char_height, scfg.get("threshold", 0.5))
    elif judge_mode == "vlm" and vmeta.get("used") and not vmeta.get("error"):
        def classify(ps):
            started = time.perf_counter()
            mask = judge.annotation_mask(r.gray, ps, sep.char_height, cfg["vlm"], cache, notes)
            T["judge"] = round(time.perf_counter() - started, 3)
            if mask is None:
                flags.append("the vision model did not check which lines are dimension lines")
            return mask
    # tolerances are shares of the drawing's size: right for one part sketched on a page, far too wide
    # on a formal sheet holding several views, where they are capped in character heights instead
    bcfg = cfg["beautify"] if framed else {k: v for k, v in cfg["beautify"].items()
                                           if not k.endswith("_cap_chars") and k != "join_of_length"}
    sets = None
    written = [(d.kind, d.bbox) for d in dims if d.bbox and d.status != "rejected"]
    if scfg.get("dimension_sets", False) and written:
        faint = _light_segments(sep.light)

        def sets(ps, thin):
            if two_pens:  # the dimension lines are the thin pen: a rule by shape could only misfire
                return None
            known = faint + [(*p.p1, *p.p2) for p in thin]
            return dimsets.annotation_mask(ps, written, sep.char_height or 20.0, r.ink, known, notes)
    if inj is not None and not inj.cleanup:  # as given: no joining, snapping or straightening
        pts = np.concatenate([p.support for p in prims]) if prims else np.zeros((1, 2))
        outline_in = [p for p in prims if p.layer != "DIM"]
        cl = Cleaned(outline_in, [p for p in prims if p.layer == "DIM" and p.kind == "line"], 0.0, (0.0, 0.0),
                     float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))), ["strokes used as given (no clean-up)"])
    else:
        cl = beautify(prims, {**cfg, "beautify": bcfg}, sep.char_height, boxes, classify, sep.text_boxes, sets)
    notes += cl.notes
    lap("beautify")
    show("cleaned", lambda: live.cleaned_event(cl))
    if page_dump:
        _dump_page_px(out_dir / f"{name}.page_px.json", path, bgr, r.H, cl)

    solved = None
    scfg2 = cfg.get("solver", {})
    if scfg2.get("enabled", False) and not framed and dims and (use_vlm or inj is not None):
        step("size")
        try:
            outline_in = cl.outline
            min_hole = float(scfg2.get("min_hole_chars", 0.0)) * (sep.char_height or 0.0)
            if min_hole > 0:  # a loop smaller than a written character is a dot or a letter, not a hole
                few = [p for p in outline_in if not (p.kind == "circle" and 2 * p.r < min_hole)]
                if len(few) != len(outline_in):
                    notes.append(f"{len(outline_in) - len(few)} circles smaller than a character dropped")
                outline_in = few
            if scfg2.get("fillet_corners", False):
                outline_in = corners.fillet_corners(outline_in, notes)
            solved = solved_mod.build(outline_in, dims, cl.rotation_deg, cl.pivot,
                                      SolverOptions(**scfg2.get("options", {})), cl.annotation)
        except Exception as e:  # noqa: BLE001 - the older path below still gives a drawing
            notes.append(f"constraint solver failed ({type(e).__name__}: {e}); used the older sizing")
        if solved is None:
            notes.append("constraint solver had nothing to size; used the older sizing")
    if solved is not None:
        dr, sol, sinfo = solved
        outline = cl.outline
        units = "mm"
        sx = sy = sol.scale
        srep = sinfo["report"]
        scale = Scale(sx, sy, "constraint solver: each written size bound to the features it measures, "
                      "all sizes solved together", srep.get("bound", 0), srep.get("unbound", 0))
        fx = fy = None
        ox = oy = 0.0
        ent_info = [{"id": eid, "type": type(e).__name__.lower(), "layer": e.layer, "flags": [],
                     "fit_rmse_px": 0.0} for eid, e in dr.entities if eid[0] == "E"]
        notes.append(f"constraint solver: {srep.get('bound', 0)} sizes bound, {srep.get('unbound', 0)} not placed, "
                     f"{srep.get('free_variables', 0)} of {srep.get('variables', 0)} coordinates not fixed by a size")
        if srep.get("unbound", 0):
            flags.append("some written sizes could not be placed on the drawing; they are listed as text")
        lap("bind")
        show("sized", lambda: live.solved_event(dims, scale, units))
        lap("solve")
    else:
        step("size")
        outline = cl.outline
        bindings = bind(dims, outline, cl.annotation, sep.char_height or 20.0, cl.size, cl.rotation_deg,
                        cl.pivot, _light_segments(sep.light), notes)
        scale, good = consensus(bindings, cfg["bind"]["outlier_frac"])
        units = "mm"
        if scale.sx is None:
            if scale_mm_per_px:
                scale.sx = scale.sy = float(scale_mm_per_px)
                scale.method = "given by the user (--scale-mm-per-px)"
            else:
                scale.sx = scale.sy = 1.0
                scale.method = "none: no dimension could be bound and no scale was given; output is in pixels"
                units = "px"
                flags.append("UNSCALED: coordinates are page pixels, not mm")
        elif scale_mm_per_px:
            notes.append(f"--scale-mm-per-px {scale_mm_per_px} ignored: scale taken from written dimensions")
        lap("bind")
        show("sized", lambda: live.sized_event(dims, good, outline, scale, units))

        # ---------------------------------------------------------- exact values via axis remap
        sx, sy = scale.sx, scale.sy
        xs, ys = [], []
        for p in outline:
            for q in ((p.p1, p.p2, p.c) if p.kind != "circle" else (p.c,)):
                xs.append(q[0])
                ys.append(q[1])
        cons_x = [(b.a, b.b, b.dim.value) for b in good if b.kind == "span_x"]
        cons_y = [(b.a, b.b, b.dim.value) for b in good if b.kind == "span_y"]
        for b in good:
            if b.kind == "chamfer":
                p = outline[b.prims[0]]
                (xa, xb), (ya, yb) = sorted((p.p1[0], p.p2[0])), sorted((p.p1[1], p.p2[1]))
                cons_x.append((xa, xb, b.dim.value))
                cons_y.append((ya, yb, b.dim.value))
        if framed and (cons_x or cons_y):
            # a formal sheet is already drawn to scale, and may hold several views: stretching it piece by
            # piece to the written sizes lets a size of one view bend another. One scale keeps the shapes.
            notes.append("formal drawing sheet: drawn at one sheet scale, not stretched to each written size")
            cons_x, cons_y = [], []
        fx = axis_remap(xs, cons_x, sx)
        fy = axis_remap(ys, cons_y, sy)
        allx = [fx(v) for v in xs] or [0.0]
        ally = [-fy(v) for v in ys] or [0.0]
        ox, oy = min(allx), min(ally)
        M = lambda q: (fx(q[0]) - ox, -fy(q[1]) - oy)  # noqa: E731 - px (y down) -> mm (y up)
        s_iso = math.sqrt(sx * sy)

        radius_of: dict[int, float] = {}
        for b in good:
            if b.kind == "circle":
                for i in b.prims:
                    radius_of[i] = b.dim.value / 2
            elif b.kind == "arc":
                radius_of[b.prims[0]] = b.dim.value
        ring_center = None
        for b in good:
            if b.kind == "pcd":
                big = [i for i, p in enumerate(outline) if p.kind == "circle" and i not in b.prims]
                if big:
                    ring_center = M(outline[max(big, key=lambda i: outline[i].r)].c)

        dr = Drawing()
        ids: dict[int, str] = {}
        ent_info = []
        for i, p in enumerate(outline):
            eid = f"E{i}"
            ids[i] = eid
            layer = "INFERRED" if any("closed from arcs" in f for f in p.flags) and False else "OUTLINE"
            if p.kind == "line":
                e = Line(M(p.p1), M(p.p2), layer)
            elif p.kind == "circle":
                c = M(p.c)
                rr = radius_of.get(i, p.r * s_iso)
                e = Circle(c, rr, layer)
            else:
                c, a, bpt, m = M(p.c), M(p.p1), M(p.p2), M(p.pm)
                if i in radius_of:
                    rr = radius_of[i]
                else:
                    rr = (math.dist(c, a) + math.dist(c, bpt)) / 2
                s_ang, e_ang = ccw_arc_through(c, a, bpt, m)
                # A labelled radius on a shallow arc: keeping the measured centre would carry the whole
                # curve off its ink, so the ends stay and the centre moves. Near a half turn and beyond
                # the ink places the centre well, and it stays.
                if i in radius_of and (e_ang - s_ang) % 360 < SHALLOW_ARC:
                    moved = centre_for_radius(c, a, bpt, rr)
                    if moved is not None:
                        c = moved
                        s_ang, e_ang = ccw_arc_through(c, a, bpt, m)
                e = Arc(c, rr, s_ang, e_ang, layer)
            dr.entities.append((eid, e))
            ent_info.append({"id": eid, "type": p.kind, "layer": layer, "flags": p.flags,
                             "fit_rmse_px": round(p.rmse, 2)})
        # PCD: put the ring of holes exactly on the pitch circle, draw it on CENTER
        for b in good:
            if b.kind == "pcd" and ring_center is not None:
                R = b.dim.value / 2
                for k, (eid, e) in enumerate(dr.entities):
                    if eid[0] == "E" and eid[1:].isdigit() and int(eid[1:]) in b.prims and isinstance(e, Circle):
                        a = math.atan2(e.center[1] - ring_center[1], e.center[0] - ring_center[0])
                        dr.entities[k] = (eid, Circle((ring_center[0] + R * math.cos(a),
                                                       ring_center[1] + R * math.sin(a)), e.radius, e.layer))
                dr.entities.append((f"PCD{len(dr.entities)}", Circle(ring_center, R, "CENTER")))
        # centre marks for circles (derived, CENTER layer)
        for eid, e in list(dr.entities):
            if isinstance(e, Circle) and e.layer == "OUTLINE":
                ext = e.radius + max(2.0, 0.15 * e.radius)
                cx, cy = e.center
                dr.entities.append((f"C{eid}h", Line((cx - ext, cy), (cx + ext, cy), "CENTER")))
                dr.entities.append((f"C{eid}v", Line((cx, cy - ext), (cx, cy + ext), "CENTER")))

        # ---------------------------------------------------------- dimensions
        emap = dict(dr.entities)
        for b in good:
            d = b.dim
            d.bound = [ids[i] for i in b.prims]
            anchor = M(b.anchor)
            if b.kind in ("circle", "arc"):
                e = emap[ids[b.prims[0]]]
                ang = math.degrees(math.atan2(anchor[1] - e.center[1], anchor[0] - e.center[0]))
                if b.kind == "arc":
                    # leader inside the arc's sweep
                    s_a, e_a = e.start_angle, e.end_angle
                    sweep = (e_a - s_a) % 360
                    if (ang - s_a) % 360 > sweep:
                        ang = s_a + sweep / 2
                dr.dims.append(DimOut("diameter" if b.kind == "circle" else "radius", d.text,
                                      center=e.center, radius=e.radius, angle=ang, entity=ids[b.prims[0]]))
            elif b.kind in ("span_x", "span_y"):
                if b.kind == "span_x":
                    p1, p2 = (fx(b.a) - ox, anchor[1]), (fx(b.b) - ox, anchor[1])
                    # extension origins: the feature points themselves
                    p1 = (p1[0], _feature_y(outline, b.prims[0], b.a, M, axis=0))
                    p2 = (p2[0], _feature_y(outline, b.prims[1], b.b, M, axis=0))
                    dr.dims.append(DimOut("linear", d.text, p1=p1, p2=p2, base=(p1[0], anchor[1]), angle=0))
                else:
                    p1 = (_feature_y(outline, b.prims[0], b.a, M, axis=1), -fy(b.a) - oy)
                    p2 = (_feature_y(outline, b.prims[1], b.b, M, axis=1), -fy(b.b) - oy)
                    dr.dims.append(DimOut("linear", d.text, p1=p1, p2=p2, base=(anchor[0], p1[1]), angle=90))
            elif b.kind in ("chamfer", "pcd"):
                dr.dims.append(DimOut("text", d.text, base=anchor))
        for d in dims:
            if d.status != "bound" and d.bbox:
                x0, y0, x1, y1 = d.bbox
                c = M(_rot_back(((x0 + x1) / 2, (y0 + y1) / 2), cl.rotation_deg, cl.pivot))
                dr.dims.append(DimOut("text", d.text, base=c))
        lap("solve")

    step("write")
    dxf_path = out_dir / f"{name}.dxf"
    dxf_info = write_dxf(dr, dxf_path, cfg)
    write_svg(dr, out_dir / f"{name}.svg", cfg)
    extra: dict[str, Any] = {"units": units}
    if underlay and fx is not None:
        bb = drawing_bbox(dr)
        img = render_underlay(flatten_paper(r.page_bgr), bb, fx, fy, ox, oy, cl.rotation_deg, cl.pivot)
        cv2.imwrite(str(out_dir / f"{name}.underlay.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        extra["underlay"] = f"{name}.underlay.jpg"
    write_drawing_json(dr, out_dir / f"{name}.drawing.json", extra)
    lap("export")
    alt = None
    if cfg.get("engine", "classic") in ("both", "full"):
        cache = Path(cfg["vlm"]["cache_dir"])
        if not cache.is_absolute():
            cache = out_dir.parent / cache
        if not (use_vlm and cfg["vlm"].get("enabled", True)):
            notes.append("no second drawing: the model is switched off")
        else:
            from . import scriptdraw

            alt, why = scriptdraw.alternative(bgr, r.ink, r.gray, dims, cl, cfg, cache, out_dir, name)
            if why:
                notes.append(why)
        lap("script")
    show("written", lambda: {"units": units, "entities": len(dr.entities), "dimensions": len(dr.dims)})
    T["total"] = round(time.perf_counter() - t0, 3)
    T["total_excl_vlm"] = round(T["total"] - T.get("read", 0.0) - T.get("judge", 0.0) - T.get("script", 0.0)
                                - T.get("usvg", 0.0), 3)

    report = {
        "tool": f"sketch2cad {__version__}",
        "input": {"file": path.name, "sha256": sha, "size_px": [int(bgr.shape[1]), int(bgr.shape[0])]},
        "units": units,
        "scale": {"mm_per_px_x": sx, "mm_per_px_y": sy, "method": scale.method,
                  "dimensions_used": scale.n_used, "dimensions_rejected": scale.n_rejected},
        "vlm": {k: v for k, v in vmeta.items() if k != "raw"},
        "dimensions": [d.to_dict() for d in dims],
        "entities": ent_info,
        "counts": {"outline": len(outline), "annotation_strokes": len(cl.annotation),
                   "text_groups": len(sep.text_boxes)},
        "dxf": dxf_info,
        "flags": flags,
        "notes": notes,
        "timings_s": T,
        "outputs": {"dxf": f"{name}.dxf", "svg": f"{name}.svg"},
    }
    if usvg_meta is not None and inj is not None:
        keep = ("model", "cached", "seconds", "usage", "finish", "input", "why")
        report["usvg"] = {k: v for k, v in usvg_meta.items() if k in keep}
        notes.insert(0, "the lines and the written sizes come from the Unlimited-SVG model's redrawing of the picture"
                     + (" (cached answer)" if usvg_meta.get("cached") else ""))
        if usvg_meta.get("why"):
            notes.insert(0, usvg_meta["why"])
        if usvg_meta.get("cut_off"):
            flags.append("the Unlimited-SVG model's answer was cut off: some lines or sizes are probably missing")
    if alt:
        report["alternative"] = alt
    write_report(report, out_dir / f"{name}.report.json")
    return report


def _usvg_route(bgr: np.ndarray, r, cfg: dict[str, Any], out_dir: Path, step, flags: list[str]):
    """(inject, meta) for `engine: usvg`: ask the server (or the cache) for the SVG. (None, None) with a flag
    when the route is off or the server cannot be reached: the classic route then runs.
    `usvg.input: photo` sends the picture as given; `ink` sends our restored page ink as black on white,
    warped back into the picture's frame (stains, creases and shadows are then not there to be redrawn)."""
    from . import svgtrace, usvgclient

    ucfg = cfg.get("usvg", {})
    if not ucfg.get("enabled", False):
        flags.append("Unlimited-SVG is switched off in the settings (usvg.enabled); the lines were traced the "
                     "classic way")
        return None, None
    step("read")
    cache = Path(ucfg.get("cache_dir", ".vlm_cache"))
    if not cache.is_absolute():
        cache = out_dir.parent / cache
    h, w = bgr.shape[:2]
    mode = ucfg.get("input", "photo")

    def ask(kind: str):
        shown = usvgclient.ink_picture(r.ink, r.H, (w, h)) if kind == "ink" else bgr
        return usvgclient.ask_usvg(shown, ucfg, cache)

    if mode == "auto":  # the photo first; the cleaned ink if that answer ran out of tokens or drew no part
        raw, meta, used, why = usvgclient.choose(["photo", "ink"], ask)
    else:
        raw, meta = ask(mode)
        used, why = (mode, []) if raw is not None else (None, [])
    if raw is None:
        flags.append("Unlimited-SVG was not available (" + ("; ".join(why) or str(meta.get("error")))
                     + "); the lines were traced the classic way")
        return None, None
    meta["input"] = used
    if mode == "auto":
        meta["why"] = ("Unlimited-SVG: " + "; ".join(why) + f"; used the {'cleaned ink' if used == 'ink' else 'photo'}"
                       if why else "Unlimited-SVG: used the photo")
    return svgtrace.injection(raw, (w, h), cfg), meta


def _dump_page_px(out: Path, path: Path, bgr: np.ndarray, H: np.ndarray, cl) -> None:
    """The outline as polylines in the pixels of the image the pipeline loaded (undoing the
    straightening rotation and the page rectification), before any sizing."""
    inv = np.linalg.inv(H)
    lines = []
    for p in cl.outline:
        if p.kind == "line":
            pts = np.array([p.p1, p.p2], float)
        else:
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
            n = max(8, int(abs(sweep) * r / 4))
            ang = a0 + np.linspace(0, sweep, n)
            pts = np.c_[p.c[0] + r * np.cos(ang), p.c[1] + r * np.sin(ang)]
        page = np.array([_rot_back(q, -cl.rotation_deg, cl.pivot) for q in pts], float)
        img = cv2.perspectiveTransform(page.reshape(-1, 1, 2), inv).reshape(-1, 2)
        lines.append(np.round(img, 1).tolist())
    raw_img = None
    if path.suffix.lower() in IMAGE_EXT:
        raw_img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    scale = max(bgr.shape[:2]) / max(raw_img.shape[:2]) if raw_img is not None else 1.0
    out.write_text(json.dumps({"load_scale": scale, "outline": lines}), encoding="utf-8")


def _inverse(f, lo: float, hi: float):
    """Inverse of a monotone 1-D map f on [lo, hi] as (sample_x, f(sample_x)) for np.interp."""
    xs = np.linspace(lo, hi, 4001)
    ys = np.maximum.accumulate(np.array([f(float(v)) for v in xs]))
    return xs, ys


def render_underlay(page_bgr: np.ndarray, bbox, fx, fy, ox: float, oy: float, rot: float, piv,
                    max_side: int = 2000) -> np.ndarray:
    """The rectified photo resampled into the drawing's mm frame (same bbox as the SVG/JSON), so the
    viewer can show the original sketch exactly under the CAD. Inverts the exact px->mm mapping:
    axis remap (monotone), then the straightening rotation."""
    from .bind import _rot

    x0, y0, x1, y1 = bbox
    W, H = x1 - x0, y1 - y0
    k = max_side / max(W, H)
    w, h = max(2, int(W * k)), max(2, int(H * k))
    hh, ww = page_bgr.shape[:2]
    m = max(hh, ww)
    xs, Xs = _inverse(fx, -m, 2 * m)
    ys, Ys = _inverse(fy, -m, 2 * m)
    u = x0 + (np.arange(w) + 0.5) / k  # mm, left -> right
    v = y1 - (np.arange(h) + 0.5) / k  # mm, top -> bottom (y up)
    dx = np.interp(u + ox, Xs, xs)  # drawing-frame px
    dy = np.interp(-(v + oy), Ys, ys)
    DX, DY = np.meshgrid(dx, dy)
    t = math.radians(-rot)
    cx, cy = piv
    PX = cx + (DX - cx) * math.cos(t) - (DY - cy) * math.sin(t)
    PY = cy + (DX - cx) * math.sin(t) + (DY - cy) * math.cos(t)
    del _rot
    return cv2.remap(page_bgr, PX.astype(np.float32), PY.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(247, 250, 251))


def circle_aspect(prims) -> float | None:
    """y-stretch that makes the drawn circles round: weighted median of std(x)/std(y) of each
    verified circle's rim pixels (needs 3 circles, or one large one)."""
    cs = [p for p in prims if p.kind == "circle" and p.r >= 10 and p.support is not None and len(p.support) > 30]
    if not cs:
        return None
    big = max(p.r for p in cs)
    if len(cs) < 3 and big < 60:
        return None
    vals, w = [], []
    for p in cs:
        sx, sy = p.support[:, 0].std(), p.support[:, 1].std()
        if sy > 0:
            vals.append(sx / sy)
            w.append(p.r)
    if not vals:
        return None
    o = np.argsort(vals)
    cw = np.cumsum(np.array(w)[o])
    return float(np.array(vals)[o][np.searchsorted(cw, 0.5 * cw[-1])])


def _rot_back(pt, rot_deg, piv):
    from .bind import _rot

    return _rot(pt, rot_deg, piv)


def _feature_y(outline, i, coord, M, axis: int) -> float:
    """The other coordinate (mm) of the feature at `coord` on primitive i, for extension lines."""
    p = outline[i]
    if p.kind == "line":
        q = p.p1 if abs(p.p1[axis] - coord) <= abs(p.p2[axis] - coord) else p.p2
    else:
        q = p.c
    return M(q)[1 - axis]
