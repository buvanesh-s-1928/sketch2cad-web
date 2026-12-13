"""Command line: `sketch2cad convert <image> -o out/` and `sketch2cad bench <dir>`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Ø, ° on Windows consoles
    ap = argparse.ArgumentParser(prog="sketch2cad", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="hand-drawn sketch image -> DXF + SVG + report.json")
    c.add_argument("image")
    c.add_argument("-o", "--out", default="out")
    c.add_argument("--no-vlm", action="store_true", help="geometry only, do not read dimensions")
    c.add_argument("--scale-mm-per-px", type=float, default=None,
                   help="scale to use when no written dimension can be bound")
    c.add_argument("--config", default=None, help="YAML file merged over the defaults")
    b = sub.add_parser("bench", help="score the pipeline on sketches with ground truth")
    b.add_argument("dir")
    b.add_argument("-o", "--out", default=None, help="output dir (default <dir>/../out_bench)")
    b.add_argument("--no-vlm", action="store_true")
    b.add_argument("--results", default=None, help="markdown results file (default <dir>/../RESULTS.md)")
    b.add_argument("--limit", type=int, default=0)
    b.add_argument("--config", default=None)
    b2 = sub.add_parser("bench2", help="benchmark v2: per-view scoring of synth2 sheets or real uploads")
    b2.add_argument("dir")
    b2.add_argument("-o", "--out", default=None)
    b2.add_argument("--no-vlm", action="store_true")
    b2.add_argument("--results", default=None)
    b2.add_argument("--limit", type=int, default=0)
    b2.add_argument("--locked", action="store_true", help="required to score the locked test split (logged)")
    b2.add_argument("--config", default=None)
    w = sub.add_parser("serve", help="run the web app")
    w.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 only behind a reverse proxy with TLS")
    w.add_argument("--port", type=int, default=8765)
    w.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        from .web.app import serve

        serve(a.host, a.port, a.config)
        return 0

    from .config import load_config

    cfg = load_config(a.config)
    if a.cmd == "convert":
        from .pipeline import convert

        rep = convert(a.image, a.out, cfg, use_vlm=not a.no_vlm, scale_mm_per_px=a.scale_mm_per_px)
        summ = {k: rep[k] for k in ("units", "scale", "counts", "dxf", "flags", "timings_s")}
        summ["dimensions"] = [f"{d['text']}: {d['status']}" + (f" ({d['reason']})" if d["reason"] else "")
                              for d in rep["dimensions"]]
        print(json.dumps(summ, indent=1, ensure_ascii=False))
        return 0
    if a.cmd == "bench":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from bench.score import run_bench

        return run_bench(Path(a.dir), cfg, out=a.out, use_vlm=not a.no_vlm, results=a.results, limit=a.limit)
    if a.cmd == "bench2":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from bench.score2 import run

        return run(Path(a.dir), cfg, out=a.out, use_vlm=not a.no_vlm, results=a.results, limit=a.limit,
                   locked=a.locked)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
