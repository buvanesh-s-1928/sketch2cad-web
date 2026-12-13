"""Web app: upload a sketch, watch it convert, inspect and download the result.

Run with `uv run sketch2cad serve` (binds to 127.0.0.1 by default). Conversions run one at a time
in a worker thread; uploads are size-limited and checked by content, never by file name; results
are kept for a limited time and served only from a fixed list of file kinds.

Drawings are private to the browser that uploaded them: each browser holds a random token in an
HttpOnly cookie, and the server lists and serves a drawing only to that token. Uploads are limited
per network address and per browser. Behind a reverse proxy or tunnel every request comes from the
proxy, so set `web.client_ip_header` to the header it writes (for example `cf-connecting-ip` or
`x-forwarded-for`); never set it when clients reach the server directly, or they can forge it.
"""

from __future__ import annotations

import json
import re
import secrets
import shutil
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from ..config import load_config
from ..export import drawing_from_json, write_dxf

STATIC = Path(__file__).with_name("static")
OWNER_COOKIE = "s2c_owner"
# beyond these the result is not worth showing without a warning (generated single-part sketches
# stay under 60 traced lines; real multi-view sheets are almost all above it)
DENSE_LINES, DENSE_LABELS = 60, 25
DENSE_FLAG = ("This looks like a dense drawing or one with several views, which is not supported yet. "
              "Expect missing and wrong lines.")

# kind -> (file name inside the job folder, media type, download extension)
FILES = {
    "input": (None, None, None),  # resolved per job
    "underlay": ("drawing.underlay.jpg", "image/jpeg", ".underlay.jpg"),
    "drawing": ("drawing.drawing.json", "application/json", ".json"),
    "dxf": ("drawing.dxf", "application/dxf", ".dxf"),
    "svg": ("drawing.svg", "image/svg+xml", ".svg"),
    "script_drawing": ("drawing.script.drawing.json", "application/json", ".redrawn.json"),  # the second drawing
    "script_dxf": ("drawing.script.dxf", "application/dxf", ".redrawn.dxf"),
    "script_svg": ("drawing.script.svg", "image/svg+xml", ".redrawn.svg"),
    "report": ("drawing.report.json", "application/json", ".report.json"),
    "photo": ("drawing.photo.jpg", "image/jpeg", ".photo.jpg"),  # these two: for the live view
    "page": ("drawing.page.jpg", "image/jpeg", ".page.jpg"),
}
LIVE_FILES = ("input", "photo", "page")  # served while the drawing is still being converted
MAGIC = [
    (b"\x89PNG\r\n\x1a\n", ".png", "image/png"),
    (b"\xff\xd8\xff", ".jpg", "image/jpeg"),
    (b"%PDF-", ".pdf", "application/pdf"),
    (b"II*\x00", ".tif", "image/tiff"),
    (b"MM\x00*", ".tif", "image/tiff"),
    (b"BM", ".bmp", "image/bmp"),
]
STAGE_TEXT = {
    "queued": "Waiting for the previous drawing",
    "page": "Finding the page",
    "read": "Reading the written dimensions",
    "trace": "Tracing the lines",
    "size": "Sizing from the dimensions",
    "write": "Writing the CAD files",
    "done": "Done",
    "failed": "Failed",
}


def _sniff(head: bytes) -> tuple[str, str] | None:
    for magic, ext, mt in MAGIC:
        if head.startswith(magic):
            return ext, mt
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp", "image/webp"
    return None


def _clean_name(name: str | None) -> str:
    base = Path(name or "sketch").name
    base = re.sub(r"[\x00-\x1f\x7f<>:\"/\\|?*]", "", base).strip() or "sketch"
    return base[:120]


class Jobs:
    def __init__(self, cfg: dict[str, Any]):
        w = cfg.get("web", {})
        self.cfg = cfg
        self.root = Path(w.get("data_dir", ".web_data")).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(w.get("max_upload_mb", 16)) * 1024 * 1024
        self.max_queue = int(w.get("max_queue", 8))
        self.keep_s = float(w.get("keep_hours", 24)) * 3600
        self.per_hour = int(w.get("uploads_per_hour", 30))
        self.per_owner = int(w.get("max_pending_per_visitor", 2))
        self.max_pixels = float(w.get("max_megapixels", 100)) * 1e6
        self.dpi = float(cfg.get("ingest", {}).get("pdf_dpi", 300))
        self.uploads: dict[str, deque[float]] = {}
        self._last_cleanup = 0.0
        self.pool = ThreadPoolExecutor(max_workers=int(w.get("workers", 1)), thread_name_prefix="convert")
        self.lock = threading.Lock()
        self.jobs: dict[str, dict[str, Any]] = {}
        self._vlm_cache: tuple[float, dict[str, Any]] | None = None

    # ---------------------------------------------------------- lifecycle
    def cleanup(self, every_s: float = 0.0) -> None:
        now = time.time()
        if now - self._last_cleanup < every_s:
            return
        self._last_cleanup = now
        with self.lock:
            old = [k for k, j in self.jobs.items()
                   if now - j["created"] > self.keep_s and j["state"] in ("done", "failed")]
            for k in old:
                self.jobs.pop(k, None)
        for d in self.root.iterdir():
            if d.is_dir() and now - d.stat().st_mtime > self.keep_s and d.name not in self.jobs:
                shutil.rmtree(d, ignore_errors=True)

    def pending(self) -> int:
        with self.lock:
            return sum(1 for j in self.jobs.values() if j["state"] in ("queued", "running"))

    def check_limits(self, address: str, owner: str) -> None:
        now = time.time()
        with self.lock:
            for key in [k for k, q in self.uploads.items() if not q or now - q[-1] > 3600]:
                del self.uploads[key]  # forget quiet addresses
            q = self.uploads.get(address, deque())
            while q and now - q[0] > 3600:
                q.popleft()
            if len(q) >= self.per_hour:
                raise HTTPException(429, f"Limit of {self.per_hour} drawings an hour reached. Try again later.")
            mine = sum(1 for j in self.jobs.values()
                       if j["owner"] == owner and j["state"] in ("queued", "running"))
        if mine >= self.per_owner:
            raise HTTPException(429, "Wait for your earlier drawings to finish first.")

    def submit(self, data: bytes, filename: str, read_dims: bool, scale: float | None, owner: str,
               address: str) -> dict[str, Any]:
        kind = _sniff(data[:16])
        if kind is None:
            raise HTTPException(415, "This file is not a PNG, JPG, WebP, TIFF, BMP or PDF.")
        if self.pending() >= self.max_queue:
            raise HTTPException(429, "Too many drawings are waiting. Try again in a minute.")
        self.check_limits(address, owner)
        self.cleanup()
        if read_dims and not self.vlm_status()["online"]:
            read_dims = False  # do not wait minutes on a reader that is not there
        jid = uuid.uuid4().hex
        d = self.root / jid
        d.mkdir()
        inp = d / f"input{kind[0]}"
        inp.write_bytes(data)
        job = {"id": jid, "name": _clean_name(filename), "created": time.time(), "state": "queued",
               "stage": "queued", "read_dims": read_dims, "scale": scale, "error": None,
               "input": inp.name, "input_type": kind[1], "summary": None, "seconds": None, "owner": owner,
               "live": []}  # intermediate results, in the order the pipeline produced them
        with self.lock:
            self.jobs[jid] = job
            self.uploads.setdefault(address, deque()).append(job["created"])
        self.pool.submit(self._run, jid)
        return self.public(job)

    def _run(self, jid: str) -> None:
        from ..pipeline import convert

        job = self.jobs[jid]
        d = self.root / jid
        job["state"] = "running"
        t = time.time()

        def progress(stage: str) -> None:
            job["stage"] = stage

        def observe(kind: str, data: dict[str, Any]) -> None:
            job["live"].append({"type": kind, "data": data})

        try:
            _check_pixels(d / job["input"], self.max_pixels, self.dpi)  # before anything decodes it
            rep = convert(d / job["input"], d, self.cfg, use_vlm=job["read_dims"],
                          scale_mm_per_px=job["scale"], progress=progress, name="drawing", underlay=True,
                          observe=observe)
            job["summary"] = _summary(rep)
            job["state"] = job["stage"] = "done"
        except Exception as e:  # noqa: BLE001 - shown to the user as a failed conversion
            job["error"] = _friendly_error(e)
            job["state"] = job["stage"] = "failed"
            (d / "error.txt").write_text(f"{type(e).__name__}: {e}", encoding="utf-8")
        job["seconds"] = round(time.time() - t, 1)

    def get(self, jid: str, owner: str | None) -> dict[str, Any]:
        if not re.fullmatch(r"[0-9a-f]{32}", jid or ""):
            raise HTTPException(404, "No such drawing.")
        with self.lock:
            job = self.jobs.get(jid)
        # someone else's drawing is answered exactly like one that does not exist
        if job is None or not owner or not secrets.compare_digest(job["owner"], owner):
            raise HTTPException(404, "This drawing is no longer available.")
        return job

    def public(self, job: dict[str, Any]) -> dict[str, Any]:
        out = {k: job[k] for k in ("id", "name", "state", "stage", "error", "summary", "seconds", "read_dims")}
        out["stage_text"] = STAGE_TEXT.get(job["stage"], job["stage"])
        if job["state"] == "queued":
            with self.lock:
                ahead = sum(1 for j in self.jobs.values() if j["state"] in ("queued", "running")
                            and j["created"] < job["created"])
            out["ahead"] = ahead
        return out

    def recent(self, owner: str | None, n: int = 12) -> list[dict[str, Any]]:
        with self.lock:
            mine = [j for j in self.jobs.values() if j["owner"] == owner]
        js = sorted(mine, key=lambda j: -j["created"])[:n]
        return [self.public(j) for j in js]

    # ---------------------------------------------------------- reader health
    def vlm_status(self) -> dict[str, Any]:
        now = time.time()
        if self._vlm_cache and now - self._vlm_cache[0] < 15:
            return self._vlm_cache[1]
        import requests

        from ..read import pick_model

        v = self.cfg["geometry_model" if self.cfg.get("engine") == "model" else "vlm"]
        url = re.sub(r"/chat/completions/?$", "/models", v["url"])
        st: dict[str, Any] = {"model": v["model"], "online": False}
        if v.get("enabled", True):
            try:
                r = requests.get(url, timeout=3)
                ids = [m.get("id") for m in r.json().get("data", [])]
                st["model"] = pick_model(v["model"], ids)
                st["online"] = r.ok and st["model"] in ids
            except Exception:  # noqa: BLE001 - offline is a normal state
                st["online"] = False
        self._vlm_cache = (now, st)
        return st


class TooLarge(ValueError):
    pass


def _check_pixels(path: Path, limit: float, dpi: float) -> None:
    """Refuse pictures and PDF pages that would need huge amounts of memory, reading only their
    declared size. Runs in the worker thread: the PDF library must not be used from two threads."""
    if path.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        try:
            w, h = pdf[0].get_size()
        finally:
            pdf.close()
        pixels = (w * dpi / 72) * (h * dpi / 72)
    else:
        from PIL import Image

        try:
            with Image.open(path) as im:  # reads the header only
                pixels = im.width * im.height
        except Image.DecompressionBombError:
            pixels = float("inf")
        except OSError as e:
            raise ValueError("could not decode image") from e
    if pixels > limit:
        raise TooLarge(f"more than {limit / 1e6:.0f} megapixels")


def _friendly_error(e: Exception) -> str:
    msg = str(e)
    if isinstance(e, TooLarge):
        return f"The image or page is too large ({msg}). Upload a smaller one."
    if "could not decode" in msg or "unsupported file" in msg:
        return "The file could not be opened as an image or PDF."
    return "The drawing could not be converted. Try a sharper photo with the whole sheet in view."


def _summary(rep: dict[str, Any]) -> dict[str, Any]:
    dims = rep["dimensions"]
    flags = list(rep["flags"])
    if rep["counts"].get("outline", 0) > DENSE_LINES or len(dims) > DENSE_LABELS:
        flags.insert(0, DENSE_FLAG)
    alt = rep.get("alternative")
    return {
        "alternative": None if not alt else {
            k: alt.get(k) for k in ("units", "fitted", "quality", "fit_note", "changes", "sizes_found",
                                    "sizes_missing", "dimensions", "entities")},
        "units": rep["units"],
        "scale": rep["scale"],
        "dimensions": dims,
        "flags": flags,
        "notes": rep["notes"],
        "counts": rep["counts"],
        "dxf": rep["dxf"],
        "reader": {k: rep["vlm"].get(k) for k in ("used", "model", "seconds", "error", "cached")},
        "timings": rep["timings_s"],
    }


class Edit(BaseModel):
    """Entities a person removed from a drawing before downloading it again."""

    removed: list[Annotated[str, Field(pattern=r"^[A-Za-z0-9]{1,16}$")]] = Field(default_factory=list,
                                                                              max_length=20000)
    which: Literal["traced", "redrawn"] = "traced"  # which of the two drawings the lines were removed from


def create_app(cfg: dict[str, Any] | None = None) -> FastAPI:
    cfg = cfg or load_config()
    jobs = Jobs(cfg)
    app = FastAPI(title="ZAi-Fi Sketch to CAD", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.jobs = jobs
    ip_header = str(cfg.get("web", {}).get("client_ip_header", "")).lower()

    def owner_of(request: Request) -> str | None:
        token = request.cookies.get(OWNER_COOKIE, "")
        return token if re.fullmatch(r"[0-9a-f]{32}", token) else None

    def ensure_owner(request: Request, response: Response) -> str:
        token = owner_of(request) or secrets.token_hex(16)
        response.set_cookie(OWNER_COOKIE, token, max_age=int(jobs.keep_s), httponly=True, samesite="strict",
                            secure=request.url.scheme == "https", path="/")
        return token

    def address_of(request: Request) -> str:
        if ip_header and (value := request.headers.get(ip_header)):
            return value.split(",")[-1].strip()  # the entry written by our own proxy is the last one
        return request.client.host if request.client else "?"

    @app.middleware("http")
    async def headers(request: Request, call_next):
        if request.method == "POST":
            cl = request.headers.get("content-length")
            if cl and cl.isdigit() and int(cl) > jobs.max_bytes + 64 * 1024:
                return JSONResponse({"detail": f"Files up to {jobs.max_bytes // (1024 * 1024)} MB only."}, 413)
        resp = await call_next(request)
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; style-src 'self'; script-src 'self'; "
            "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; "
            "frame-ancestors 'none'")
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if request.url.path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-store"
        else:  # page, script and style change together: a browser must never mix old with new
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        jobs.cleanup(every_s=600)  # old drawings go even when nobody uploads
        w = cfg.get("web", {})
        return {"reader": jobs.vlm_status(), "max_upload_mb": int(w.get("max_upload_mb", 16)),
                "queue": jobs.pending()}

    @app.post("/api/jobs", status_code=202)
    async def create(request: Request, response: Response, file: Annotated[UploadFile, File()],
                     read_dims: Annotated[str, Form()] = "true",
                     scale: Annotated[str, Form()] = "") -> dict[str, Any]:
        data = await file.read(jobs.max_bytes + 1)
        if len(data) > jobs.max_bytes:
            raise HTTPException(413, f"Files up to {jobs.max_bytes // (1024 * 1024)} MB only.")
        if not data:
            raise HTTPException(400, "The file is empty.")
        sc = None
        if scale.strip():
            try:
                sc = float(scale)
            except ValueError:
                raise HTTPException(400, "Scale must be a number, in mm per pixel.") from None
            if not 0 < sc <= 10:
                raise HTTPException(400, "Scale must be between 0 and 10 mm per pixel.")
        return jobs.submit(data, file.filename or "sketch", read_dims.lower() in ("1", "true", "on", "yes"), sc,
                           owner=ensure_owner(request, response), address=address_of(request))

    @app.get("/api/jobs")
    def recent(request: Request) -> list[dict[str, Any]]:
        return jobs.recent(owner_of(request))

    @app.get("/api/jobs/{jid}")
    def status(jid: str, request: Request) -> dict[str, Any]:
        return jobs.public(jobs.get(jid, owner_of(request)))

    @app.post("/api/jobs/{jid}/export")
    def export(jid: str, edit: Edit, request: Request):
        """The DXF again from the stored geometry, without the removed lines (nothing is re-traced)."""
        job = jobs.get(jid, owner_of(request))
        if job["state"] != "done":
            raise HTTPException(409, "The drawing is not ready yet.")
        d = jobs.root / jid
        try:
            data = json.loads((d / FILES["script_drawing" if edit.which == "redrawn" else "drawing"][0])
                              .read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise HTTPException(404, "File not found.") from None
        out = d / f"edited-{uuid.uuid4().hex}.dxf"
        try:
            write_dxf(drawing_from_json(data, set(edit.removed)), out, cfg)
        except Exception:  # noqa: BLE001 - reported to the user, details stay on the server
            raise HTTPException(500, "The edited drawing could not be written.") from None
        stem = Path(job["name"]).stem or "sketch"
        tag = "redrawn-" if edit.which == "redrawn" else ""
        return FileResponse(out, media_type="application/dxf", filename=f"{stem}-{tag}edited.dxf",
                            background=BackgroundTask(out.unlink, missing_ok=True))

    @app.get("/api/jobs/{jid}/live")  # before /{kind}, which would take "live" for a file
    def live_view(jid: str, request: Request, after: int = 0) -> dict[str, Any]:
        job = jobs.get(jid, owner_of(request))
        status = jobs.public(job)  # state first: a finished job then has all its events below
        return {**status, "events": job["live"][max(0, after):]}

    @app.get("/api/jobs/{jid}/{kind}")
    def file(jid: str, kind: str, request: Request, download: int = 0):
        job = jobs.get(jid, owner_of(request))
        if kind not in FILES:
            raise HTTPException(404, "Unknown file.")
        if kind == "input":
            fname, media, ext = job["input"], job["input_type"], Path(job["input"]).suffix
        else:
            if job["state"] != "done" and kind not in LIVE_FILES:
                raise HTTPException(409, "The drawing is not ready yet.")
            fname, media, ext = FILES[kind]
        p = jobs.root / jid / fname
        if not p.is_file():
            raise HTTPException(404, "File not found.")
        stem = Path(job["name"]).stem or "sketch"
        kw: dict[str, Any] = {"media_type": media}
        if download:
            kw["filename"] = f"{stem}{ext}"
        return FileResponse(p, **kw)

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


def serve(host: str = "127.0.0.1", port: int = 8765, config: str | None = None) -> None:
    import uvicorn

    cfg = load_config(config)
    uvicorn.run(create_app(cfg), host=host, port=port, log_level="info")

