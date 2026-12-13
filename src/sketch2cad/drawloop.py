"""Draw, check, correct. The model writes a drawing script for the sketch, our code lays the drawing
over the sketch and lists where the two disagree, and the model rewrites the script. The attempt that
matches the sketch best is kept. Answers are data: scripts are read by `drawscript`, never run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .drawcheck import Check, check, describe
from .drawscript import BadScript, extract_code, read_script
from .export import Drawing
from .read import _cache_file, _encode, post_chat

ROUNDS = 3  # corrections after the first drawing
LONG_SIDE = 1600
MAX_TOKENS = 8000
MAX_EDGES = 15  # most unsupported edges, and open ends, named in one correction
MAX_CODE = 6000  # a longer script is sent back as its list of calls

RULES = """Units are millimetres, true to the written dimensions. x points right, y points up.
You may use only: variables, arithmetic, for loops over lists or range(), math functions (sin, cos, radians, sqrt), and these calls:
line(x1, y1, x2, y2)         a visible edge
arc(cx, cy, r, start, end)   a visible curved edge; degrees, counter-clockwise from start to end
circle(cx, cy, r)            a hole or round feature
hidden_line(x1, y1, x2, y2)  a hidden (dashed) edge
These do the tangent work for you; they draw ordinary lines, arcs and circles:
rect(x, y, w, h, r)          rectangle with corner at (x, y); r (optional) rounds all four corners
outline([(x, y, r), ...])    closed polygon through the corners in order; r rounds that corner (0 = sharp)
path([(x, y, r), ...])       the same, left open
slot(x1, y1, x2, y2, r)      slot with round ends: end centres (x1, y1), (x2, y2), end radius r
hole_ring(cx, cy, pitch_r, n, start_deg, r)   n holes of radius r on a circle of radius pitch_r
belt([(cx, cy, r), ...], [side, ...])   closed outline that goes round discs in order and joins them tangentially.
    r > 0 goes round that disc counter-clockwise, r < 0 clockwise (an S-bend), r = 0 a sharp point.
    side i joins disc i to the next one: 0 = straight tangent line, R > 0 = arc of radius R bulging outwards,
    R < 0 = arc of radius |R| curving in (a waist).
First assign the written sizes to variables, then compute every coordinate from them.
A size written in inches must be multiplied by 25.4 first. When a size is not written, estimate it from the picture, using a written size as the ruler.
A Ø mark means a diameter and an R mark a radius; never use a length as a diameter, or a diameter as a length.
Do not draw dimension lines, extension lines, leaders, arrowheads, centre lines, text, borders, title blocks or 3D pictures.
If the sheet has several views, draw each where it sits on the sheet, without overlapping. Edges must meet exactly at their ends.
No function definitions, no comprehensions, no other imports."""  # noqa: E501 - the prompt as sent
ONLY = " Answer with one ```python block only."

FIRST = ("This is a photo or scan of a hand-drawn engineering sketch. Redraw the part it shows by writing "
         "a short Python-like drawing script.\n" + RULES + ONLY)

AGAIN = """The first image is a photo or scan of a hand-drawn engineering sketch. You wrote the script below to redraw the part it shows.
The second image is your drawing laid over the sketch by a program: a green line has a sketch line under it, a red line does not. Hidden edges are not shown on it.
A grey sketch line with no coloured line on it is either a dimension line or a note (leave it out) or a part edge you missed (add it).
The program fits your drawing to a sketch that is not to scale and can be wrong, so look at the sketch itself before you change anything.
{problems}
Sizes written on the sketch: {sizes}
Your script:
```python
{code}
```
The script may be wrong in ways the program cannot see. First compare the sketch with your drawing and write at most 10 short lines: the part edges you missed, the edges you added that are not part edges, and the wrong positions, shapes or sizes. Then write the whole corrected script, keeping what is already right.
""" + RULES + " Put the script in one ```python block after your lines."  # noqa: E501 - the prompt as sent

UNREADABLE = """This is a photo or scan of a hand-drawn engineering sketch. Redraw the part it shows by writing a short Python-like drawing script.
Your last answer could not be used: {error}. Write the whole script again, shorter and simpler.
""" + RULES + ONLY  # noqa: E501 - the prompt as sent


@dataclass
class Attempt:
    content: str
    drawing: Drawing | None = None
    check: Check | None = None
    error: str = ""
    seconds: float = 0.0


@dataclass
class Result:
    attempts: list[Attempt]
    best: int | None  # the attempt that matches the sketch best; None when none could be read
    error: str = ""  # why the loop stopped early, when the model could not be asked

    @property
    def drawing(self) -> Drawing | None:
        return None if self.best is None else self.attempts[self.best].drawing


def _ask(cfg: dict, images: list[str], prompt: str, cache_dir: Path) -> tuple[dict | None, str | None]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cf, model = _cache_file(cache_dir, cfg["vlm"],
                            lambda m: hashlib.sha256("\0".join([*images, prompt, m]).encode()).hexdigest())
    if cf.exists():
        return json.loads(cf.read_text(encoding="utf-8")), None
    content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}} for b in images]
    payload = {"model": model, "temperature": 0.0, "max_tokens": MAX_TOKENS,
               "messages": [{"role": "user", "content": [*content, {"type": "text", "text": prompt}]}],
               "chat_template_kwargs": {"enable_thinking": False}}
    mcfg = dict(cfg["geometry_model"], url=cfg["vlm"]["url"], timeout_s=900, retries=2)
    rec, error = post_chat(mcfg, payload)
    if rec is not None:
        cf.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    return rec, error


def _attempt(rec: dict, ink: np.ndarray, gray: np.ndarray, dims: list) -> Attempt:
    content = rec["content"].split("</think>")[-1]
    a = Attempt(content, seconds=float(rec.get("seconds") or 0.0))
    try:
        a.drawing = read_script(content)
    except BadScript as e:
        a.error = str(e)
        return a
    a.check = check(a.drawing, ink, gray, dims)
    return a


def problems(c: Check) -> str:
    out = []
    if c.unsupported:
        out.append("Edges of yours with no sketch line under them:\n" + "\n".join(c.unsupported[:MAX_EDGES]))
    if c.missing_sizes:
        out.append("Written sizes that nothing in your drawing has: " + ", ".join(c.missing_sizes))
    if c.open_ends:
        out.append("Line or arc ends that meet nothing, at (x, y): "
                   + ", ".join(f"({x:g}, {y:g})" for x, y in np.round(c.open_ends[:MAX_EDGES], 1).tolist()))
    none = "The program found no certain fault. Compare the two images for edges that are missing or wrong."
    return "\n".join(out) or none


def _correction(a: Attempt, dims: list, evidence: str = "") -> str:
    code = extract_code(a.content).strip()
    if len(code) > MAX_CODE:
        code = "\n".join(describe(e) for _, e in a.drawing.entities)[:MAX_CODE]
    sizes = [d.text for d in dims if d.status != "rejected"]
    return AGAIN.format(problems=problems(a.check), sizes=", ".join(sizes) or "none read", code=code) + evidence


def _done(c: Check) -> bool:
    return c.support >= 0.98 and not c.missing_sizes and not c.open_ends


def draw_loop(image: np.ndarray, ink: np.ndarray, gray: np.ndarray, dims: list, cfg: dict, cache_dir: Path,
              rounds: int = ROUNDS, evidence: str = "") -> Result:
    """`image`: the photo as given; `ink`, `gray`: the restored page; `dims`: the sizes read from it.
    `evidence`: extra text for every prompt (what our own code read from the sketch); none by default."""
    sketch = _encode(image, LONG_SIDE)[0]
    attempts: list[Attempt] = []
    images, prompt = [sketch], FIRST + evidence
    error = ""
    for _ in range(rounds + 1):
        rec, why = _ask(cfg, images, prompt, cache_dir)
        if rec is None:
            error = why or "the model gave no answer"
            break
        a = _attempt(rec, ink, gray, dims)
        if attempts and extract_code(a.content).strip() == extract_code(attempts[-1].content).strip():
            break  # nothing more to gain: the model repeats itself
        attempts.append(a)
        if a.check is None:
            last = next((b for b in reversed(attempts) if b.check is not None), None)
            if last is None:
                images, prompt = [sketch], UNREADABLE.format(error=a.error) + evidence
                continue
            a = last  # correct the last readable one again, saying the rewrite was unusable
            images = [sketch, _encode(a.check.overlay, LONG_SIDE)[0]]
            prompt = _correction(a, dims, evidence) + f"\nYour last rewrite could not be used: {attempts[-1].error}."
            continue
        if _done(a.check):
            break
        images, prompt = [sketch, _encode(a.check.overlay, LONG_SIDE)[0]], _correction(a, dims, evidence)
    readable = [i for i, a in enumerate(attempts) if a.check is not None]
    best = max(readable, key=lambda i: attempts[i].check.score) if readable else None
    return Result(attempts, best, error)
