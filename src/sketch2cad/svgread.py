"""Read an image-to-SVG model's answer: which drawn things are part edges and which are annotation.

The model (Unlimited-SVG) answers a picture of a dimensioned drawing with an SVG document. Its shapes are
usually good, but it groups them under names it chooses (`plate`, `dimension-arrows`, `opening-centerlines`),
so reading the answer means deciding, for each drawn element, whether it is a part edge ("part") or one of
the things drawn around the part ("annotation": dimension, extension and leader lines, arrowheads, centre
and hidden lines, hatching, grid, frame, title block, notes, background). Text elements are returned apart,
with their position and rotation.

Nothing here runs or fetches anything: `xml.etree` parses (a DOCTYPE or entity declaration is refused),
only geometry and style attributes are read; scripts, images and external references are ignored. `<use>` of
an element of the same document is followed (a few levels deep); the same element used again at the same
place (a model's way of drawing a thick soft line) is drawn once.

The rule, in the order it is applied (first match wins; the reason is kept in `SvgShape.why`):

1. Not drawn: `display:none`, `visibility:hidden`, `<defs>`, `<marker>`, `<pattern>`, `<clipPath>`, `<mask>`.
2. A fill that is a pattern, or a rectangle spanning nearly the whole picture (the `frame` given to
   `parse_svg`, by default the whole viewBox): background, grid or frame.
3. Names. The element's own id/class, then those of its ancestors, innermost first. A name is split into
   words (`hole-and-radius-leaders` -> hole, and, radius, leaders). The first level holding a known word
   decides; if it holds words of both kinds the annotation word wins (that example is leaders).
   Annotation words: dimension, extension, witness, arrow, leader, label, text, note, centre/center,
   centreline, axis, hidden, dash, phantom, hatch, section, background, grid, paper, title, border, frame,
   callout, annotation, construction, guide, ruler, legend, marker, tick, and the pictorial views
   (isometric, pictorial, perspective, axonometric), which are not part of the orthographic drawing, and the
   marks of a damaged or photographed page a model may redraw (stain, texture, noise, shadow, crease, fold,
   wrinkle, aged, vignette, fracture, crack).
   Part words: outline, contour, profile, part, body, silhouette, visible, edge, shape, hole, bore, slot,
   cutout, opening, boundary, object, geometry, plate, flange, boss, rib, shaft. An annotation word ends the search.
4. Style (inherited). A dash pattern or a marker on the ends is annotation (centre, hidden, dimension and
   leader lines), even inside a part-named group. A part-named shape is otherwise part.
5. A shape with no stroke and no part name is annotation (arrowhead, hatch, fill).
6. Neutral shapes (no word anywhere) that are much thinner, lighter or fainter than the shapes the names
   marked as part (or, if no name did, than the neutral shapes' own median) are annotation. Everything else
   is part.

7. Fallback. If the rules above leave no part lines (or almost none: under 3% of the length of the annotation),
   the names were probably misread, and the answer's drawing is kept: every solid, stroked shape that is not
   dashed, has no end markers, is not a pattern or the background, and has none of the words above at any
   level except the weak ones (construction, guide) is made part ("upper-construction",
   "gear-construction", "lower-construction" next to "dimension-lines", "radius-leaders",
   "dimension-labels" and "background" is the case that taught this). Dimension, leader, extension, arrow,
   label, text, note, title, border, frame, grid, hatch, centre, hidden and the page-damage words stay
   annotation.

The rules come from reading several answers, not from fitting numbers to a score; the only numbers are the
fractions named below.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from xml.etree import ElementTree as ET

import numpy as np

SVG_NS = "{http://www.w3.org/2000/svg}"
ANNOTATION_WORDS = frozenset(
    "dimension dimensions dim dims extension extensions ext witness arrow arrows arrowhead arrowheads leader "
    "leaders label labels text texts note notes centre centres center centers centreline centrelines "
    "centerline centerlines axis axes hidden dash dashed phantom hatch hatching section background bg grid "
    "paper title titleblock border frame callout callouts annotation annotations construction guide "
    "guides ruler legend marker markers tick ticks isometric pictorial perspective axonometric "
    "stain stains texture textured noise shadow shadows crease creases fold folds wrinkle wrinkles aged vignette "
    "fracture fractures crack cracks".split())
# annotation words that only mean "not part" when nothing better is drawn: see rule 7
WEAK_WORDS = frozenset("construction constructions guide guides".split())
PART_WORDS = frozenset(
    "outline outlines contour profile part body silhouette visible edge edges shape hole holes bore bores slot "
    "slots cutout cutouts opening openings boundary object geometry plate flange boss rib shaft".split())
SKIP_TAGS = frozenset({"defs", "marker", "pattern", "clippath", "mask", "symbol", "title", "desc", "metadata",
                       "style", "script", "image", "foreignobject", "filter", "lineargradient", "radialgradient"})
MAX_USE_DEPTH = 6
FALLBACK_SHARE = 0.03  # part length under this share of the annotation length: rule 7
BACKGROUND_SPAN = 0.85  # a rectangle this wide and this tall (share of the picture) is background or frame
THIN = 0.6  # neutral strokes thinner than this share of the part's width are annotation
FAINT = 0.6  # ... or fainter than this share of the part's opacity
LIGHTER = 0.2  # ... or lighter than the part's colour by this much (luminance, 0..1)
FLATTEN_STEP = 4.0  # user units between points on a flattened curve
MIN_CURVE_POINTS = 8
INHERITED = ("stroke", "stroke-width", "stroke-dasharray", "stroke-opacity", "fill", "fill-opacity", "marker-start",
             "marker-end", "marker-mid", "font-size", "text-anchor", "letter-spacing", "visibility")
NO = ("none", "", "0")


# ------------------------------------------------------------------------------------ result types
@dataclass
class SubPath:
    pts: np.ndarray  # (n, 2) user units, y down
    closed: bool = False
    straight: np.ndarray | None = None  # (n - 1,) bool: the segment after point i is a straight one


@dataclass
class SvgShape:
    kind: str  # line | polyline | polygon | path | rect | circle | ellipse
    subpaths: list[SubPath]
    role: str  # part | annotation
    why: str  # the rule that decided
    group: str = ""  # ids of the enclosing groups, outermost first
    stroke_width: float = 0.0
    circle: tuple[float, float, float] | None = None  # (cx, cy, r) when the shape is exactly a circle


@dataclass
class SvgText:
    text: str
    x: float  # start of the baseline
    y: float
    rotation: float  # degrees, clockwise on the page (y down)
    size: float  # font size, user units
    anchor: str = "start"
    spacing: float = 0.0  # letter spacing, user units
    group: str = ""

    def box(self) -> np.ndarray:
        """The text's four corners (user units), from its length and size (no font is loaded)."""
        n = max(len(self.text), 1)
        w = 0.6 * self.size * n + self.spacing * n
        x0 = {"start": 0.0, "middle": -w / 2, "end": -w}.get(self.anchor, 0.0)
        top, bottom = -0.8 * self.size, 0.2 * self.size
        c = np.array([[x0, top], [x0 + w, top], [x0 + w, bottom], [x0, bottom]])
        a = math.radians(self.rotation)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        return c @ R.T + [self.x, self.y]


@dataclass
class SvgDoc:
    view: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # x, y, w, h of the viewBox
    shapes: list[SvgShape] = field(default_factory=list)
    texts: list[SvgText] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def geometry(self) -> list[SvgShape]:
        return [s for s in self.shapes if s.role == "part"]

    @property
    def annotation(self) -> list[SvgShape]:
        return [s for s in self.shapes if s.role == "annotation"]


# ------------------------------------------------------------------------------------ text -> tree
def _extract(content: str) -> str | None:
    """The `<svg ...>` document inside a model answer (which may carry prose, a code fence or thinking),
    closed if the answer was cut off (a path cut in the middle keeps the points written so far)."""
    start = content.find("<svg")
    if start < 0:
        return None
    end = content.rfind("</svg>")
    if end > start:
        return content[start:end + 6]
    doc = content[start:]
    cut = doc.rfind(">") + 1
    tail = re.match(r'<(?:path|polyline|polygon)\s[^<>]*?(?<![\w-])(?:d|points)="[^"<>]*$', doc[cut:])
    if tail and " " in tail.group(0):  # a runaway answer is cut inside a long path: keep the numbers it got to
        doc = doc[:cut] + tail.group(0).rsplit(" ", 1)[0] + '"/>'
    else:
        doc = doc[:cut]  # drop a half-written tag
    stack: list[str] = []
    for m in re.finditer(r"<(/?)([A-Za-z][\w:.-]*)[^<>]*?(/?)>", doc):
        closing, name, selfclosed = m.groups()
        if selfclosed:
            continue
        if closing:
            if name in stack:  # the innermost open tag of that name
                del stack[len(stack) - 1 - stack[::-1].index(name):]
        else:
            stack.append(name)
    return doc + "".join(f"</{n}>" for n in reversed(stack))


def _tag(el: ET.Element) -> str:
    t = el.tag if isinstance(el.tag, str) else ""
    return t.split("}")[-1].lower()


# ------------------------------------------------------------------------------------ numbers, style
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _num(v: str | None, default: float = 0.0) -> float:
    m = _NUM.search(v or "")
    return float(m.group()) if m else default


def _css(text: str) -> dict[str, dict[str, str]]:
    """Simple rules of a <style> block: `.cls`, `tag` and `#id` selectors (comma separated), no nesting."""
    rules: dict[str, dict[str, str]] = {}
    for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", text, flags=re.S)):
        decl = {k.strip().lower(): v.strip()
                for k, v in (p.split(":", 1) for p in (x.strip() for x in body.split(";")) if ":" in p)}
        for s in sel.split(","):
            rules.setdefault(s.strip(), {}).update(decl)
    return rules


def _own_style(el: ET.Element, css: dict[str, dict[str, str]]) -> dict[str, str]:
    st: dict[str, str] = {}
    for sel in (_tag(el), *(f".{c}" for c in el.get("class", "").split()), f"#{el.get('id', '')}"):
        st.update(css.get(sel, {}))
    for k in (*INHERITED, "opacity", "display"):
        if el.get(k) is not None:
            st[k] = el.get(k).strip()
    for p in el.get("style", "").split(";"):
        if ":" in p:
            k, v = p.split(":", 1)
            st[k.strip().lower()] = v.strip()
    return st


def _luminance(colour: str | None) -> float | None:
    if not colour or colour in ("none", "currentColor") or colour.startswith("url"):
        return None
    c = colour.strip().lower()
    c = {"black": "#000000", "white": "#ffffff", "gray": "#808080", "grey": "#808080", "red": "#ff0000",
         "blue": "#0000ff", "green": "#008000"}.get(c, c)
    if re.fullmatch(r"#[0-9a-f]{3}", c):
        c = "#" + "".join(ch * 2 for ch in c[1:])
    if re.fullmatch(r"#[0-9a-f]{6}", c):
        r, g, b = (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    m = re.fullmatch(r"rgba?\(([^)]*)\)", c)
    if m:
        v = [_num(x) for x in re.split(r"[,\s/]+", m[1].strip())[:3]]
        if len(v) == 3:
            return (0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]) / 255
    return None


def _words(*names: str) -> set[str]:
    out: set[str] = set()
    for n in names:
        n = re.sub(r"([a-z])([A-Z])", r"\1 \2", n or "")
        out |= {w for w in re.split(r"[^a-z0-9]+", n.lower()) if w}
    return out


# ------------------------------------------------------------------------------------ transforms
def _matrix(text: str | None) -> np.ndarray:
    M = np.eye(3)
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", text or ""):
        a = [float(x) for x in _NUM.findall(args)]
        T = np.eye(3)
        name = name.lower()
        if name == "translate" and a:
            T[:2, 2] = [a[0], a[1] if len(a) > 1 else 0.0]
        elif name == "scale" and a:
            T[0, 0], T[1, 1] = a[0], a[1] if len(a) > 1 else a[0]
        elif name == "rotate" and a:
            r = math.radians(a[0])
            T[:2, :2] = [[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]]
            if len(a) >= 3:
                about = np.array([[1, 0, a[1]], [0, 1, a[2]], [0, 0, 1.0]])
                T = about @ T @ np.linalg.inv(about)
        elif name == "matrix" and len(a) == 6:
            T[:2, :] = [[a[0], a[2], a[4]], [a[1], a[3], a[5]]]
        elif name == "skewx" and a:
            T[0, 1] = math.tan(math.radians(a[0]))
        elif name == "skewy" and a:
            T[1, 0] = math.tan(math.radians(a[0]))
        M = M @ T
    return M


def _apply(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ M[:2, :2].T + M[:2, 2]


def _similarity(M: np.ndarray) -> float | None:
    """The scale of M if it is a rotation (or mirror) with one scale, else None."""
    a, b, c, d = M[0, 0], M[1, 0], M[0, 1], M[1, 1]
    s1, s2 = math.hypot(a, b), math.hypot(c, d)
    if s1 < 1e-9 or abs(s1 - s2) > 1e-3 * s1 or abs(a * c + b * d) > 1e-3 * s1 * s2:
        return None
    return s1


# ------------------------------------------------------------------------------------ paths
class _Scan:
    def __init__(self, s: str):
        self.s, self.i = s, 0

    def ws(self) -> None:
        while self.i < len(self.s) and (self.s[self.i].isspace() or self.s[self.i] == ","):
            self.i += 1

    def number(self) -> float:
        self.ws()
        m = _NUM.match(self.s, self.i)
        if not m:
            raise ValueError("number expected")
        self.i = m.end()
        return float(m.group())

    def flag(self) -> float:
        self.ws()
        if self.i < len(self.s) and self.s[self.i] in "01":
            self.i += 1
            return float(self.s[self.i - 1])
        raise ValueError("flag expected")

    def point(self) -> np.ndarray:
        return np.array([self.number(), self.number()])


def _bezier(ctrl: list[np.ndarray]) -> np.ndarray:
    P = np.array(ctrl)
    n = max(MIN_CURVE_POINTS, int(np.hypot(*np.diff(P, axis=0).T).sum() / FLATTEN_STEP) + 1)
    t = np.linspace(0, 1, n)[:, None]
    if len(P) == 3:
        return (1 - t) ** 2 * P[0] + 2 * (1 - t) * t * P[1] + t ** 2 * P[2]
    return (1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t ** 2 * P[2] + t ** 3 * P[3]


def _arc(p0: np.ndarray, rx: float, ry: float, phi: float, large: bool, sweep: bool, p1: np.ndarray) -> np.ndarray:
    """SVG endpoint arc (spec F.6.5) -> points from p0 to p1."""
    if np.allclose(p0, p1):
        return np.array([p0])
    rx, ry = abs(rx), abs(ry)
    if rx < 1e-9 or ry < 1e-9:
        return np.array([p0, p1])
    c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    dx, dy = (p0[0] - p1[0]) / 2, (p0[1] - p1[1]) / 2
    x1, y1 = c * dx + s * dy, -s * dx + c * dy
    lam = x1 * x1 / (rx * rx) + y1 * y1 / (ry * ry)
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1
    den = rx * rx * y1 * y1 + ry * ry * x1 * x1
    k = math.sqrt(max(num / den, 0.0)) * (-1 if large == sweep else 1)
    cx1, cy1 = k * rx * y1 / ry, -k * ry * x1 / rx
    cx, cy = c * cx1 - s * cy1 + (p0[0] + p1[0]) / 2, s * cx1 + c * cy1 + (p0[1] + p1[1]) / 2

    def ang(ux, uy, vx, vy):
        return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)

    th1 = ang(1, 0, (x1 - cx1) / rx, (y1 - cy1) / ry)
    dth = ang((x1 - cx1) / rx, (y1 - cy1) / ry, (-x1 - cx1) / rx, (-y1 - cy1) / ry)
    if not sweep and dth > 0:
        dth -= 2 * math.pi
    elif sweep and dth < 0:
        dth += 2 * math.pi
    n = max(MIN_CURVE_POINTS, int(abs(dth) * max(rx, ry) / FLATTEN_STEP) + 1)
    t = th1 + dth * np.linspace(0, 1, n)
    pts = np.c_[rx * np.cos(t), ry * np.sin(t)] @ np.array([[c, s], [-s, c]]) + [cx, cy]
    pts[0], pts[-1] = p0, p1
    return pts


def parse_path(d: str) -> list[SubPath]:
    """Path data -> subpaths in the path's own units. Malformed data keeps what was read before the error."""
    sc = _Scan(d or "")
    subs: list[SubPath] = []
    cur = start = np.zeros(2)
    pts: list[np.ndarray] = []
    straight: list[bool] = []
    last_c: np.ndarray | None = None  # last control point, for S and T
    last = ""

    def flush(closed: bool) -> None:
        if len(pts) > 1:
            subs.append(SubPath(np.array(pts), closed, np.array(straight, bool)))
        pts.clear()
        straight.clear()

    def add(seg: np.ndarray, is_straight: bool) -> None:
        for q in seg[1:]:
            pts.append(q)
            straight.append(is_straight)

    cmd = ""
    try:
        while True:
            sc.ws()
            if sc.i >= len(sc.s):
                break
            if sc.s[sc.i].isalpha():
                cmd = sc.s[sc.i]
                sc.i += 1
                if cmd in "Zz":
                    if pts and not np.allclose(pts[-1], start):
                        pts.append(start.copy())
                        straight.append(True)
                    flush(True)
                    cur, last = start, "Z"
                    continue
            elif not cmd or cmd in "Zz":
                break
            rel = cmd.islower()
            C = cmd.upper()
            off = cur if rel else np.zeros(2)
            if C == "M":
                nxt = sc.point() + off
                flush(False)
                cur = start = nxt
                pts.append(cur.copy())
                cmd = "l" if rel else "L"  # further pairs are line-tos
                last, last_c = "M", None
                continue
            if not pts:
                pts.append(cur.copy())
            if C == "L":
                nxt = sc.point() + off
                add(np.array([cur, nxt]), True)
            elif C == "H":
                nxt = np.array([sc.number() + (cur[0] if rel else 0.0), cur[1]])
                add(np.array([cur, nxt]), True)
            elif C == "V":
                nxt = np.array([cur[0], sc.number() + (cur[1] if rel else 0.0)])
                add(np.array([cur, nxt]), True)
            elif C == "C":
                c1, c2, nxt = sc.point() + off, sc.point() + off, sc.point() + off
                add(_bezier([cur, c1, c2, nxt]), False)
                last_c = c2
            elif C == "S":
                c2, nxt = sc.point() + off, sc.point() + off
                c1 = 2 * cur - last_c if last_c is not None and last in ("C", "S") else cur
                add(_bezier([cur, c1, c2, nxt]), False)
                last_c = c2
            elif C == "Q":
                c1, nxt = sc.point() + off, sc.point() + off
                add(_bezier([cur, c1, nxt]), False)
                last_c = c1
            elif C == "T":
                nxt = sc.point() + off
                c1 = 2 * cur - last_c if last_c is not None and last in ("Q", "T") else cur
                add(_bezier([cur, c1, nxt]), False)
                last_c = c1
            elif C == "A":
                rx, ry, phi = sc.number(), sc.number(), sc.number()
                large, sweep = sc.flag(), sc.flag()
                nxt = sc.point() + off
                add(_arc(cur, rx, ry, phi, bool(large), bool(sweep), nxt), False)
            else:
                break
            cur, last = nxt, C
    except (ValueError, IndexError):
        pass
    flush(False)
    return subs


def _points(text: str | None) -> np.ndarray:
    v = [float(x) for x in _NUM.findall(text or "")]
    return np.array(v[: len(v) // 2 * 2]).reshape(-1, 2)


# ------------------------------------------------------------------------------------ the walk
@dataclass
class _Ctx:
    M: np.ndarray
    style: dict[str, str]
    ids: tuple[str, ...]
    words: tuple[set[str], ...]  # of each enclosing level, outermost first
    opacity: float = 1.0
    depth: int = 0


@dataclass
class _Raw:
    shape: SvgShape
    opacity: float
    luminance: float | None
    named: tuple[str, str] | None
    rescuable: bool = False  # rule 7 may make it part


def _decide_words(levels: list[set[str]]) -> tuple[str, str] | None:
    """Innermost level with a known word decides; annotation words beat part words within one level."""
    for w in reversed(levels):
        a, p = w & ANNOTATION_WORDS, w & PART_WORDS
        if a:
            return "annotation", f"name: {sorted(a)[0]}"
        if p:
            return "part", f"name: {sorted(p)[0]}"
    return None


def parse_svg(content: str, frame: tuple[float, float, float, float] | None = None) -> SvgDoc:
    """Parse a model answer into part shapes, annotation shapes and texts (user units of the viewBox).
    `frame`: (x0, y0, x1, y1) of the area the picture really covers inside the viewBox (rule 2); default all.
    Never raises on bad input: an unreadable answer gives an empty document with a note."""
    doc = SvgDoc()
    svg = _extract(content or "")
    if svg is None:
        doc.notes.append("no <svg> in the answer")
        return doc
    if re.search(r"<!(?:DOCTYPE|ENTITY)", content, re.I):
        doc.notes.append("a DOCTYPE or entity declaration was refused")
        return doc
    try:
        root = ET.fromstring(svg)
    except ET.ParseError as e:
        # a model sometimes writes a tag badly late in the answer: keep what comes before the error
        line, col = getattr(e, "position", (1, 0))
        rows = svg.split("\n")
        before = "\n".join([*rows[: max(line - 1, 0)], rows[min(max(line - 1, 0), len(rows) - 1)][:col]])
        before = before[: before.rfind("<")] if "<" in before else before  # without the broken tag
        try:
            root = ET.fromstring(_extract(before) or "")
            doc.notes.append(f"answer cut at line {line} (malformed XML: {e})")
        except ET.ParseError:
            doc.notes.append(f"malformed XML: {e}")
            return doc
    vb = [float(x) for x in _NUM.findall(root.get("viewBox", ""))]
    if len(vb) == 4 and vb[2] > 0 and vb[3] > 0:
        doc.view = (vb[0], vb[1], vb[2], vb[3])
    else:
        doc.view = (0.0, 0.0, _num(root.get("width"), 1024.0), _num(root.get("height"), 1024.0))
    css = _css(" ".join(el.text or "" for el in root.iter() if _tag(el) == "style"))
    base = _Ctx(np.eye(3), {"stroke": "none", "fill": "black", "stroke-width": "1", "font-size": "16"}, (), ())
    own = _own_style(root, css)
    base.style.update({k: v for k, v in own.items() if v != "inherit"})
    x0, y0, w0, h0 = doc.view
    state = _State(css, doc, {el.get("id"): el for el in root.iter() if el.get("id")},
                   frame or (x0, y0, x0 + w0, y0 + h0))
    _walk(root, base, state)

    # rule 6: what "as heavy as the part" means is set by the shapes the names marked as part
    ref = [r for r in state.raw if r.named and r.named[0] == "part" and r.shape.role == "part"
           and r.shape.stroke_width > 0]
    if not ref:
        ref = [r for r in state.raw if r.named is None and r.shape.role == "part" and r.shape.stroke_width > 0]
    w = float(np.median([r.shape.stroke_width for r in ref])) if ref else 0.0
    o = float(np.median([r.opacity for r in ref])) if ref else 1.0
    lums = [r.luminance for r in ref if r.luminance is not None]
    lum = float(np.median(lums)) if lums else None
    for r in state.raw:
        s = r.shape
        if s.role == "part" and r.named is None:
            if w and s.stroke_width and s.stroke_width < THIN * w:
                s.role, s.why = "annotation", "style: thinner than the part"
            elif r.opacity < FAINT * o:
                s.role, s.why = "annotation", "style: fainter than the part"
            elif lum is not None and r.luminance is not None and r.luminance > lum + LIGHTER:
                s.role, s.why = "annotation", "style: lighter than the part"
        doc.shapes.append(s)
    # rule 7
    part_len, ann_len = (sum(_length(s) for s in doc.shapes if s.role == r) for r in ("part", "annotation"))
    if part_len <= FALLBACK_SHARE * ann_len:
        kept = [r.shape for r in state.raw if r.rescuable and r.shape.role == "annotation"]
        for s in kept:
            s.role, s.why = "part", "fallback: solid stroked shape, no annotation word (" + s.why + ")"
        if kept:
            doc.notes.append(f"the names left no part lines: {len(kept)} solid shapes kept as part")
    return doc


def _length(s: SvgShape) -> float:
    return float(sum(np.hypot(*np.diff(sp.pts, axis=0).T).sum() for sp in s.subpaths))


@dataclass
class _State:
    css: dict
    doc: SvgDoc
    by_id: dict[str, ET.Element]
    frame: tuple[float, float, float, float]
    raw: list[_Raw] = field(default_factory=list)
    used: set = field(default_factory=set)


def _walk(el: ET.Element, ctx: _Ctx, st: _State) -> None:
    for child in el:
        if _tag(child) not in SKIP_TAGS:
            _visit(child, ctx, st)


def _visit(child: ET.Element, ctx: _Ctx, st: _State, from_use: bool = False) -> None:
    tag = _tag(child)
    own = _own_style(child, st.css)
    style = {**ctx.style, **{k: v for k, v in own.items() if v != "inherit"}}
    if own.get("display", "") == "none" or style.get("visibility") in ("hidden", "collapse"):
        return
    names = _words(child.get("id", ""), child.get("class", ""), child.get("aria-label", ""))
    M = ctx.M @ _matrix(child.get("transform"))
    sub = _Ctx(M, style, (*ctx.ids, child.get("id", "")), (*ctx.words, names),
               ctx.opacity * min(max(_num(own.get("opacity"), 1.0), 0.0), 1.0), ctx.depth)
    if tag == "use":
        href = (child.get("href") or child.get("{http://www.w3.org/1999/xlink}href") or "").lstrip("#")
        target = st.by_id.get(href)
        if target is None or ctx.depth >= MAX_USE_DEPTH:
            return
        sub.M = M @ _matrix(f"translate({_num(child.get('x'))} {_num(child.get('y'))})")
        key = (href, tuple(np.round(sub.M, 3).ravel()))
        if key in st.used:  # the same thing drawn again in the same place
            return
        st.used.add(key)
        sub.depth += 1
        _visit(target, sub, st, True)
    elif tag in ("g", "a", "svg", "switch") or (from_use and tag == "symbol"):
        _walk(child, sub, st)
    elif tag == "text":
        _text(child, sub, st.doc)
    elif tag not in SKIP_TAGS:
        _shape(child, tag, sub, st)


def _text(el: ET.Element, ctx: _Ctx, doc: SvgDoc) -> None:
    text = re.sub(r"\s+", " ", "".join(el.itertext())).strip()
    if not text:
        return
    place = el
    if el.get("x") is None:  # a tspan may carry the position
        place = next((t for t in el.iter() if t is not el and _tag(t) == "tspan" and t.get("x") is not None), el)
    xs, ys = _NUM.findall(place.get("x", "0")), _NUM.findall(place.get("y", el.get("y", "0")))
    M = ctx.M
    p = _apply(M, np.array([[float(xs[0]) if xs else 0.0, float(ys[0]) if ys else 0.0]]))[0]
    scale = math.hypot(M[0, 0], M[1, 0])
    fs = ctx.style.get("font-size", "16")
    size = 16.0 * _num(fs) / 100 if "%" in fs else _num(fs, 16.0)
    doc.texts.append(SvgText(text, float(p[0]), float(p[1]), math.degrees(math.atan2(M[1, 0], M[0, 0])), size * scale,
                             ctx.style.get("text-anchor", "start"), _num(ctx.style.get("letter-spacing")) * scale,
                             "/".join(i for i in ctx.ids if i)))


def _shapes_of(el: ET.Element, tag: str) -> tuple[list[SubPath], tuple[float, float, float, float] | None]:
    """The subpaths of an element in its own units, and (cx, cy, rx, ry) for a circle or ellipse."""
    g = lambda k, d=0.0: _num(el.get(k), d)  # noqa: E731
    if tag == "line":
        return [SubPath(np.array([[g("x1"), g("y1")], [g("x2"), g("y2")]]), False, np.array([True]))], None
    if tag in ("polyline", "polygon"):
        p = _points(el.get("points"))
        if len(p) < 2:
            return [], None
        if tag == "polygon":
            p = np.vstack([p, p[:1]])
        return [SubPath(p, tag == "polygon", np.ones(len(p) - 1, bool))], None
    if tag == "path":
        return parse_path(el.get("d", "")), None
    if tag == "rect":
        x, y, w, h = g("x"), g("y"), g("width"), g("height")
        if w <= 0 or h <= 0:
            return [], None
        rx, ry = min(g("rx", g("ry")), w / 2), min(g("ry", g("rx")), h / 2)
        if rx > 0 and ry > 0:
            return parse_path(f"M{x + rx} {y}H{x + w - rx}A{rx} {ry} 0 0 1 {x + w} {y + ry}V{y + h - ry}"
                              f"A{rx} {ry} 0 0 1 {x + w - rx} {y + h}H{x + rx}A{rx} {ry} 0 0 1 {x} {y + h - ry}"
                              f"V{y + ry}A{rx} {ry} 0 0 1 {x + rx} {y}Z"), None
        return [SubPath(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]]), True,
                        np.ones(4, bool))], None
    if tag in ("circle", "ellipse"):
        rx, ry = (g("r"), g("r")) if tag == "circle" else (g("rx"), g("ry"))
        if rx <= 0 or ry <= 0:
            return [], None
        cx, cy = g("cx"), g("cy")
        n = max(24, int(2 * math.pi * max(rx, ry) / FLATTEN_STEP))
        t = np.linspace(0, 2 * math.pi, n + 1)
        return [SubPath(np.c_[cx + rx * np.cos(t), cy + ry * np.sin(t)], True, np.zeros(n, bool))], (cx, cy, rx, ry)
    return [], None


def _shape(el: ET.Element, tag: str, ctx: _Ctx, state: _State) -> None:
    subs, round_ = _shapes_of(el, tag)
    if not subs:
        return
    circle = None
    sim = _similarity(ctx.M)
    if round_ is not None and sim is not None and abs(round_[2] - round_[3]) <= 0.02 * max(round_[2], round_[3]):
        c = _apply(ctx.M, np.array([[round_[0], round_[1]]]))[0]
        circle = (float(c[0]), float(c[1]), float((round_[2] + round_[3]) / 2 * sim))
    subs = [SubPath(_apply(ctx.M, s.pts), s.closed, s.straight) for s in subs]
    st = ctx.style
    stroke = st.get("stroke", "none")
    has_stroke = stroke not in ("none", "transparent", "")
    fill = st.get("fill", "black")
    span = np.ptp(np.vstack([s.pts for s in subs]), axis=0)
    fx0, fy0, fx1, fy1 = state.frame
    whole_picture = (tag == "rect" and span[0] >= BACKGROUND_SPAN * (fx1 - fx0)
                     and span[1] >= BACKGROUND_SPAN * (fy1 - fy0))
    named = _decide_words([w for w in ctx.words if w])
    dashed = st.get("stroke-dasharray", "none") not in NO
    marked = any(st.get(k, "none") not in NO for k in ("marker-start", "marker-end", "marker-mid"))
    shape = SvgShape(tag, subs, "part", "default", "/".join(i for i in ctx.ids if i),
                     _num(st.get("stroke-width"), 1.0) * (sim or 1.0), circle)
    if fill.startswith("url("):
        shape.role, shape.why = "annotation", "fill is a pattern (grid, hatch)"
    elif whole_picture:
        shape.role, shape.why = "annotation", "a rectangle across the whole picture (background or frame)"
    elif named is not None and named[0] == "annotation":
        shape.role, shape.why = named
    elif dashed:
        shape.role, shape.why = "annotation", "style: dash pattern (centre or hidden line)"
    elif marked:
        shape.role, shape.why = "annotation", "style: marker on the ends (dimension or leader line)"
    elif named is not None:
        shape.role, shape.why = named
    elif not has_stroke:
        shape.role, shape.why = "annotation", "no stroke (arrowhead, hatch, fill)"
    lum = _luminance(stroke)
    stroke_opacity = _num(st.get("stroke-opacity"), 1.0)
    strong = any((w & ANNOTATION_WORDS) - WEAK_WORDS for w in ctx.words)
    rescuable = has_stroke and not (dashed or marked or fill.startswith("url(") or strong or whole_picture)
    state.raw.append(_Raw(shape, ctx.opacity * stroke_opacity, lum, named, rescuable))
