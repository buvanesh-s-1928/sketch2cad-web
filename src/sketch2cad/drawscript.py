"""Read a drawing script written by a model, without ever executing it.

The model writes a few lines of Python-like code: variables, lists of points, arithmetic, `for` loops
and the drawing calls `line`, `circle`, `arc` and `hidden_line`, plus shapes that do the tangent work
(`outline`, `path`, `rect`, `slot`, `hole_ring`, `belt`; they draw only lines, arcs and circles). That lets it work
out positions from the written sizes instead of typing every number. The text comes from a model that was
shown an uploaded image,
so it is untrusted: it is parsed into a syntax tree and walked here, and anything outside the small
list below is refused. Python's `eval` / `exec` / `compile`-to-run are never used.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass
from typing import Any

from .export import Drawing
from .geometry import Arc, Circle, Line

MAX_CHARS = 20_000
MAX_STEPS = 50_000
MAX_ENTITIES = 3000
MAX_ITEMS = 1000  # longest list, tuple or range
MAX_NUMBER = 1e6
MAX_COORD = 1e5

BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
          ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
FUNCTIONS = {"sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin, "acos": math.acos,
             "atan": math.atan, "atan2": math.atan2, "sqrt": math.sqrt, "radians": math.radians,
             "degrees": math.degrees, "hypot": math.hypot, "abs": abs, "min": min, "max": max, "round": round}


SHAPES = {"outline": (1, 1), "path": (1, 1), "rect": (5, 4), "slot": (5, 5), "hole_ring": (6, 6),
          "belt": (2, 2)}  # name: most and least values it takes
EPS = 1e-9


class BadScript(ValueError):
    """The text is not a drawing script this reader accepts."""


MAX_CUT_LINES = 60  # how far back to look for the last whole statement of a cut-off answer
FENCE = r"```(?:python|py)?[ \t]*\n"


def extract_code(content: str) -> str:
    """The code of a fenced block when there is one, else the whole answer. A block that was opened
    and never closed is an answer cut off at the length limit: its whole statements are kept."""
    content = content or ""
    blocks = re.findall(FENCE + r"(.*?)```", content, re.S)
    if blocks:
        return max(blocks, key=len)
    opened = re.search(FENCE, content)
    if not opened:
        return content
    lines = content[opened.end():][:MAX_CHARS].split("\n")
    for end in range(len(lines) - 1, max(len(lines) - MAX_CUT_LINES, 0), -1):  # the last line is never whole
        code = "\n".join(lines[:end])
        try:
            ast.parse(code)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        return code
    return content


def _number(v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise BadScript("not a number")
    if isinstance(v, float) and not math.isfinite(v) or abs(v) > MAX_NUMBER:
        raise BadScript("number out of range")
    return v


def _unit(a: Any, b: Any) -> tuple[float, float] | None:
    """The unit vector from a to b; None when they coincide."""
    d = math.dist(a, b)
    return None if d < EPS else ((b[0] - a[0]) / d, (b[1] - a[1]) / d)


def _angle(c: Any, p: Any) -> float:
    return math.degrees(math.atan2(p[1] - c[1], p[0] - c[0]))


def _side(c1: tuple, r1: float, c2: tuple, r2: float, q: float) -> tuple[tuple, tuple, tuple | None]:
    """The side joining two discs with signed radii: (touch point on the first, touch point on the
    second, centre of its arc or None for a straight line). Raises BadScript when no such side exists."""
    dx, dy = c2[0] - c1[0], c2[1] - c1[1]
    L = math.hypot(dx, dy)
    if L < EPS:
        raise BadScript("two discs have the same centre")
    if q == 0:  # the straight tangent: the touch points sit a signed radius to the right of travel
        k = (r1 - r2) / L
        if abs(k) >= 1 - 1e-9:
            raise BadScript("a straight side cannot join discs that lie inside one another")
        t = math.atan2(dy, dx) + math.asin(k)
        nr = (math.sin(t), -math.cos(t))
        return (c1[0] + r1 * nr[0], c1[1] + r1 * nr[1]), (c2[0] + r2 * nr[0], c2[1] + r2 * nr[1]), None
    a, b = abs(q - r1), abs(q - r2)  # the side's circle touches each disc: its centre is this far from theirs
    if a < EPS or b < EPS:
        raise BadScript("a side arc has the same radius as a disc it touches")
    x = (a * a - b * b + L * L) / (2 * L)
    h2 = a * a - x * x
    if h2 < -1e-9 * max(a * a, 1.0):
        raise BadScript("no arc of that radius touches both discs")
    h = math.sqrt(max(h2, 0.0)) * (1 if q > 0 else -1)  # to the left of travel for q > 0, to the right for q < 0
    ux, uy = dx / L, dy / L
    c = (c1[0] + ux * x - uy * h, c1[1] + uy * x + ux * h)
    p1 = (c1[0] + r1 * (c1[0] - c[0]) / (q - r1), c1[1] + r1 * (c1[1] - c[1]) / (q - r1))
    p2 = (c2[0] + r2 * (c2[0] - c[0]) / (q - r2), c2[1] + r2 * (c2[1] - c[1]) / (q - r2))
    return p1, p2, c


class _Walker:
    def __init__(self, overrides: dict[tuple[int, int], float] | None = None) -> None:
        self.over = overrides or {}  # (line, column) of a number in the text -> the value to use instead
        self.names: dict[str, Any] = {"pi": math.pi}
        self.drawing = Drawing()
        self.drawn: set[tuple] = set()  # a model stuck repeating itself draws the same thing again
        self.steps = 0

    def tick(self) -> None:
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise BadScript("the script runs too long")

    # ------------------------------------------------------------- statements
    def run(self, body: list[ast.stmt]) -> None:
        for s in body:
            self.tick()
            if isinstance(s, ast.Assign):
                value = self.value(s.value)
                for target in s.targets:
                    self.bind(target, value)
            elif isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name) and type(s.op) in BINARY:
                self.bind(s.target, self.arithmetic(s.op, self.value(s.target), self.value(s.value)))
            elif isinstance(s, ast.For) and not s.orelse:
                for item in self.sequence(self.value(s.iter)):
                    self.tick()
                    self.bind(s.target, item)
                    self.run(s.body)
            elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
                self.call(s.value)
            elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
                continue  # a docstring
            elif isinstance(s, ast.Import) and all(a.name == "math" and a.asname is None for a in s.names):
                continue  # models write it out of habit; nothing is imported
            else:
                raise BadScript(f"line {s.lineno}: {type(s).__name__} is not allowed")

    def bind(self, target: ast.expr, value: Any) -> None:
        if isinstance(target, ast.Name):
            if target.id.startswith("_") or target.id in FUNCTIONS:
                raise BadScript(f"the name {target.id[:30]!r} is reserved")
            self.names[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            items = self.sequence(value)
            if len(items) != len(target.elts):
                raise BadScript("wrong number of values to unpack")
            for t, v in zip(target.elts, items):
                self.bind(t, v)
        else:
            raise BadScript("only plain names can be assigned")

    # ------------------------------------------------------------- values
    def sequence(self, v: Any) -> list:
        if not isinstance(v, (list, tuple, range)):
            raise BadScript("not a list")
        if len(v) > MAX_ITEMS:
            raise BadScript("list too long")
        return list(v)

    def arithmetic(self, op: ast.operator, a: Any, b: Any) -> Any:
        a, b = _number(a), _number(b)  # numbers only: no repeating of lists or text
        if isinstance(op, ast.Pow) and abs(b) > 8:
            raise BadScript("power too large")
        try:
            out = BINARY[type(op)](a, b)
        except (ZeroDivisionError, OverflowError, ValueError) as e:
            raise BadScript(f"arithmetic: {e}") from None
        return _number(out)

    def value(self, e: ast.expr) -> Any:
        self.tick()
        if isinstance(e, ast.Constant):
            if self.over and (e.lineno, e.col_offset) in self.over:
                return float(self.over[e.lineno, e.col_offset])
            return _number(e.value)
        if isinstance(e, ast.Name):
            if e.id not in self.names:
                raise BadScript(f"unknown name {e.id[:30]!r}")
            return self.names[e.id]
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, (ast.USub, ast.UAdd)):
            v = _number(self.value(e.operand))
            return -v if isinstance(e.op, ast.USub) else v
        if isinstance(e, ast.BinOp) and type(e.op) in BINARY:
            return self.arithmetic(e.op, self.value(e.left), self.value(e.right))
        if isinstance(e, (ast.Tuple, ast.List)):
            if len(e.elts) > MAX_ITEMS:
                raise BadScript("list too long")
            return [self.value(x) for x in e.elts]
        if isinstance(e, ast.Subscript):  # points[i]: one item of a list this script made
            items = self.sequence(self.value(e.value))
            i = self.value(e.slice)
            if not isinstance(i, int) or not -len(items) <= i < len(items):
                raise BadScript("no such item in the list")
            return items[i]
        if self.is_math(e) and e.attr == "pi":
            return math.pi
        if isinstance(e, ast.Call):
            return self.call(e)
        raise BadScript(f"{type(e).__name__} is not allowed")

    @staticmethod
    def is_math(e: ast.expr) -> bool:
        return isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id == "math"

    # ------------------------------------------------------------- calls
    def call(self, e: ast.Call) -> Any:
        if e.keywords:
            raise BadScript("named arguments are not allowed")
        if isinstance(e.func, ast.Name):
            name = e.func.id
        elif self.is_math(e.func):
            name = e.func.attr
        else:
            raise BadScript("only the listed functions can be called")
        args = [self.value(a) for a in e.args]
        if name == "range":
            if not 1 <= len(args) <= 3 or not all(isinstance(a, int) for a in args) or (len(args) == 3 and not args[2]):
                raise BadScript("range takes whole numbers")
            r = range(*args)
            if len(r) > MAX_ITEMS:
                raise BadScript("range too long")
            return r
        if name == "len":
            if len(args) != 1:
                raise BadScript("len takes one list")
            return len(self.sequence(args[0]))
        if name in FUNCTIONS:
            try:
                return _number(FUNCTIONS[name](*[_number(a) for a in args]))
            except (TypeError, ValueError, OverflowError) as err:
                if isinstance(err, BadScript):
                    raise
                raise BadScript(f"{name}: {err}") from None
        if name in SHAPES:
            most, least = SHAPES[name]
            if not least <= len(args) <= most:
                raise BadScript(f"{name} takes {least}" + (f" to {most}" if most > least else "") + " values")
            getattr(self, name)(*args)
            return 0
        if name in ("line", "hidden_line", "circle", "arc"):
            self.draw(name, [float(_number(a)) for a in args])
            return 0
        raise BadScript(f"unknown function {name[:30]!r}")

    # ------------------------------------------------------------- shapes
    def num(self, v: Any, what: str) -> float:
        try:
            return float(_number(v))
        except BadScript:
            raise BadScript(f"{what} must be a number") from None

    def table(self, v: Any, width: int, what: str) -> list[list[float]]:
        rows = self.sequence(v)
        if not all(isinstance(r, list) and len(r) == width for r in rows):
            raise BadScript(f"{what} takes a list of {width} numbers each")
        return [[self.num(x, what) for x in r] for r in rows]

    def outline(self, pts: Any, closed: bool = True) -> None:
        rows = self.table(pts, 3, "outline")
        if len(rows) < (3 if closed else 2):
            raise BadScript("too few corners")
        if any(r[2] < 0 for r in rows):
            raise BadScript("a corner radius cannot be negative")
        n = len(rows)
        cut, arcs = [0.0] * n, {}  # distance along each side that a rounded corner takes
        for i in range(n):
            r = rows[i][2]
            if r <= 0 or not closed and i in (0, n - 1):
                continue
            c, p, q = rows[i][:2], rows[i - 1][:2], rows[(i + 1) % n][:2]
            u, v = _unit(c, p), _unit(c, q)
            if u is None or v is None:
                raise BadScript("two corners coincide")
            half = math.acos(max(-1.0, min(1.0, u[0] * v[0] + u[1] * v[1]))) / 2  # half the corner angle
            if half < 1e-6:
                raise BadScript("a corner folds back on itself")
            if math.pi / 2 - half < 1e-6:
                continue  # a straight run: nothing to round
            cut[i] = r / math.tan(half)
            b = (u[0] + v[0], u[1] + v[1])
            m = math.hypot(*b)
            centre = (c[0] + b[0] / m * r / math.sin(half), c[1] + b[1] / m * r / math.sin(half))
            t1 = (c[0] + u[0] * cut[i], c[1] + u[1] * cut[i])
            t2 = (c[0] + v[0] * cut[i], c[1] + v[1] * cut[i])
            left = (c[0] - p[0]) * (q[1] - c[1]) - (c[1] - p[1]) * (q[0] - c[0]) > 0
            arcs[i] = (centre, t1, t2) if left else (centre, t2, t1)
        ends = []  # where each side starts and stops, after the corners are rounded
        for i in range(n if closed else n - 1):
            a, b = rows[i][:2], rows[(i + 1) % n][:2]
            side = math.dist(a, b)
            if side < EPS:
                raise BadScript("two corners coincide")
            if cut[i] + cut[(i + 1) % n] > side + 1e-6 * max(side, 1.0):
                raise BadScript("a corner radius is too large for its sides")
            ends.append((a, b, cut[i], cut[(i + 1) % n]))
        for a, b, c0, c1 in ends:
            side = math.dist(a, b)
            if side > EPS:
                self.draw("line", [a[0] + (b[0] - a[0]) * c0 / side, a[1] + (b[1] - a[1]) * c0 / side,
                                   b[0] + (a[0] - b[0]) * c1 / side, b[1] + (a[1] - b[1]) * c1 / side])
        for i, (centre, start, stop) in arcs.items():
            r = rows[i][2]
            self.draw("arc", [*centre, r, _angle(centre, start), _angle(centre, stop)])

    def path(self, pts: Any) -> None:
        self.outline(pts, closed=False)

    def rect(self, x: Any, y: Any, w: Any, h: Any, r: Any = 0) -> None:
        x, y, w, h, r = (self.num(v, "rect") for v in (x, y, w, h, r))
        if w <= 0 or h <= 0:
            raise BadScript("rect needs a positive width and height")
        self.outline([[x, y, r], [x + w, y, r], [x + w, y + h, r], [x, y + h, r]])

    def slot(self, x1: Any, y1: Any, x2: Any, y2: Any, r: Any) -> None:
        x1, y1, x2, y2, r = (self.num(v, "slot") for v in (x1, y1, x2, y2, r))
        d = _unit((x1, y1), (x2, y2))
        if d is None or r <= 0:
            raise BadScript("slot needs two different end centres and a positive radius")
        nx, ny = -d[1], d[0]
        self.draw("line", [x1 + nx * r, y1 + ny * r, x2 + nx * r, y2 + ny * r])
        self.draw("line", [x2 - nx * r, y2 - ny * r, x1 - nx * r, y1 - ny * r])
        a = math.degrees(math.atan2(d[1], d[0]))
        self.draw("arc", [x2, y2, r, a - 90, a + 90])
        self.draw("arc", [x1, y1, r, a + 90, a + 270])

    def hole_ring(self, cx: Any, cy: Any, pitch_r: Any, n: Any, start_deg: Any, r: Any) -> None:
        cx, cy, pitch_r, start, r = (self.num(v, "hole_ring") for v in (cx, cy, pitch_r, start_deg, r))
        if not isinstance(n, int) or not 1 <= n <= MAX_ITEMS or pitch_r < 0 or r <= 0:
            raise BadScript("hole_ring needs a whole number of holes, a pitch radius and a positive hole radius")
        for i in range(n):
            a = math.radians(start + 360.0 * i / n)
            self.draw("circle", [cx + pitch_r * math.cos(a), cy + pitch_r * math.sin(a), r])

    def belt(self, discs: Any, sides: Any) -> None:
        """A closed outline that is tangent-continuous round the discs in order. A disc's signed radius
        gives the way the path goes round it (positive: counter-clockwise); a side's value is 0 for a
        straight tangent, or the signed radius of the arc between the two discs."""
        d = self.table(discs, 3, "belt")
        q = [self.num(v, "belt") for v in self.sequence(sides)]
        n = len(d)
        if n < 2 or len(q) != n:
            raise BadScript("belt takes at least two discs and one side value for each")
        centres = [(x, y) for x, y, _ in d]
        radii = [r for _, _, r in d]
        goes = []  # per side: (point on its first disc, point on its last disc, arc centre or None)
        for i in range(n):
            j = (i + 1) % n
            goes.append(_side(centres[i], radii[i], centres[j], radii[j], q[i]))
        for i, (a, b, centre) in enumerate(goes):
            if centre is None:
                self.draw("line", [*a, *b])
            elif q[i] > 0:
                self.draw("arc", [*centre, q[i], _angle(centre, a), _angle(centre, b)])
            else:
                self.draw("arc", [*centre, -q[i], _angle(centre, b), _angle(centre, a)])
        for i in range(n):
            r, c, came, left = radii[i], centres[i], goes[i - 1][1], goes[i][0]
            if r == 0 or math.dist(came, left) < 1e-7:
                continue
            if r > 0:
                self.draw("arc", [*c, r, _angle(c, came), _angle(c, left)])
            else:
                self.draw("arc", [*c, -r, _angle(c, left), _angle(c, came)])

    def draw(self, name: str, a: list[float]) -> None:
        if any(abs(v) > MAX_COORD for v in a):
            raise BadScript("coordinate out of range")
        key = (name, *(round(v, 3) for v in a))
        if name in ("line", "hidden_line") and len(a) == 4:  # either direction is the same line
            key = (name, *sorted([key[1:3], key[3:5]]))
        if key in self.drawn:
            return
        self.drawn.add(key)
        if len(self.drawing.entities) >= MAX_ENTITIES:
            raise BadScript("too many entities")
        if name in ("line", "hidden_line"):
            if len(a) != 4:
                raise BadScript(f"{name} takes x1, y1, x2, y2")
            if math.dist(a[:2], a[2:]) < 1e-6:
                return
            ent: Any = Line((a[0], a[1]), (a[2], a[3]), "OUTLINE" if name == "line" else "HIDDEN")
        elif name == "circle":
            if len(a) != 3 or a[2] <= 0:
                raise BadScript("circle takes cx, cy and a positive radius")
            ent = Circle((a[0], a[1]), a[2], "OUTLINE")
        else:
            if len(a) != 5 or a[2] <= 0:
                raise BadScript("arc takes cx, cy, a positive radius, start and end angle")
            ent = Arc((a[0], a[1]), a[2], a[3] % 360, a[4] % 360, "OUTLINE")
        self.drawing.entities.append((f"E{len(self.drawing.entities)}", ent))


def read_script(content: str, overrides: dict[tuple[int, int], float] | None = None) -> Drawing:
    """The drawing a script describes (millimetres, y up). Raises BadScript for anything else.
    `overrides`: numbers to use in place of the ones typed at (line, column), see `Script.literals`."""
    return Script(content).run(overrides)


class Script:
    """A script parsed once, so that it can be drawn again with other numbers."""

    def __init__(self, content: str) -> None:
        code = extract_code(content)
        if len(code) > MAX_CHARS:
            raise BadScript("the script is too long")
        try:
            self.tree = ast.parse(code)  # builds the tree only; nothing runs
        except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
            raise BadScript(f"cannot read the script: {type(e).__name__}") from None
        self._literals: list[Literal] | None = None

    def run(self, overrides: dict[tuple[int, int], float] | None = None) -> Drawing:
        try:
            walker = _Walker(overrides)
            walker.run(self.tree.body)
        except BadScript:
            raise
        except (ValueError, RecursionError, MemoryError) as e:
            raise BadScript(f"cannot read the script: {type(e).__name__}") from None
        if not any(e.layer == "OUTLINE" for _, e in walker.drawing.entities):
            raise BadScript("the script draws no part edge")
        return walker.drawing

    @property
    def literals(self) -> list[Literal]:
        if self._literals is None:
            self._literals = _find_literals(self.tree)
        return self._literals


# ------------------------------------------------------------- the numbers a fit may change
@dataclass(frozen=True)
class Literal:
    """A number typed in the script that a fit may change."""
    line: int
    col: int
    value: float  # as typed (a minus sign in front is not part of it)
    role: str  # "x", "y", "r" (radius or a corner radius), "len" or "" (typed into a variable, say)
    group: int  # numbers of one group have the same value and role in drawing calls: they move together
    name: str  # the variable it is assigned to, or the call and place it is typed in


ROLES = {"line": "xyxy", "hidden_line": "xyxy", "circle": "xyr", "arc": "xyr--", "rect": "xyxyr",
         "slot": "xyxyr", "hole_ring": "xyr--r"}  # "-": not adjustable (an angle or a count)
ROW_ARGS = {"outline": (0,), "path": (0,), "belt": (0,)}  # arguments that are lists of x, y, r
FACTOR_OPS = (ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
FROZEN_CALLS = {"sin", "cos", "tan", "asin", "acos", "atan", "atan2", "radians", "degrees", "range", "len"}
KEEP = (25.4, 2.54)  # unit conversions are not drawing sizes


def _names(e: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(e) if isinstance(n, ast.Name)}


def _call_name(e: ast.Call) -> str:
    if isinstance(e.func, ast.Name):
        return e.func.id
    return e.func.attr if isinstance(e.func, ast.Attribute) else ""


def _frozen_names(tree: ast.AST) -> set[str]:
    """Variables that hold a count, an angle or a divisor: changing them would break the script."""
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            name = _call_name(n)
            slots = n.args if name in FROZEN_CALLS else [n.args[i] for i in (3, 4) if name == "arc" and len(n.args) > i]
            if name == "hole_ring":
                slots = [n.args[i] for i in (3, 4) if len(n.args) > i]
            for a in slots:
                out |= _names(a)
        elif isinstance(n, ast.Subscript):
            out |= _names(n.slice)
        elif isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            out |= _names(n.right)
        elif isinstance(n, ast.For):
            out |= _names(n.iter) if isinstance(n.iter, ast.Call) and _call_name(n.iter) == "range" else set()
    assigns = [(t.id, _names(a.value)) for a in ast.walk(tree) if isinstance(a, ast.Assign)
               for t in a.targets if isinstance(t, ast.Name)]
    grown = True
    while grown:
        grown = False
        for target, used in assigns:
            if target in out and not used <= out:
                out |= used
                grown = True
    return out


def _find_literals(tree: ast.AST) -> list[Literal]:
    frozen = _frozen_names(tree)
    found: list[tuple[ast.Constant, str, bool, str]] = []  # node, role, typed straight into a call, name

    def number(e: ast.expr) -> bool:
        return (isinstance(e, ast.Constant) and isinstance(e.value, (int, float)) and not isinstance(e.value, bool)
                and e.value != 0 and float(e.value) not in KEEP)

    def visit(e: ast.expr, role: str, direct: bool, name: str) -> None:
        if number(e):
            found.append((e, role, direct and role in "xyr", name))  # type: ignore[arg-type]
        elif isinstance(e, ast.UnaryOp):
            visit(e.operand, role, direct, name)
        elif isinstance(e, ast.BinOp):
            if isinstance(e.op, FACTOR_OPS):  # a constant factor stays; what it multiplies may move
                for side in (e.left, e.right):
                    if not isinstance(side, ast.Constant):
                        visit(side, "", False, name)
            else:
                visit(e.left, "", False, name)
                visit(e.right, "", False, name)
        elif isinstance(e, ast.Call):
            call(e)
        elif isinstance(e, (ast.List, ast.Tuple)):
            rows = all(isinstance(x, (ast.List, ast.Tuple)) and len(x.elts) in (2, 3) for x in e.elts) and e.elts
            for x in e.elts:
                if rows:
                    for k, v in enumerate(x.elts):  # type: ignore[union-attr]
                        visit(v, "xyr"[k], True, name or "point")
                else:
                    visit(x, "", False, name)
        elif isinstance(e, ast.Subscript):
            visit(e.value, "", False, name)

    def call(e: ast.Call) -> None:
        name = _call_name(e)
        if name in FROZEN_CALLS:
            return
        roles = ROLES.get(name)
        for i, a in enumerate(e.args):
            if roles is not None and i < len(roles):
                if roles[i] != "-":
                    visit(a, roles[i], True, f"{name} argument {i + 1}")
            elif name in ROW_ARGS and i in ROW_ARGS[name]:
                visit(a, "", False, name)
            elif name == "belt" and i == 1 and isinstance(a, (ast.List, ast.Tuple)):
                for x in a.elts:
                    visit(x, "r", True, "belt side")
            else:
                visit(a, "", False, name)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if not any(n in frozen for n in names):
                visit(node.value, "", False, names[0] if names else "")
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            if node.target.id not in frozen and not isinstance(node.op, FACTOR_OPS):
                visit(node.value, "", False, node.target.id)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call(node.value)
        elif isinstance(node, ast.For) and not (isinstance(node.iter, ast.Call) and _call_name(node.iter) == "range"):
            visit(node.iter, "", False, "loop")
    seen: set[tuple[int, int]] = set()
    out: list[Literal] = []
    groups: dict[tuple, int] = {}
    for node, role, direct, name in sorted(found, key=lambda f: (f[0].lineno, f[0].col_offset)):
        pos = (node.lineno, node.col_offset)
        if pos in seen:  # a call inside an assignment is met twice
            continue
        seen.add(pos)
        value = float(node.value)  # type: ignore[arg-type]
        key = (role, round(value, 6)) if direct else ("single", *pos)
        group = groups.setdefault(key, len(groups))
        out.append(Literal(node.lineno, node.col_offset, value, role if direct else "", group, name))
    return out


def literals(content: str) -> list[Literal]:
    """The numbers in a script that a fit may change (not 0, counts, angles, factors like the 2 in `/ 2`)."""
    return Script(content).literals
