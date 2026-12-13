"""2D primitives in millimetres (DXF convention: y up, angles in degrees, arcs counter-clockwise).

LINE, ARC and CIRCLE are the only primitives sketch2cad writes. POLYLINE exists only to hold
ground-truth curves (splines, ellipses) that a prediction has to approximate.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

DEFAULT_LAYER = "PART"


@dataclass(frozen=True)
class Line:
    start: tuple[float, float]
    end: tuple[float, float]
    layer: str = DEFAULT_LAYER

    @property
    def length(self) -> float:
        return math.dist(self.start, self.end)


@dataclass(frozen=True)
class Circle:
    center: tuple[float, float]
    radius: float
    layer: str = DEFAULT_LAYER


@dataclass(frozen=True)
class Arc:
    center: tuple[float, float]
    radius: float
    start_angle: float  # degrees, counter-clockwise from +x
    end_angle: float
    layer: str = DEFAULT_LAYER

    @property
    def sweep(self) -> float:
        """Counter-clockwise sweep in degrees, in (0, 360]."""
        s = (self.end_angle - self.start_angle) % 360.0
        return 360.0 if s == 0.0 else s

    def point_at(self, angle_deg: float) -> tuple[float, float]:
        a = math.radians(angle_deg)
        return (self.center[0] + self.radius * math.cos(a), self.center[1] + self.radius * math.sin(a))

    @property
    def start_point(self) -> tuple[float, float]:
        return self.point_at(self.start_angle)

    @property
    def end_point(self) -> tuple[float, float]:
        return self.point_at(self.end_angle)


@dataclass(frozen=True)
class Polyline:
    points: tuple[tuple[float, float], ...]
    closed: bool = False
    layer: str = DEFAULT_LAYER


Entity = Line | Circle | Arc | Polyline
PRIMITIVES = (Line, Arc, Circle)


# ---------------------------------------------------------------- sampling


def sample_points(entity: Entity, step: float) -> np.ndarray:
    """Points along the entity, spaced at most `step` mm apart (endpoints included)."""
    if step <= 0:
        raise ValueError("step must be positive")
    if isinstance(entity, Line):
        n = max(1, math.ceil(entity.length / step))
        t = np.linspace(0.0, 1.0, n + 1)[:, None]
        return (1 - t) * np.asarray(entity.start) + t * np.asarray(entity.end)
    if isinstance(entity, (Arc, Circle)):
        sweep = entity.sweep if isinstance(entity, Arc) else 360.0
        start = entity.start_angle if isinstance(entity, Arc) else 0.0
        arc_len = math.radians(sweep) * entity.radius
        n = max(2, math.ceil(arc_len / step))
        a = np.radians(start + np.linspace(0.0, sweep, n + 1))
        c = np.asarray(entity.center)
        return c + entity.radius * np.stack([np.cos(a), np.sin(a)], axis=1)
    if isinstance(entity, Polyline):
        pts = list(entity.points) + ([entity.points[0]] if entity.closed else [])
        if len(pts) == 1:
            return np.asarray(pts, dtype=float)
        parts = [sample_points(Line(a, b), step)[:-1] for a, b in itertools.pairwise(pts)]
        parts.append(np.asarray([pts[-1]], dtype=float))
        return np.concatenate(parts, axis=0)
    raise TypeError(f"unsupported entity: {type(entity).__name__}")


def bounds(entities: list[Entity], step: float = 0.5) -> tuple[float, float, float, float]:
    """(min_x, min_y, max_x, max_y) over all entities."""
    if not entities:
        raise ValueError("no entities")
    pts = np.concatenate([sample_points(e, step) for e in entities], axis=0)
    (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


# ---------------------------------------------------------------- (de)serialisation


def _pt(p: Any) -> tuple[float, float]:
    return (float(p[0]), float(p[1]))


def to_dict(entity: Entity) -> dict[str, Any]:
    if isinstance(entity, Line):
        return {"type": "line", "layer": entity.layer, "start": list(entity.start), "end": list(entity.end)}
    if isinstance(entity, Circle):
        return {"type": "circle", "layer": entity.layer, "center": list(entity.center), "radius": entity.radius}
    if isinstance(entity, Arc):
        return {
            "type": "arc", "layer": entity.layer, "center": list(entity.center), "radius": entity.radius,
            "start_angle": entity.start_angle, "end_angle": entity.end_angle,
        }
    if isinstance(entity, Polyline):
        return {"type": "polyline", "layer": entity.layer, "points": [list(p) for p in entity.points],
                "closed": entity.closed}
    raise TypeError(f"unsupported entity: {type(entity).__name__}")


def from_dict(d: dict[str, Any]) -> Entity:
    layer = d.get("layer", DEFAULT_LAYER)
    kind = d["type"]
    if kind == "line":
        return Line(_pt(d["start"]), _pt(d["end"]), layer)
    if kind == "circle":
        return Circle(_pt(d["center"]), float(d["radius"]), layer)
    if kind == "arc":
        return Arc(_pt(d["center"]), float(d["radius"]), float(d["start_angle"]),
                   float(d["end_angle"]), layer)
    if kind == "polyline":
        return Polyline(tuple(_pt(p) for p in d["points"]), bool(d.get("closed", False)), layer)
    raise ValueError(f"unknown entity type: {kind!r}")


@dataclass
class ReadReport:
    """What a DXF reader kept, converted or skipped (so nothing disappears silently)."""

    kept: dict[str, int] = field(default_factory=dict)
    converted: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)

    @staticmethod
    def _bump(d: dict[str, int], key: str) -> None:
        d[key] = d.get(key, 0) + 1
