"""Cross-check printed observations against vector fill proportions and legend colors."""

from __future__ import annotations

import re
from typing import Any

import pymupdf

from .statistical_checks import literal_number
from .statistical_panels import marks

Record = dict[str, Any]
Rect = pymupdf.Rect


def _area(items: list[tuple]) -> float:
    # Integrate x dy - y dx along a closed contour. Cubic Beziers
    # contribute a degree-five polynomial, exactly integrated at three nodes.
    total = 0.0
    last = None
    for cmd, *points in items:
        if cmd not in {"l", "c"} or last is not None and abs(pymupdf.Point(points[0]) - last) > 0.1:
            return 0
        last = pymupdf.Point(points[-1])
        if cmd == "l":
            (x, y), (u, v) = points
            total += x * v - y * u
            continue
        for t, weight in ((0.5, 4 / 9), (0.5 - 0.5 * (0.6**0.5), 5 / 18), (0.5 + 0.5 * (0.6**0.5), 5 / 18)):
            u = 1 - t
            b = (u**3, 3 * t * u**2, 3 * t * t * u, t**3)
            db = (-3 * u * u, 3 * u * u - 6 * t * u, 6 * t * u - 3 * t * t, 3 * t * t)
            x, y, dx, dy = (sum(w * p[j] for w, p in zip(coef, points)) for coef in (b, db) for j in (0, 1))
            total += weight * (x * dy - y * dx)
    if last is None or abs(last - pymupdf.Point(items[0][1])) > 0.1:
        return 0
    return abs(total) / 2


def reconcile_unplaced(native: pymupdf.Page, panel: Record, bounds: Rect) -> Record:
    """Add only a unique bijection corroborated by the already verified rows."""
    rows = panel["rows"]
    if (
        len(rows) < 3
        or len(panel["headers"]) != 3
        or not all(r[2].endswith("%") and literal_number(r[1]) is not None for r in rows)
    ):
        return panel
    ss = [m for m in marks(native) if bounds.contains((m.x, m.y))]
    points = [
        s
        for s in ss
        if s.number is not None and "%" not in s.text and s.number > 0 and not re.fullmatch(r"(?:19|20)\d\d", s.text)
    ]
    if not len(rows) < len(points) <= 32 or len({v.number for v in points}) != len(points):
        return panel
    percents = [s for s in ss if s.text.endswith("%") and s.number is not None]
    if len(percents) != len(points):
        return panel
    keys = {}
    shapes = {}
    for d in native.get_cdrawings():
        rect = Rect(d["rect"])
        if not d.get("fill") or not bounds.contains(rect) or not d["items"]:
            continue
        color = tuple(d["fill"])
        if 2 < rect.height < 10 and 0.75 < rect.width / rect.height < 1.3:
            labels = [
                s
                for s in ss
                if 0 <= s.box[0] - rect.x1 < 10 and abs(s.y - rect.y1) < s.size * 0.65 and re.search("[A-Za-z]", s.text)
            ]
            if len(labels) == 1:
                keys.setdefault(color, []).append(labels[0].text)
        elif rect.height > 10 and rect.width > 10 and len(d["items"]) < 150:
            if area := _area(d["items"]):
                shapes.setdefault(color, []).append(area)
    colors = keys.keys() & shapes.keys()
    if len(colors) != len(points) or any(len(keys[c]) != 1 or len(shapes[c]) != 1 for c in colors):
        return panel
    scale = sum(shapes[c][0] for c in colors) / sum(float(v.number) for v in points)
    seen = set()
    linked = {}
    for c in colors:
        candidates = [v for v in points if abs(shapes[c][0] / scale / float(v.number) - 1) < 0.01]
        if len(candidates) != 1:
            return panel
        a = candidates[0]
        nearby = [v for v in percents if abs(v.x - a.x) < a.size and abs(v.y - a.y) < 2 * a.size]
        if len(nearby) != 1 or nearby[0] in seen:
            return panel
        seen.add(nearby[0])
        label = re.sub(r"(?<=[ء-ي])(?=[A-Za-z])", " / ", keys[c][0])
        linked[a.number] = [label, a.text, nearby[0].text]
    if len(linked) != len(points):
        return panel
    for label, value, percent in rows:
        match = linked.pop(literal_number(value), None)
        if not match or percent != match[2] or not set(label.lower().split()) & (set(match[0].lower().split()) - {"/"}):
            return panel
    return {**panel, "rows": [*rows, *sorted(linked.values())], "vector_links": list(linked.values())}
