"""Visual region reader interface and shared validation."""

from __future__ import annotations

import re
from typing import Literal, Protocol

Task = Literal["formula", "chart", "table"]
Reading = str | list[list[str]]


class RegionReader(Protocol):
    """Read a crop as LaTeX or a rectangular table."""

    def recognize(self, data: bytes, task: Task) -> Reading: ...


def _cells(reading: Reading) -> list[list[str]]:
    if isinstance(reading, str):
        # Existing custom readers can still supply their OTSL cells.
        rows = []
        for line in reading.split("<nl>"):
            cells = [v.strip() for v in re.split(r"<(?:fcel|ecel|lcel|ucel|xcel|ched|rhed|srow)>", line)[1:]]
            if cells:
                rows.append(cells)
    else:
        rows = reading
    if not rows or not all(isinstance(row, list) and all(isinstance(cell, str) for cell in row) for row in rows):
        return []
    return rows if all(len(row) == len(rows[0]) for row in rows) else []


def _latex(reading: object) -> str:
    if not isinstance(reading, str):
        return ""
    value = reading.strip()
    if value.count("{") != value.count("}") or value.count(r"\left") != value.count(r"\right"):
        return ""
    return value
