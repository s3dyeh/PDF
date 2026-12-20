"""Reconstruct sideways grids using positioned glyphs and verified local OCR."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pymupdf

from . import defaults
from .arabic import decode_arabic_ctc
from .tables import _YEAR

# Extraction tolerances and evidence requirements.
_MIN_SIDEWAYS_BODY_COLUMNS = 3
_MIN_SIDEWAYS_BODY_ROWS = 2
_MIN_SIDEWAYS_HEADER_COLUMNS = 2
_BILINGUAL_SIDEWAYS_HEADING_LINES = 2
_MAX_SIDEWAYS_HEADER_ROWS = 5


_MIN_ROTATED_GLYPHS = 12
_MIN_ROTATED_SHARE = 0.6
_MAX_ROTATED_GLYPHS = 30000
_ROW_HEIGHT_TOLERANCE = 0.43
_MIN_CELL_GAP = 0.85
_ALIGNMENT_RATIO = 0.55
_MAX_ROTATED_CELLS = 512

if TYPE_CHECKING:
    from .ocr import ArabicOCR


@dataclass
class _Cell:
    box: pymupdf.Rect
    text: str

    @property
    def x(self) -> float:
        return (self.box.x0 + self.box.x1) / 2


def _rows(page: pymupdf.Page) -> tuple[int, list[list[_Cell]]]:
    # Use the actual direction of the ink, independent of the page rotation flag.
    spans = [s for s in page.get_texttrace() if s["type"] in (0, 1) and s["opacity"] > 0]
    down = sum(len(s["chars"]) for s in spans if s["dir"][1] > defaults.AXIS_ALIGNMENT)
    up = sum(len(s["chars"]) for s in spans if s["dir"][1] < -defaults.AXIS_ALIGNMENT)
    if max(down, up) < max(_MIN_ROTATED_GLYPHS, sum(len(s["chars"]) for s in spans) * _MIN_ROTATED_SHARE):
        return 0, []
    angle = defaults.PDF_ROTATION_THREE_QUARTER_TURN if down > up else defaults.PDF_ROTATION_QUARTER_TURN
    transform = pymupdf.Matrix(angle)
    glyphs = []
    for span in spans:
        if abs(span["dir"][1]) < defaults.AXIS_ALIGNMENT or (span["dir"][1] > 0) != (angle == defaults.PDF_ROTATION_THREE_QUARTER_TURN):
            continue
        for cp, _, _, box in span["chars"]:
            rect = pymupdf.Rect(box) * transform
            if not rect.is_empty and rect.height > 0 and not rect.is_infinite:
                glyphs.append((rect, chr(cp)))
    if not glyphs or len(glyphs) > _MAX_ROTATED_GLYPHS:
        return 0, []
    height = statistics.median(box.height for box, _ in glyphs)
    bands = []
    for rect, char in sorted(glyphs, key=lambda g: g[0].y0 + g[0].y1):
        y = (rect.y0 + rect.y1) / 2
        if not bands or y - bands[-1][0] > height * _ROW_HEIGHT_TOLERANCE:
            bands.append((y, []))
        bands[-1][1].append((rect, char))
    rows = []
    for _, band in bands:
        row = []
        for rect, char in sorted(band, key=lambda g: g[0].x0):
            if not row or rect.x0 - row[-1].box.x1 > height * _MIN_CELL_GAP:
                row.append(_Cell(rect, char))
            else:
                row[-1].box |= rect
                row[-1].text += char
        if cells := ([c for c in row if c.text.strip()]):
            rows.append(cells)
    return angle, rows


def _body(rows: list[list[_Cell]]) -> tuple[int, int] | None:
    """Find a unique run of aligned rows with identical column counts."""
    runs = []
    start = 0
    for i, row in enumerate(rows):
        if i:
            prev = rows[i - 1]
            if (
                len(row) != len(prev)
                or row[0].box.y0 - prev[0].box.y0 > 3 * prev[0].box.height
                or not all(max(a.box.x0, b.box.x0) < min(a.box.x1, b.box.x1) for a, b in zip(row, prev, strict=True))
            ):
                start = i
        if len(row) >= _MIN_SIDEWAYS_BODY_COLUMNS and i - start >= _MIN_SIDEWAYS_BODY_ROWS:
            if runs and runs[-1][0] == start:
                runs[-1] = (start, i + 1)
            else:
                runs.append((start, i + 1))
    return runs[0] if len(runs) == 1 else None


def _headers(rows: list[list[_Cell]], centers: list[float]) -> tuple[list[list[str]], list[list[str]]] | None:
    width = len(centers)
    labels = [""] * width
    groups = [""] * width
    paths = [[] for _ in centers]
    for row in rows:
        if len(row) > 1 and all(_YEAR.fullmatch(cell.text) for cell in row):
            for cell in row:
                pairs = [
                    i
                    for i in range(width - 1)
                    if abs((centers[i] + centers[i + 1]) / 2 - cell.x) < cell.box.height * _ALIGNMENT_RATIO
                ]
                if len(pairs) != 1:
                    return None
                col = pairs[0]
                if paths[col] or paths[col + 1]:
                    return None
                groups[col] = cell.text
                paths[col].append(cell.text)
                paths[col + 1].append(cell.text)
        else:
            seen = set()
            for cell in row:
                col = min(range(width), key=lambda i: abs(centers[i] - cell.x))
                if col in seen:
                    return None
                seen.add(col)
                labels[col] = (labels[col] + "\n" + cell.text).strip()
    if not all(labels):
        return None
    for path, label in zip(paths, labels, strict=True):
        path.append(label)
    return ([groups, labels] if any(groups) else [labels]), paths


def read_sideways(page: pymupdf.Page, reader: ArabicOCR | None) -> list[dict[str, Any]] | None:
    """Return None for ordinary layouts and an empty list for an unverified grid."""
    from .extract import _unit

    if page.rotation:
        return None
    angle, rows = _rows(page)
    body = _body(rows)
    if body is None:
        return None
    start, end = body
    header = start
    while header and len(rows[header - 1]) >= _MIN_SIDEWAYS_HEADER_COLUMNS and start - header < _MAX_SIDEWAYS_HEADER_ROWS:
        header -= 1
    # A single complete grid may have a header row as wide as its data.
    if header == start:
        start += 1
    if end - start < _MIN_SIDEWAYS_BODY_ROWS or any(len(row) > 1 for row in rows[:header] + rows[end:]):
        return None
    inverse = ~pymupdf.Matrix(angle)
    used_ocr = False
    if sum(len(row) for row in rows) > _MAX_ROTATED_CELLS:
        return []
    for row in rows:
        for cell in row:
            if "\ufffd" in cell.text:
                if reader is None:
                    return []
                cell.text = reader.read_cell(page, cell.box * inverse, angle)
                if not cell.text:
                    return []
                used_ocr = True
            else:
                cell.text = decode_arabic_ctc(cell.text.strip())
    centers = [statistics.median(c.x for c in col) for col in zip(*rows[start:end], strict=True)]
    headers = _headers(rows[header:start], centers)
    if headers is None:
        return []
    heading, paths = headers
    matrix = heading + [[c.text for c in row] for row in rows[start:end]]
    number = page.number + 1
    method = "s3dyeh-sideways-ocr" if used_ocr else "s3dyeh-sideways"
    bounds = pymupdf.Rect()
    for row in rows[header:end]:
        for cell in row:
            bounds |= cell.box * inverse
    table = _unit(
        f"pdf-table-{number - 1}-0",
        f"page:{number}:table:0",
        "\n".join(" | ".join(row) for row in matrix),
        extraction_method=method,
        page=number,
        bounds=list(bounds),
        cells=matrix,
        header_row_count=len(heading),
        column_header_paths=paths,
    )
    if len(heading) == _BILINGUAL_SIDEWAYS_HEADING_LINES:
        table["locatorJson"]["cellSpans"] = [[0, col, 1, 2] for col, year in enumerate(heading[0]) if year]
    units = []
    for i, row in enumerate(rows):
        if i == header:
            units.append(table)
        if i < header or i >= end:
            units.append(
                _unit(
                    f"pdf-sideways-{number}-{i}",
                    f"page:{number}:sideways:{i}",
                    row[0].text,
                    extraction_method=method,
                    page=number,
                    bounds=list(row[0].box * inverse),
                )
            )
    return units


def insert_sideways(units: list[dict], group: list[dict]) -> list[dict]:
    """Keep the turned section together between the regular page header and footer."""
    if not group:
        return units
    top = min(unit["locatorJson"]["bbox"][1] for unit in group)
    rest = [u for u in units if ":sideways-part:" not in u["locator"]]
    index = next((i for i, u in enumerate(rest) if u["locatorJson"].get("bbox", [0, 0])[1] >= top), len(rest))
    return rest[:index] + group + rest[index:]
