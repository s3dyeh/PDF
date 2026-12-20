"""Local Table Transformer structure recovery backed by native PDF evidence."""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
import pymupdf
from PIL import Image as Raster

from .defaults import BYTE_MAX
from .printed_text import Ink, physical_lines, read_cell
from .runtime import TABLE_STRUCTURE_FILES, inference_sessions, load_pdf_runtime
from .statistical_checks import literal_number, year
from .table_color import inspect_colors, page_fills
from .table_geometry import (
    COLUMN_CLASS,
    COLUMN_HEADER_CLASS,
    PROJECTED_ROW_HEADER_CLASS,
    ROW_CLASS,
    SPANNING_CELL_CLASS,
    Detection,
    disjoint_spans,
    refined_detections,
    suppress_duplicates,
)

# Extraction tolerances and evidence requirements.
_MIN_COMPACT_GRID_COLUMNS = 2
_MIN_NATIVE_GRID_HORIZONTAL_RULES = 2
_MIN_NATIVE_GRID_VERTICAL_RULES = 2
_MIN_NATIVE_GRID_COLUMNS = 2
_MIN_NATIVE_GRID_ROWS = 2
_MIN_NON_NOTE_REGION_NUMBERS = 2
_MIN_NATIVE_REGION_ROW_RUN = 2
_MIN_RECOVERED_GRID_COLUMNS = 2
_MIN_PRINTED_YEAR_HEADERS = 2
_MIN_NEW_NUMERIC_TOKEN_COUNT = 2
_MIN_SOURCE_REPAIR_ADDED_BODY_SLOTS = 2
_MAX_SOURCE_REPAIR_ABSOLUTE_TOKEN_LOSS = 3
_PARALLEL_RULE_EDGE_TOLERANCE_POINTS = 2
_MIN_VERIFIED_NUMERIC_POSITIONS = 3
_MIN_ADJACENT_BODY_ROWS = 3
_MIN_ADJACENT_BODY_NUMERALS = 3
_MIN_TABLE_CROP_DIMENSION_POINTS = 10
_MIN_PROPOSAL_WORD_COUNT = 6
_MAX_ADJACENT_PANEL_GAP_POINTS = 30
_MIN_PROPOSAL_NUMERIC_TOKENS = 6
_AREA_EPSILON = 1e-9
_MIN_TOKEN_BASELINE_TOLERANCE_POINTS = 0.4
_TOKEN_BASELINE_HEIGHT_RATIO = 0.18
_SIGNED_TOKEN_JOIN_HEIGHT_RATIO = 0.28
_TOKEN_JOIN_HEIGHT_RATIO = 0.12
_MIN_TOKEN_JOIN_GAP_POINTS = 0.25
_MAX_TOKEN_BASELINE_SPREAD_RATIO = 0.45
_MIN_YEAR_HEADER_COLUMNS = 3
_MIN_YEAR_HEADER_YEAR = 1900
_MAX_YEAR_HEADER_YEAR = 2100
_MIN_WORD_BASELINE_TOLERANCE_POINTS = 0.3
_WORD_BASELINE_HEIGHT_RATIO = 0.24
_THOUSANDS_GROUP_MAX_GAP_RATIO = 0.38
_DARK_RULE_MAX_COLOR_COMPONENT = 0.6
_MAX_RULE_THICKNESS_POINTS = 1.5
_MIN_RULE_LENGTH_POINTS = 3
_RULE_AXIS_TOLERANCE_POINTS = 0.7
_MIN_NATIVE_REGION_WORDS = 8
_STUB_RULE_MIN_COVERAGE = 0.8
_MAX_STUB_EXTENSION_RATIO = 0.5
_MIN_RECOVERED_BODY_CELLS = 4
_MIN_MODEL_CROP_PADDING_POINTS = 2.0
_MODEL_CROP_PADDING_RATIO = 0.012
_MAX_MODEL_RASTER_SCALE = 2.5
_TARGET_MODEL_RASTER_EDGE_PIXELS = 1000
_MIN_LAYOUT_TABLE_SCORE = 0.8
_PROPOSAL_MIN_IOU = 0.55
_PROPOSAL_MIN_CONTAINMENT = 0.9
_MIN_PROPOSAL_AREA_EXPANSION_RATIO = 1.5
_HEADER_ALIGNMENT_WIDTH_RATIO = 0.025
_MIN_HEADER_TOP_MARGIN_POINTS = 3
_HEADER_TOP_MARGIN_RATIO = 0.01
_MIN_GRID_REPAIR_IOU = 0.85
_MIN_VERIFIED_REPAIRED_POSITION_RATIO = 0.65
_MIN_FUZZY_LABEL_CHARACTERS = 12
_MIN_LABEL_FRAGMENT_MATCH_RATIO = 0.85
_MIN_LABEL_SIMILARITY = 0.85
_MIN_EXISTING_TABLE_CONTAINMENT = 0.7
_MAX_CONFLICTING_EVIDENCE_IOU = 0.12
_MIN_SOURCE_REPAIR_BODY_SLOTS = 6
_MIN_SOURCE_REPAIR_VERIFIED_RATIO = 0.85
_MIN_OLD_SOURCE_TOKEN_SUPPORT = 0.8
_MAX_REDUCED_GRID_WIDTH_RATIO = 0.75
_MAX_SUPPORTED_OLD_TOKEN_LOSS_RATIO = 0.01
_MAX_SOURCE_REPAIR_TOKEN_LOSS_RATIO = 0.10
_MAX_SOURCE_TOKEN_LOSS_RATIO = 0.03
_MIN_COVERED_TEXT_CONTAINMENT = 0.95


if TYPE_CHECKING:
    from .layout import Region
    from .pdf import Page, Table


_CATEGORIES = [
    "table",
    "column",
    "row",
    "column_header",
    "projected_row_header",
    "spanning_cell",
]
DEFAULT_MODEL_REVISION = "table-transformer-v2-native-geometry"
_NOTE = re.compile(r"\bsource\b|م.{0,4}صدر|مصادر", re.I)
_CAPTION = re.compile(r"\btable\s*\d|جدول", re.I)


@dataclass(frozen=True)
class RecoveredGrid:
    bounds: pymupdf.Rect
    cells: list[list[str]]
    header_rows: int
    spans: list[list[int]]
    paths: list[list[str]]
    value_boxes: dict[str, list[float]]
    verified_spans: frozenset[tuple[int, int, int, int]] = frozenset()
    source_numbers: Counter | None = None
    verified_numeric_positions: frozenset[tuple[int, int]] = frozenset()
    ocr_cross_checks: tuple[dict[str, Any], ...] = ()


def overlap(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    return (a & b).get_area() / max(
        _AREA_EPSILON, a.get_area() + b.get_area() - (a & b).get_area()
    )


def contained(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    return (a & b).get_area() / max(a.get_area(), _AREA_EPSILON)


def numeric_tokens(texts: list[str]) -> Counter:
    result: Counter = Counter()
    for text in texts:
        if (value := literal_number(text)) is not None:
            result[value] += 1
        else:
            result.update(
                v for word in text.split() if (v := literal_number(word)) is not None
            )
    return result


_NUMERIC_PUNCTUATION = ".,/+-−–—٫٬%٪()[]*"
_NUMERIC_FRAGMENT = re.compile(r"[\d.,/\-+−–—٫٬%٪()\[\]*]+")


def lexical_numeric_tokens(
    words: list[tuple[pymupdf.Rect, str, float, float]],
) -> Counter:
    """Rejoin physically touching punctuation fragments before checking PDF numbers."""
    if not words:
        return Counter()
    lines = []
    tolerance = max(_MIN_TOKEN_BASELINE_TOLERANCE_POINTS, _TOKEN_BASELINE_HEIGHT_RATIO * float(np.median([word[0].height for word in words])))
    for word in sorted(words, key=lambda w: w[3]):
        if not lines or word[3] - lines[-1][0][3] > tolerance:
            lines.append([])
        lines[-1].append(word)
    tokens = []
    for line in lines:
        previous = None
        for box, text, _, _ in sorted(line, key=lambda w: w[0].x0):
            if previous is not None and tokens:
                previous_box, previous_text = previous, tokens[-1]
                spacing = _SIGNED_TOKEN_JOIN_HEIGHT_RATIO if previous_text in {"+", "-", "−"} else _TOKEN_JOIN_HEIGHT_RATIO
                touches = box.x0 - previous_box.x1 <= max(
                    _MIN_TOKEN_JOIN_GAP_POINTS, spacing * min(box.height, previous_box.height)
                )
                has_connector = (
                    previous_text[-1:] in _NUMERIC_PUNCTUATION
                    or text[:1] in _NUMERIC_PUNCTUATION
                )
                if (
                    touches
                    and has_connector
                    and _NUMERIC_FRAGMENT.fullmatch(previous_text + text)
                ):
                    tokens[-1] = previous_text + text
                    previous = previous_box | box
                    continue
            if text:
                tokens.append(text)
                previous = box
    return numeric_tokens(tokens)


def printed_number(words: list[tuple[pymupdf.Rect, str, float, float]]) -> str | None:
    """Read a complete numeric literal from one PDF cell's independently positioned words."""
    if not words or not all(_NUMERIC_FRAGMENT.fullmatch(w[1]) for w in words):
        return None
    height = float(np.median([w[0].height for w in words]))
    if max(w[3] for w in words) - min(w[3] for w in words) > _MAX_TOKEN_BASELINE_SPREAD_RATIO * height:
        return None
    text = " ".join(w[1] for w in sorted(words, key=lambda w: w[2]))
    text = re.sub(r"(?<=\d)\s*([.,٫٬])\s*(?=\d)", r"\1", text)
    text = re.sub(r"^([+\-−])\s+(?=\d)", r"\1", text)
    return text if literal_number(text) is not None else None


def numeric_slots(cells: list[list[str]]) -> int:
    return sum(literal_number(cell) is not None for row in cells for cell in row)


def packed_numeric_cell(cell: str) -> bool:
    parts = cell.split()
    return (
        literal_number(cell) is None
        and len(parts) > 1
        and all(literal_number(v) is not None for v in parts)
    )


def compact_grid(grid: RecoveredGrid) -> RecoveredGrid:
    """Remove latent grid strips that do not contain any independently printed cell."""
    nr, nc = len(grid.cells), len(grid.cells[0])
    owners = {(r, c): (r, c) for r in range(nr) for c in range(nc)}
    for r, c, h, w in grid.spans:
        for rr in range(r, r + h):
            for cc in range(c, c + w):
                owners[rr, cc] = (r, c)
    empty_rows = {
        r for r, row in enumerate(grid.cells) if not any(cell.strip() for cell in row)
    }
    redundant_rows = {
        r for r in empty_rows if r > 0 and all(owners[r, c][0] < r for c in range(nc))
    }
    # A decorative strip above the first printed header cell is not a header level.
    for r in range(grid.header_rows - 1):
        if r not in empty_rows:
            break
        redundant_rows.add(r)
    redundant_cols = {
        c
        for c in range(1, nc)
        if all(not grid.cells[r][c].strip() and owners[r, c][1] < c for r in range(nr))
    }
    keep_rows = [r for r in range(nr) if r not in redundant_rows]
    keep_cols = [c for c in range(nc) if c not in redundant_cols]
    headers = sum(r < grid.header_rows for r in keep_rows)
    if (
        not (redundant_rows or redundant_cols)
        or headers < 1
        or headers >= len(keep_rows)
        or len(keep_cols) < _MIN_COMPACT_GRID_COLUMNS
    ):
        return grid
    row_index = {r: i for i, r in enumerate(keep_rows)}
    col_index = {c: i for i, c in enumerate(keep_cols)}
    cells = [[grid.cells[r][c] for c in keep_cols] for r in keep_rows]
    spans = []
    verified = set()
    for r, c, h, w in grid.spans:
        rr = [row_index[i] for i in range(r, r + h) if i in row_index]
        cc = [col_index[i] for i in range(c, c + w) if i in col_index]
        if len(rr) * len(cc) <= 1:
            continue
        span = (rr[0], cc[0], len(rr), len(cc))
        spans.append(list(span))
        if (r, c, h, w) in grid.verified_spans:
            verified.add(span)
    paths = [grid.paths[c] for c in keep_cols]
    boxes = {}
    for key, value in grid.value_boxes.items():
        r, c = map(int, key.split(":"))
        if r in row_index and c in col_index:
            boxes[f"{row_index[r]}:{col_index[c]}"] = value
    positions = frozenset(
        (row_index[r], col_index[c])
        for r, c in grid.verified_numeric_positions
        if r in row_index and c in col_index
    )
    checks = tuple({**check, "row": row_index[check["row"]], "column": col_index[check["column"]]}
                   for check in grid.ocr_cross_checks if check["row"] in row_index and check["column"] in col_index)
    return replace(
        grid,
        cells=cells,
        header_rows=headers,
        spans=spans,
        paths=paths,
        value_boxes=boxes,
        verified_spans=frozenset(verified),
        verified_numeric_positions=positions,
        ocr_cross_checks=checks,
    )


def repair_year_header(grid: RecoveredGrid) -> RecoveredGrid:
    """Keep the leading sequence of printed year headings in the header."""
    row = grid.header_rows
    if row + 1 >= len(grid.cells):
        return grid
    numbers = [literal_number(v) for v in grid.cells[row] if literal_number(v) is not None]
    if len(numbers) < _MIN_YEAR_HEADER_COLUMNS or any(v != int(v) or not _MIN_YEAR_HEADER_YEAR <= v <= _MAX_YEAR_HEADER_YEAR for v in numbers):
        return grid
    if len(set(numbers)) < _MIN_YEAR_HEADER_COLUMNS or max(numbers) - min(numbers) > len(numbers) + _MIN_YEAR_HEADER_COLUMNS:
        return grid
    if any(r < row < r + h for r, _, h, _ in grid.spans):
        return grid
    paths = [list(path) for path in grid.paths]
    for c, value in enumerate(grid.cells[row]):
        if value and (not paths[c] or paths[c][-1] != value):
            paths[c].append(value)
    return replace(grid, header_rows=row + 1, paths=paths,
                   value_boxes={key: value for key, value in grid.value_boxes.items() if int(key.split(":")[0]) > row},
                   verified_numeric_positions=frozenset((r, c) for r, c in grid.verified_numeric_positions if r > row))


def _display_words(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str, float, float]]:
    result = []
    for raw in page.get_text("words"):
        box = pymupdf.Rect(raw[:4]) * page.rotation_matrix
        result.append((box, raw[4], (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2))
    return result


def join_grouped_numbers(words, vertical_rules):
    """Join space-delimited thousands groups printed on the same baseline."""
    if not words:
        return words
    tolerance = max(_MIN_WORD_BASELINE_TOLERANCE_POINTS, _WORD_BASELINE_HEIGHT_RATIO * float(np.median([w[0].height for w in words])))
    lines = []
    for word in sorted(words, key=lambda w: w[3]):
        if not lines or word[3] - lines[-1][0][3] > tolerance:
            lines.append([])
        lines[-1].append(word)
    joined = []
    for line in lines:
        current = []
        for word in sorted(line, key=lambda w: w[0].x0):
            if current:
                prev = current[-1]
                gap = word[0].x0 - prev[0].x1
                height = min(word[0].height, prev[0].height)
                separator = any(prev[0].x1 <= x <= word[0].x0 and a <= word[3] <= b
                                for x, a, b in vertical_rules)
                if (re.fullmatch(r"[+\-−]?\d{1,3}(?:,\d{3})*", prev[1])
                        and re.fullmatch(r"\d{3}(?:[.,]\d+)?", word[1])
                        and 0 <= gap <= _THOUSANDS_GROUP_MAX_GAP_RATIO * height and not separator):
                    box = prev[0] | word[0]
                    current[-1] = (box, prev[1] + "," + word[1], (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2)
                    continue
            current.append(word)
        joined.extend(current)
    return joined


class NativePage:
    """Reuse vector rules, native words and physical glyphs for all table proposals on a page."""

    def __init__(self, page: pymupdf.Page, *, join_thousands: bool = False) -> None:
        self.page = page
        self.words = _display_words(page)
        self.horizontal: list[tuple[float, float, float]] = []
        self.vertical: list[tuple[float, float, float]] = []
        self.dark_horizontal: list[tuple[float, float, float]] = []
        self.dark_vertical: list[tuple[float, float, float]] = []
        self.glyphs: tuple[pymupdf.Matrix, list[list[Ink]], int] | None = None
        self.fills = None
        self.color_cache = {}
        self.nuqta = None
        drawings = page.get_drawings()
        for drawing in drawings:
            stroke, fill = drawing.get("color"), drawing.get("fill")
            dark_stroke = stroke is not None and max(stroke) < _DARK_RULE_MAX_COLOR_COMPONENT
            dark_fill = fill is not None and max(fill) < _DARK_RULE_MAX_COLOR_COMPONENT
            for item in drawing["items"]:
                if item[0] == "l":
                    self._line(item[1], item[2], dark=dark_stroke)
                elif item[0] == "re":
                    rect = item[1]
                    if rect.width <= _MAX_RULE_THICKNESS_POINTS and rect.height >= _MIN_RULE_LENGTH_POINTS:
                        x = (rect.x0 + rect.x1) / 2
                        self._line(
                            pymupdf.Point(x, rect.y0),
                            pymupdf.Point(x, rect.y1),
                            dark=dark_stroke or dark_fill,
                        )
                    elif rect.height <= _MAX_RULE_THICKNESS_POINTS and rect.width >= _MIN_RULE_LENGTH_POINTS:
                        y = (rect.y0 + rect.y1) / 2
                        self._line(
                            pymupdf.Point(rect.x0, y),
                            pymupdf.Point(rect.x1, y),
                            dark=dark_stroke or dark_fill,
                        )
                    elif drawing.get("color") is not None or (
                        drawing.get("fill") is not None and len(drawing["items"]) > 1
                    ):
                        for a, b in (
                            (rect.tl, rect.tr),
                            (rect.tr, rect.br),
                            (rect.br, rect.bl),
                            (rect.bl, rect.tl),
                        ):
                            self._line(a, b, dark=dark_stroke)
        if join_thousands:
            self.words = join_grouped_numbers(self.words, self.vertical)

    def _line(self, a: pymupdf.Point, b: pymupdf.Point, *, dark: bool = False) -> None:
        a, b = a * self.page.rotation_matrix, b * self.page.rotation_matrix
        if abs(a.y - b.y) <= _RULE_AXIS_TOLERANCE_POINTS and abs(a.x - b.x) >= _MIN_RULE_LENGTH_POINTS:
            rule = ((a.y + b.y) / 2, min(a.x, b.x), max(a.x, b.x))
            self.horizontal.append(rule)
            if dark:
                self.dark_horizontal.append(rule)
        if abs(a.x - b.x) <= _RULE_AXIS_TOLERANCE_POINTS and abs(a.y - b.y) >= _MIN_RULE_LENGTH_POINTS:
            rule = ((a.x + b.x) / 2, min(a.y, b.y), max(a.y, b.y))
            self.vertical.append(rule)
            if dark:
                self.dark_vertical.append(rule)

    def within(
        self, region: pymupdf.Rect
    ) -> list[tuple[pymupdf.Rect, str, float, float]]:
        return [
            w
            for w in self.words
            if region.x0 <= w[2] < region.x1 and region.y0 <= w[3] < region.y1
        ]

    def color_evidence(self, bounds: pymupdf.Rect):
        key = tuple(bounds)
        if key not in self.color_cache:
            if self.fills is None:
                self.fills = page_fills(self.page)
            self.color_cache[key] = inspect_colors(self.fills, self.within(bounds), bounds)
        return self.color_cache[key]

    def features(self, region: pymupdf.Rect, pix: pymupdf.Pixmap, scale: float) -> dict:
        def xy(x: float, y: float) -> tuple[float, float]:
            return (x * scale - pix.x) / pix.width, (y * scale - pix.y) / pix.height

        def horizontal_rules(rules):
            output = []
            for y, a, b in rules:
                lo, hi = max(a, region.x0), min(b, region.x1)
                if region.y0 - _RULE_AXIS_TOLERANCE_POINTS <= y <= region.y1 + _RULE_AXIS_TOLERANCE_POINTS and hi > lo:
                    output.append((xy(lo, y)[1], xy(lo, y)[0], xy(hi, y)[0]))
            return output

        def vertical_rules(rules):
            output = []
            for x, a, b in rules:
                lo, hi = max(a, region.y0), min(b, region.y1)
                if region.x0 - _RULE_AXIS_TOLERANCE_POINTS <= x <= region.x1 + _RULE_AXIS_TOLERANCE_POINTS and hi > lo:
                    output.append((xy(x, lo)[0], xy(x, lo)[1], xy(x, hi)[1]))
            return output

        return dict(
            horizontal=horizontal_rules(self.horizontal),
            vertical=vertical_rules(self.vertical),
            dark_horizontal=horizontal_rules(self.dark_horizontal),
            dark_vertical=vertical_rules(self.dark_vertical),
            words=[
                dict(
                    x=xy(cx, cy)[0],
                    y=xy(cx, cy)[1],
                    box=[*xy(box.x0, box.y0), *xy(box.x1, box.y1)],
                    numeric=literal_number(text) is not None,
                    text=text,
                )
                for box, text, cx, cy in self.within(region)
            ],
            region=[*xy(region.x0, region.y0), *xy(region.x1, region.y1)],
        )

    def native_regions(self) -> list[pymupdf.Rect]:
        if len(self.words) < _MIN_NATIVE_REGION_WORDS or len(self.horizontal) < _MIN_NATIVE_GRID_HORIZONTAL_RULES or len(self.vertical) < _MIN_NATIVE_GRID_VERTICAL_RULES:
            return []
        regions = []
        try:
            tables = self.page.find_tables(strategy="lines_strict").tables
        except (RuntimeError, ValueError):
            return []
        for table in tables:
            if table.col_count < _MIN_NATIVE_GRID_COLUMNS or len(table.rows) < _MIN_NATIVE_GRID_ROWS:
                continue
            rows = [pymupdf.Rect(row.bbox) for row in table.rows]
            start, end = 0, len(rows)
            first = " ".join(w[1] for w in self.within(rows[0]))
            if sum(c is not None for c in table.rows[0].cells) == 1 and _CAPTION.search(
                first
            ):
                start = 1
            for i in range(start + 1, len(rows)):
                words = self.within(rows[i])
                if len(numeric_tokens([w[1] for w in words])) < _MIN_NON_NOTE_REGION_NUMBERS and _NOTE.search(
                    " ".join(w[1] for w in words)
                ):
                    end = i
                    break
            if end - start >= _MIN_NATIVE_REGION_ROW_RUN:
                bounds = pymupdf.Rect(rows[start])
                for row in rows[start + 1 : end]:
                    bounds |= row
                regions.append(self.expand_stubs(bounds & self.page.rect))
        return regions

    def expand_stubs(self, bounds: pymupdf.Rect) -> pymupdf.Rect:
        """Include open-sided printed label columns when two full-width rules establish their extent."""
        rules = [
            (y, a, b)
            for y, a, b in self.horizontal
            if bounds.y0 - 2 <= y <= bounds.y1 + 2
            and min(b, bounds.x1) - max(a, bounds.x0) >= _STUB_RULE_MIN_COVERAGE * bounds.width
            and a >= bounds.x0 - _MAX_STUB_EXTENSION_RATIO * bounds.width
            and b <= bounds.x1 + _MAX_STUB_EXTENSION_RATIO * bounds.width
            and (a < bounds.x0 - 2 or b > bounds.x1 + 2)
        ]
        for y, a, b in sorted(rules, key=lambda rule: rule[2] - rule[1], reverse=True):
            peers = [
                (aa, bb)
                for yy, aa, bb in rules
                if abs(yy - y) > _PARALLEL_RULE_EDGE_TOLERANCE_POINTS and abs(aa - a) < _PARALLEL_RULE_EDGE_TOLERANCE_POINTS and abs(bb - b) < _PARALLEL_RULE_EDGE_TOLERANCE_POINTS
            ]
            if peers:
                left = float(np.median([a, *[p[0] for p in peers]]))
                right = float(np.median([b, *[p[1] for p in peers]]))
                return (
                    pymupdf.Rect(
                        min(left, bounds.x0),
                        bounds.y0,
                        max(right, bounds.x1),
                        bounds.y1,
                    )
                    & self.page.rect
                )
        return bounds

    def read_grid(
        self,
        x: list[float],
        y: list[float],
        headers: int,
        spans: list[list[int]],
        *,
        verified_spans: frozenset[tuple[int, int, int, int]] = frozenset(),
        cell_numeric_evidence: bool = False,
    ) -> RecoveredGrid | None:
        """Assign each printed glyph once to its actual cell or merged-cell anchor."""
        if self.glyphs is None:
            self.glyphs = physical_lines(self.page)
        matrix, lines, _ = self.glyphs
        if not lines:
            return None
        transform = ~matrix * self.page.rotation_matrix
        nr, nc = len(y) - 1, len(x) - 1
        owners = {(r, c): (r, c) for r in range(nr) for c in range(nc)}
        for r, c, h, w in spans:
            for rr in range(r, r + h):
                for cc in range(c, c + w):
                    owners[rr, cc] = (r, c)
        groups: dict[tuple[int, int], dict[int, list[Ink]]] = defaultdict(
            lambda: defaultdict(list)
        )
        boxes: dict[tuple[int, int], pymupdf.Rect] = {}
        for i, line in enumerate(lines):
            for glyph in line:
                point = pymupdf.Point(glyph.x, glyph.y - glyph.size / 2) * transform
                r, c = bisect_right(y, point.y) - 1, bisect_right(x, point.x) - 1
                if not (0 <= r < nr and 0 <= c < nc):
                    continue
                anchor = owners[r, c]
                groups[anchor][i].append(glyph)
                bounds = (
                    pymupdf.Rect(glyph.left, glyph.y - glyph.size, glyph.right, glyph.y)
                    * transform
                )
                boxes[anchor] = boxes.get(anchor, pymupdf.Rect(bounds)) | bounds
        cells = [[""] * nc for _ in range(nr)]
        for (r, c), lines_ in groups.items():
            cells[r][c] = "\n".join(
                text for _, g in sorted(lines_.items()) if (text := read_cell(g))
            ).replace("\x00", "\ufffd")
        bounds = pymupdf.Rect(x[0], y[0], x[-1], y[-1])
        evidence = None
        verified_positions = set()
        if cell_numeric_evidence:
            source_groups = defaultdict(list)
            for word in self.within(bounds):
                r, c = bisect_right(y, word[3]) - 1, bisect_right(x, word[2]) - 1
                if (r, c) in owners:
                    source_groups[owners[r, c]].append(word)
            evidence = Counter()
            for (r, c), words in source_groups.items():
                if (text := printed_number(words)) is not None:
                    value = literal_number(text)
                    evidence[value] += 1
                    if r >= headers:
                        verified_positions.add((r, c))
                        if literal_number(cells[r][c]) != value:
                            # Independently positioned, complete source words are
                            # authoritative when a glyph map loses numeric digits.
                            cells[r][c] = text
                        box = pymupdf.Rect(words[0][0])
                        for word in words[1:]:
                            box |= word[0]
                        boxes[r, c] = box
                else:
                    evidence.update(lexical_numeric_tokens(words))
        checks = []
        damaged = [(r, c) for r, c in groups if "\ufffd" in cells[r][c] or not cells[r][c].strip()]
        runtime = load_pdf_runtime() if damaged else None
        if runtime and runtime.nuqta_table_cells_enabled:
            from .nuqta_cells import NuqtaCellReader

            if self.nuqta is None:
                self.nuqta = NuqtaCellReader(runtime)
            numeric_columns = {c for c in range(nc) if sum(literal_number(row[c]) is not None for row in cells[headers:]) >= 2
                               and sum(literal_number(row[c]) is not None for row in cells[headers:]) * 2 >= nr - headers}
            span_sizes = {(r, c): (h, w) for r, c, h, w in spans}
            for r, c in damaged:
                h, w = span_sizes.get((r, c), (1, 1))
                rect = pymupdf.Rect(x[c], y[r], x[c + w], y[r + h]) & self.page.rect
                if rect.is_empty:
                    continue
                scale = min(4.0, 1200 / max(rect.width, rect.height))
                pix = self.page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=rect,
                                           colorspace=pymupdf.csGRAY, alpha=False)
                gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
                numeric = r >= headers and c in numeric_columns and h == 1 and w == 1
                reading = self.nuqta.read(gray, numeric=numeric)
                if reading is None:
                    continue
                value, status = reading
                checks.append(dict(row=r, column=c, original=cells[r][c], value=value, status=status,
                                   bbox=list(boxes[r, c])))
                cells[r][c] = value
        # A merged cell must not swallow independently printed numeric values.
        for r, c, h, w in spans:
            if r >= headers and sum(numeric_tokens([cells[r][c]]).values()) > 1:
                return None
        if sum(bool(v.strip()) for row in cells[headers:] for v in row) < _MIN_RECOVERED_BODY_CELLS:
            return None
        paths = []
        for c in range(nc):
            path = []
            for r in range(headers):
                rr, cc = owners[r, c]
                text = cells[rr][cc]
                if text and (not path or path[-1] != text):
                    path.append(text)
            paths.append(path)
        values = {
            f"{r}:{c}": list(boxes[r, c])
            for (r, c) in boxes
            if r >= headers and literal_number(cells[r][c]) is not None
        }
        return RecoveredGrid(
            bounds,
            cells,
            headers,
            spans,
            paths,
            values,
            verified_spans,
            evidence,
            frozenset(verified_positions),
            tuple(checks),
        )


class TableStructureModel:
    """Reuse the configured ONNX session, including its trained decoding thresholds."""

    def __init__(self, directory: Path) -> None:
        if not all((directory / name).is_file() for name in TABLE_STRUCTURE_FILES):
            raise ValueError(
                f"PDF table structure model files are missing in {directory}"
            )
        config = json.loads((directory / TABLE_STRUCTURE_FILES[1]).read_bytes())
        if (
            list(config.get("categories", {}).values()) != _CATEGORIES
            or config.get("postprocess") != "best_object_class"
        ):
            raise ValueError(
                "PDF table structure model requires the V2 detection format"
            )
        self.size = int(config["size"])
        self.mean = np.array(config["normalization"]["mean"], dtype=np.float32)[
            :, None, None
        ]
        self.std = np.array(config["normalization"]["std"], dtype=np.float32)[
            :, None, None
        ]
        self.thresholds = np.array(
            [config["thresholds"][str(i)] for i in range(len(_CATEGORIES))]
        )
        self.suppression = bool(config.get("suppression", False))
        self.span_consistency = bool(config.get("span_consistency", False))
        self.native_header_grid = bool(config.get("native_header_grid", False))
        self.lexical_numeric_evidence = bool(
            config.get("lexical_numeric_evidence", False)
        )
        self.source_cell_numeric_evidence = bool(
            config.get("source_cell_numeric_evidence", False)
        )
        self.compact_redundant_strips = bool(
            config.get("compact_redundant_strips", False)
        )
        self.refine_source_columns = bool(config.get("refine_source_columns", False))
        self.source_reconstruction = bool(config.get("source_reconstruction", False))
        self.preserve_source_headers = bool(config.get("preserve_source_headers", False))
        self.color_geometry = bool(config.get("color_geometry", False))
        self.section_segments = bool(config.get("section_segments", False))
        self.native_model_grid = bool(config.get("native_model_grid", False))
        self.prefer_dark_rules = bool(config.get("prefer_dark_rules", False))
        self.revision = str(config.get("model_revision", DEFAULT_MODEL_REVISION))
        self.directory = directory
        self.session = None

    def predict(self, pix: pymupdf.Pixmap) -> Detection:
        if self.session is None:
            (self.session,) = inference_sessions(
                self.directory, TABLE_STRUCTURE_FILES[0]
            )
        image = Raster.frombytes("RGB", (pix.width, pix.height), pix.samples)
        scale = self.size / max(image.size)
        image = image.resize(
            tuple(max(32, round(v * scale)) for v in image.size),
            Raster.Resampling.BILINEAR,
        )
        pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / BYTE_MAX
        pixels = ((pixels - self.mean) / self.std)[None]
        mask = np.ones((1, *pixels.shape[2:]), dtype=np.int64)
        logits, boxes = self.session.run(
            None, {"pixel_values": pixels, "pixel_mask": mask}
        )
        raw = np.exp(logits[0] - logits[0].max(axis=1, keepdims=True))
        probability = raw / raw.sum(axis=1, keepdims=True)
        labels = probability[:, : len(_CATEGORIES)].argmax(axis=1)
        scores = probability[np.arange(len(labels)), labels]
        keep = scores >= self.thresholds[labels]
        centers, extent = boxes[0, keep, :2], boxes[0, keep, 2:] / 2
        detection = (
            labels[keep],
            np.clip(np.concatenate((centers - extent, centers + extent), axis=1), 0, 1),
            scores[keep],
        )
        if self.suppression:
            detection = suppress_duplicates(detection)
        return disjoint_spans(detection) if self.span_consistency else detection

    def recover(self, native: NativePage, region: pymupdf.Rect) -> RecoveredGrid | None:
        pad = max(_MIN_MODEL_CROP_PADDING_POINTS, _MODEL_CROP_PADDING_RATIO * max(region.width, region.height))
        clip = (region + (-pad, -pad, pad, pad)) & native.page.rect
        if clip.is_empty or min(clip.width, clip.height) < _MIN_TABLE_CROP_DIMENSION_POINTS:
            return None
        scale = min(_MAX_MODEL_RASTER_SCALE, _TARGET_MODEL_RASTER_EDGE_PIXELS / max(clip.width, clip.height))
        pix = native.page.get_pixmap(
            matrix=pymupdf.Matrix(scale, scale),
            clip=clip,
            colorspace=pymupdf.csRGB,
            alpha=False,
        )
        prediction = self.predict(pix)
        verified_spans: set[tuple[int, int, int, int]] = set()
        labels, boxes, _ = refined_detections(
            prediction,
            native.features(region, pix, scale),
            verified_spans=verified_spans,
            allow_header_grid=self.native_header_grid,
            allow_model_grid=self.native_model_grid,
            prefer_dark_rules=self.prefer_dark_rules,
            refine_source_columns=self.refine_source_columns,
        )
        if labels is prediction[0]:
            return None  # Native geometry did not establish a reliable grid.
        rows = boxes[labels == ROW_CLASS]
        cols = boxes[labels == COLUMN_CLASS]
        rows = rows[np.argsort(rows[:, 1])]
        cols = cols[np.argsort(cols[:, 0])]
        header = boxes[labels == COLUMN_HEADER_CLASS][0]
        header_rows = int(sum((rows[:, 1] + rows[:, 3]) / 2 < header[3]))
        if not 1 <= header_rows < len(rows) or len(cols) < _MIN_RECOVERED_GRID_COLUMNS:
            return None
        x = [(v * pix.width + pix.x) / scale for v in [cols[0, 0], *cols[:, 2]]]
        y = [(v * pix.height + pix.y) / scale for v in [rows[0, 1], *rows[:, 3]]]
        spans = []
        for b in boxes[np.isin(labels, [PROJECTED_ROW_HEADER_CLASS, SPANNING_CELL_CLASS])]:
            rr = np.flatnonzero((rows[:, 1] + rows[:, 3]) / 2 >= b[1])
            rr = rr[(rows[rr, 1] + rows[rr, 3]) / 2 < b[3]]
            cc = np.flatnonzero((cols[:, 0] + cols[:, 2]) / 2 >= b[0])
            cc = cc[(cols[cc, 0] + cols[cc, 2]) / 2 < b[2]]
            if len(rr) * len(cc) > 1:
                spans.append([int(rr[0]), int(cc[0]), len(rr), len(cc)])
        if self.color_geometry:
            header_rows = refine_color_grid(native, x, y, header_rows, spans)
        grid = native.read_grid(
            x,
            y,
            header_rows,
            spans,
            verified_spans=frozenset(verified_spans),
            cell_numeric_evidence=self.source_cell_numeric_evidence,
        )
        if grid and self.compact_redundant_strips:
            grid = compact_grid(grid)
        return repair_year_header(grid) if grid and self.source_reconstruction else grid


def refine_color_grid(native: NativePage, x: list[float], y: list[float], headers: int, spans: list[list[int]]) -> int:
    """Use a contrasting source fill boundary to snap a recovered grid."""
    evidence = native.color_evidence(pymupdf.Rect(x[0],y[0],x[-1],y[-1]))
    if evidence is None:
        return headers
    if evidence.header_top is not None and len(y)>2:
        index = min(range(1,len(y)-1),key=lambda i:abs(y[i]-evidence.body.y0))
        tolerance = max(2.5,.25*min(y[index]-y[index-1],y[index+1]-y[index]))
        if y[index-1]+1 < evidence.body.y0 < y[index+1]-1 and abs(y[index]-evidence.body.y0) <= tolerance and not any(r < index < r+h for r,c,h,w in spans):
            y[index] = evidence.body.y0
            headers = index
    for boundary, exists in ((evidence.body.x0,evidence.left_stub),(evidence.body.x1,evidence.right_stub)):
        if not exists or len(x)<3:
            continue
        index = min(range(1,len(x)-1),key=lambda i:abs(x[i]-boundary))
        tolerance = max(2.5,.20*min(x[index]-x[index-1],x[index+1]-x[index]))
        if x[index-1]+1 < boundary < x[index+1]-1 and abs(x[index]-boundary) <= tolerance and not any(
            box.x0+1 < boundary < box.x1-1 and literal_number(text) is not None
            for box,text,_,cy in native.within(evidence.body) if cy >= evidence.body.y0
        ):
            x[index] = boundary
    return headers


def _proposals(
    native: NativePage, tables: list[Table], regions: list[Region], *, join_header_body: bool = False,
    preserve_source_headers: bool = False,
) -> list[pymupdf.Rect]:
    native_boxes = native.native_regions()
    existing = [pymupdf.Rect(t.bbox) for t in tables if t.bbox]
    layout = [r.box for r in regions if r.label == "table" and r.score >= _MIN_LAYOUT_TABLE_SCORE]
    proposals = []
    for box in [*native_boxes, *existing, *layout]:
        box = native.expand_stubs(box)
        if box.is_empty or len(native.within(box)) < _MIN_PROPOSAL_WORD_COUNT:
            continue
        same = [
            prior
            for prior in proposals
            if overlap(prior, box) >= _PROPOSAL_MIN_IOU
            or contained(prior, box) >= _PROPOSAL_MIN_CONTAINMENT
            or contained(box, prior) >= _PROPOSAL_MIN_CONTAINMENT
        ]
        if not same:
            proposals.append(box)
        elif (
            len(same) == 1
            and contained(same[0], box) >= _PROPOSAL_MIN_CONTAINMENT
            and box.get_area() > _MIN_PROPOSAL_AREA_EXPANSION_RATIO * same[0].get_area()
        ):
            # A narrow fragment should not reserve the region of a much larger grid.
            proposals[proposals.index(same[0])] = box
    if join_header_body:
        for table in tables:
            if not table.bbox or table.header_row_count < len(table.cells):
                continue
            head = pymupdf.Rect(table.bbox)
            first = next((b for b in proposals if contained(head, b) >= _PROPOSAL_MIN_CONTAINMENT), None)
            if first is None:
                continue
            lower = [b for b in proposals if b is not first and 0 <= b.y0 - first.y1 <= _MAX_ADJACENT_PANEL_GAP_POINTS
                     and abs(b.x0 - first.x0) <= _HEADER_ALIGNMENT_WIDTH_RATIO * first.width
                     and abs(b.x1 - first.x1) <= _HEADER_ALIGNMENT_WIDTH_RATIO * first.width
                     and len(numeric_tokens([w[1] for w in native.within(b)])) >= _MIN_PROPOSAL_NUMERIC_TOKENS]
            if preserve_source_headers:
                width = max(map(len, table.cells), default=0)
                lower = [b for b in lower if any(
                    t is not table and t.bbox and len(t.cells) > t.header_row_count
                    and max(map(len, t.cells), default=0) == width
                    and contained(pymupdf.Rect(t.bbox), b) >= _PROPOSAL_MIN_CONTAINMENT
                    for t in tables
                )]
            if lower:
                body = min(lower, key=lambda b: b.y0)
                proposals.remove(first)
                proposals.remove(body)
                proposals.append(first | body)
    return sorted(proposals, key=lambda box: (box.y0, box.x0))


def preserves_printed_year_headers(previous: list[Table], grid: RecoveredGrid) -> bool:
    """A candidate must retain independent printed header labels and their axes."""
    def header_paths(cells, header_count, spans, paths):
        width=max(map(len,cells),default=0)
        rows=[list(row)+[""]*(width-len(row)) for row in cells[:header_count]]
        for r,c,h,w in spans:
            if not (0<=r<len(rows) and 0<=c<width):
                continue
            label=rows[r][c]
            for rr in range(r,min(r+h,len(rows))):
                for cc in range(c,min(c+w,width)):
                    if not rows[rr][cc]:
                        rows[rr][cc]=label
        return [list(dict.fromkeys([*(row[c] for row in rows if row[c].strip()),
                                   *(paths[c] if c<len(paths) else [])])) for c in range(width)]

    def year_axis(paths):
        return [{value for label in path for part in label.splitlines() if (value:=year(part)) is not None} for path in paths]

    def ordered_years(axis):
        ordered=[]
        for values in axis:
            if len(values)==1:
                value=next(iter(values))
                if not ordered or ordered[-1]!=value:
                    ordered.append(value)
        return ordered

    candidate_paths=header_paths(grid.cells,grid.header_rows,grid.spans,grid.paths)
    candidate_axis=year_axis(candidate_paths)
    candidate_years=set().union(*candidate_axis)
    for table in previous:
        if not table.bbox:
            continue
        source_paths=header_paths(table.cells,table.header_row_count,table.cell_spans,table.column_header_paths)
        source_axis=year_axis(source_paths)
        visible_years=set().union(*source_axis)
        old = pymupdf.Rect(table.bbox)
        same_columns=len(source_paths)==len(candidate_paths) and overlap(old,grid.bounds)>=_MIN_GRID_REPAIR_IOU
        source_order=ordered_years(source_axis)
        if len(set(source_order))>=_MIN_PRINTED_YEAR_HEADERS:
            if same_columns:
                if any(len(source)==1 and source!=candidate for source,candidate in zip(source_axis,candidate_axis,strict=True)):
                    return False
            else:
                # An expanded grid may add subcolumns under a year, but cannot
                # consume, reorder, or collapse the independently printed years.
                candidate_order=iter(ordered_years(candidate_axis))
                if not all(any(value==candidate for candidate in candidate_order) for value in source_order):
                    return False
        if len(visible_years)>=_MIN_PRINTED_YEAR_HEADERS and not visible_years<=candidate_years and grid.bounds.y0>old.y0+max(_MIN_HEADER_TOP_MARGIN_POINTS,_HEADER_TOP_MARGIN_RATIO*old.height):
            return False
        if same_columns:
            # Distinct native headings may acquire shared parent levels, but
            # may not become indistinguishable paths across data columns.
            groups=defaultdict(set)
            for source,candidate in zip(source_paths,candidate_paths,strict=True):
                source_key=tuple(" ".join(label.split()).casefold() for label in source if label.strip())
                candidate_key=tuple(" ".join(label.split()).casefold() for label in candidate if label.strip())
                if source_key:
                    groups[candidate_key].add(source_key)
            if any(len(sources)>1 for sources in groups.values()):
                return False
    return True


def repair_same_grid(current: Table, grid: RecoveredGrid) -> Table | None:
    """Correct source-verified numbers while retaining a native table's labels and spans."""
    if (
        (
            len(current.cells),
            max(map(len, current.cells), default=0),
            current.header_row_count,
            sorted(current.cell_spans),
        )
        != (len(grid.cells), len(grid.cells[0]), grid.header_rows, sorted(grid.spans))
        or overlap(pymupdf.Rect(current.bbox), grid.bounds) < _MIN_GRID_REPAIR_IOU
        or len(grid.verified_numeric_positions) < _MIN_VERIFIED_NUMERIC_POSITIONS
    ):
        return None
    cells = [list(row) for row in current.cells]
    boxes = dict(current.value_boxes)
    paths = [path.copy() for path in current.column_header_paths]
    checks = list(current.ocr_cross_checks)
    resolved = set()
    changed = matched = 0
    for r, c in grid.verified_numeric_positions:
        if c >= len(cells[r]):
            continue
        old, new = cells[r][c], grid.cells[r][c]
        if literal_number(old) == literal_number(new):
            matched += 1
            continue
        if (
            old.strip()
            and literal_number(old) is None
            and not re.fullmatch(r"[\d\s.,/\-+−–—٫٬%٪()\[\]*\ufffd]+", old)
        ):
            continue
        cells[r][c] = new
        if (key := f"{r}:{c}") in grid.value_boxes:
            boxes[key] = grid.value_boxes[key]
        changed += 1
    for check in grid.ocr_cross_checks:
        r, c = check["row"], check["column"]
        if c >= len(cells[r]):
            continue
        original, value = current.cells[r][c], grid.cells[r][c]
        if original.strip() and "\ufffd" not in original or value != check["value"] or original == value:
            continue
        if cells[r][c] != value:
            cells[r][c] = value
            changed += 1
        checks.append({**check, "original": original})
        resolved.add((r, c))
        if (key := f"{r}:{c}") in grid.value_boxes:
            boxes[key] = grid.value_boxes[key]
        if r < current.header_row_count:
            width = next((w for rr, cc, _, w in current.cell_spans if (rr, cc) == (r, c)), 1)
            for column in range(c, min(c + width, len(paths))):
                paths[column] = [value if part == original else part for part in paths[column]]
                if not paths[column]:
                    paths[column] = grid.paths[column].copy()
    if not changed or matched < max(2, _MIN_VERIFIED_REPAIRED_POSITION_RATIO * len(grid.verified_numeric_positions)):
        return None
    return replace(
        current,
        cells=cells,
        text="\n".join(" | ".join(row) for row in cells),
        value_boxes=boxes,
        column_header_paths=paths,
        ocr_cross_checks=checks,
        ocr_unverified_cells=[cell for cell in current.ocr_unverified_cells if tuple(cell) not in resolved],
        original_text=current.original_text or current.text,
    )


def repair_color_header(current: Table, native: NativePage) -> Table | None:
    """Correct the header depth when colored source rows prove the first data row."""
    if not current.bbox or len(current.cells) < 5 or current.number_notes:
        return None
    evidence = native.color_evidence(pymupdf.Rect(current.bbox))
    if evidence is None or evidence.header_top is None:
        return None
    numeric = [w for w in native.within(evidence.body) if literal_number(w[1]) is not None]
    if len(numeric) < 6:
        return None
    em = float(np.median([w[0].height for w in numeric]))
    lines = []
    for word in sorted(numeric,key=lambda w:w[3]):
        if not lines or word[3]-lines[-1][0][3] > max(1.0,.25*em):
            lines.append([])
        lines[-1].append(word)
    lines = [line for line in lines if len(line)>=2]
    if len(lines)<3 or lines[0][0][3]-evidence.body.y0 > 1.4*em:
        return None
    reference = [tuple(literal_number(w[1]) for w in sorted(line,key=lambda w:w[2])) for line in lines[:3]]
    width = max(map(len,current.cells))
    data_width = len(reference[0])
    left,right = int(evidence.left_stub),int(evidence.right_stub)
    def values(row):
        selected = row[left:width-right] if width == data_width+left+right else row
        return tuple(value for cell in selected if (value:=literal_number(cell)) is not None)
    current_values = [values(row) for row in current.cells]
    old = current.header_row_count
    matches = []
    for i in range(max(1,old-2),min(len(current.cells)-2,old+3)):
        if current_values[i] != reference[0]:
            continue
        following = [row for row in current_values[i:] if len(row)>=2][:3]
        if following == reference:
            matches.append(i)
    if len(matches)!=1 or matches[0]==old:
        return None
    header = matches[0]
    # A label-only section belongs to the body. Only promote intervening rows
    # with printed year headings, and never move across a merged cell.
    if header>old and any(not row or any(v!=int(v) or not _MIN_YEAR_HEADER_YEAR<=v<=_MAX_YEAR_HEADER_YEAR for v in row)
                          for row in current_values[old:header]):
        return None
    if any(r < header < r+h for r,_,h,_ in current.cell_spans):
        return None
    owners = {(r,c):(r,c) for r in range(header) for c in range(width)}
    for r,c,h,w in current.cell_spans:
        for rr in range(r,min(r+h,header)):
            for cc in range(c,min(c+w,width)):
                owners[rr,cc] = (r,c)
    paths = []
    for c in range(width):
        path = []
        for r in range(header):
            rr,cc = owners[r,c]
            text = current.cells[rr][cc] if cc<len(current.cells[rr]) else ""
            if text and (not path or path[-1]!=text):
                path.append(text)
        paths.append(path)
    return replace(current,header_row_count=header,column_header_paths=paths,
                   value_boxes={k:v for k,v in current.value_boxes.items() if int(k.split(":")[0])>=header})


def recover_color_table(current: Table, native: NativePage, model: TableStructureModel) -> Table | None:
    """Retry a weak native table at its exact region using the trained model.

    A new grid is admitted only if its data cells correspond exactly to the
    independently located numeric words in a contrasting source fill region.
    No neighboring table or text block is consumed by this fallback.
    """
    if not current.bbox or current.number_notes:
        return None
    bounds = pymupdf.Rect(current.bbox)
    evidence = native.color_evidence(bounds)
    if evidence is None:
        return None
    source_values = lexical_numeric_tokens(native.within(evidence.body))
    old_body = current.cells[current.header_row_count:]
    old_slots = numeric_slots(old_body)
    if sum(source_values.values()) < max(6,old_slots+2):
        return None
    grid = model.recover(native,bounds)
    if grid is None or overlap(bounds,grid.bounds)<.90:
        return None
    if getattr(model,"preserve_source_headers",False) and not preserves_printed_year_headers([current],grid):
        return None
    located = Counter()
    for r,c in grid.verified_numeric_positions:
        box = grid.value_boxes.get(f"{r}:{c}")
        if box and evidence.body.contains(pymupdf.Rect(box).tl) and evidence.body.contains(pymupdf.Rect(box).br):
            value = literal_number(grid.cells[r][c])
            if value is not None:
                located[value] += 1
    if located != source_values or sum(located.values()) < old_slots+2:
        return None
    original_values = Counter(v for row in old_body for cell in row if (v:=literal_number(cell)) is not None)
    if original_values-located:
        return None
    source_missing = lexical_numeric_tokens(native.within(bounds))-numeric_tokens([v for row in grid.cells for v in row])
    # Printed identifiers outside the measure region are retained in the
    # original text even if glyph decoding of a label is imperfect.
    return replace(current,bbox=tuple(grid.bounds),cells=grid.cells,header_row_count=grid.header_rows,
                   column_header_paths=grid.paths,cell_spans=grid.spans,value_boxes=grid.value_boxes,
                   ocr_cross_checks=list(grid.ocr_cross_checks),
                   cell_styles={},text="\n".join(" | ".join(row) for row in grid.cells),
                   original_text=current.original_text or current.text,
                   requires_review=current.requires_review or bool(source_missing) or any("\ufffd" in v for row in grid.cells for v in row))


def rejoin_wrapped_rows(current: Table, grid: RecoveredGrid) -> RecoveredGrid | None:
    """Accept a smaller grid only if all existing values and wrapped labels can be aligned."""
    width = len(grid.cells[0])
    headers = grid.header_rows
    if (
        current.cell_spans or grid.spans or headers != current.header_row_count
        or len(current.cells) <= len(grid.cells)
        or any(len(row) != width for row in current.cells)
        or overlap(pymupdf.Rect(current.bbox), grid.bounds) < _MIN_GRID_REPAIR_IOU
    ):
        return None

    def normalized(text: str) -> str:
        return " ".join(text.split())

    if any(
        normalized(a) != normalized(b)
        for old, new in zip(current.cells[:headers], grid.cells[:headers], strict=True)
        for a, b in zip(old, new, strict=True)
    ):
        return None
    old_body, new_body = current.cells[headers:], grid.cells[headers:]
    old_values = [tuple(literal_number(v) for v in row) for row in old_body]
    new_values = [tuple(literal_number(v) for v in row) for row in new_body]
    data_rows = [values for values in old_values if any(v is not None for v in values)]
    if data_rows != new_values or not new_values or any(
        not any(v is not None for v in values) for values in new_values
    ):
        return None
    if any(
        (r + headers, c) not in grid.verified_numeric_positions
        for r, row in enumerate(new_values) for c, value in enumerate(row) if value is not None
    ):
        return None

    def supported_fragment(fragment: str, label: str) -> bool:
        a, b = normalized(fragment), normalized(label)
        if a in b:
            return True
        # Separately decoded Arabic glyphs can differ slightly. The entire
        # original label is preserved below, and short text must match exactly.
        return len(a) >= _MIN_FUZZY_LABEL_CHARACTERS and SequenceMatcher(None, a, b, autojunk=False).find_longest_match().size >= _MIN_LABEL_FRAGMENT_MATCH_RATIO * len(a)

    grouped: list[list[list[str]]] = [[] for _ in new_body]
    next_data = 0
    for row, values in zip(old_body, old_values, strict=True):
        if any(v is not None for v in values):
            grouped[next_data].append(row)
            next_data += 1
            continue
        if not any(v.strip() for v in row):
            continue
        neighbors = [
            index for index in (next_data - 1, next_data) if 0 <= index < len(new_body)
            and all(not text.strip() or supported_fragment(text, new_body[index][c]) for c, text in enumerate(row))
        ]
        if len(neighbors) != 1:
            return None
        grouped[neighbors[0]].append(row)

    cells = [list(row) for row in grid.cells]
    for r, originals in enumerate(grouped, headers):
        for c, new in enumerate(cells[r]):
            if literal_number(new) is not None:
                continue
            old = "\n".join(row[c] for row in originals if row[c].strip())
            a, b = normalized(old), normalized(new)
            if a != b:
                if not a or not b or SequenceMatcher(None, a, b, autojunk=False).ratio() < _MIN_LABEL_SIMILARITY:
                    return None
                cells[r][c] = old
    return replace(grid, cells=cells, ocr_cross_checks=tuple(check for check in grid.ocr_cross_checks
                                                            if cells[check["row"]][check["column"]] == check["value"]))


def recover_page(
    model: TableStructureModel,
    native_page: pymupdf.Page,
    page: Page,
    regions: list[Region],
    images: bool,
    *,
    cited: frozenset[str] = frozenset(),
) -> Page:
    from .pdf import Table, _crop
    from .ruled_tables import _weak

    started = perf_counter()
    source_reconstruction = getattr(model, "source_reconstruction", False)
    preserve_source_headers = getattr(model, "preserve_source_headers", False)
    native = NativePage(native_page, join_thousands=source_reconstruction)
    proposals = (_proposals(native, page.tables, regions, join_header_body=True, preserve_source_headers=preserve_source_headers)
                 if source_reconstruction else _proposals(native, page.tables, regions))
    blocks = page.blocks.copy()
    accepted = attempted = 0
    rejected: Counter = Counter()
    for region in proposals:
        previous = [
            b
            for b in blocks
            if isinstance(b, Table)
            and b.bbox
            and contained(pymupdf.Rect(b.bbox), region) >= _MIN_EXISTING_TABLE_CONTAINMENT
        ]
        if any(b.locator in cited or b.number_notes for b in previous):
            rejected["referenced_or_annotated"] += 1
            continue
        if any(
            b.bbox
            and (isinstance(b, Table) and b not in previous or b.role == "chart")
            and overlap(region, pymupdf.Rect(b.bbox)) > _MAX_CONFLICTING_EVIDENCE_IOU
            for b in blocks
        ):
            rejected["overlapping_evidence"] += 1
            continue
        attempted += 1
        grid = model.recover(native, region)
        if grid is None:
            rejected["insufficient_structure_evidence"] += 1
            continue
        if preserve_source_headers and not preserves_printed_year_headers(previous, grid):
            rejected["missing_printed_year_headers"] += 1
            continue
        if (
            len(previous) == 1
            and (repaired := repair_same_grid(previous[0], grid)) is not None
        ):
            blocks[blocks.index(previous[0])] = repaired
            accepted += 1
            continue
        new_numbers = numeric_tokens([v for row in grid.cells for v in row])
        old_numbers = numeric_tokens(
            [v for table in previous for row in table.cells for v in row]
        )
        source_words = native.within(grid.bounds)
        source_numbers = (
            grid.source_numbers
            if grid.source_numbers is not None
            else (
                lexical_numeric_tokens(source_words)
                if getattr(model, "lexical_numeric_evidence", False)
                else numeric_tokens([w[1] for w in source_words])
            )
        )
        source_missing = sum((source_numbers - new_numbers).values())
        old_body_slots = sum(
            numeric_slots(t.cells[t.header_row_count :]) for t in previous
        )
        new_body_slots = numeric_slots(grid.cells[grid.header_rows :])
        unsupported_old = old_numbers - new_numbers
        # A packed native table can repeat or split words into spurious number
        # tokens. Permit reconstruction only when all independently observed
        # source numbers are recovered and more body cells become numeric.
        recovered_packed = (
            source_missing == 0
            and sum(source_numbers.values()) >= new_body_slots
            and new_body_slots > old_body_slots
            and any(_weak(t) for t in previous)
            and not ((old_numbers & source_numbers) - new_numbers)
        )
        verified_count = len(grid.verified_numeric_positions)
        supported_old = old_numbers & source_numbers
        source_repair = (
            source_reconstruction
            and bool(previous)
            and any(_weak(t) for t in previous)
            and verified_count >= max(_MIN_SOURCE_REPAIR_BODY_SLOTS, _MIN_SOURCE_REPAIR_VERIFIED_RATIO * new_body_slots)
            and new_body_slots >= _MIN_SOURCE_REPAIR_BODY_SLOTS
            and (new_body_slots >= old_body_slots + _MIN_SOURCE_REPAIR_ADDED_BODY_SLOTS
                 or sum(supported_old.values()) < _MIN_OLD_SOURCE_TOKEN_SUPPORT * max(1, old_body_slots)
                 or any(len(grid.cells[0]) <= _MAX_REDUCED_GRID_WIDTH_RATIO * max(map(len, t.cells)) for t in previous))
            and sum((supported_old - new_numbers).values()) <= max(1, _MAX_SUPPORTED_OLD_TOKEN_LOSS_RATIO * sum(supported_old.values()))
            and source_missing <= max(_MAX_SOURCE_REPAIR_ABSOLUTE_TOKEN_LOSS, _MAX_SOURCE_REPAIR_TOKEN_LOSS_RATIO * sum(source_numbers.values()))
        )
        if (
            sum(new_numbers.values()) < _MIN_NEW_NUMERIC_TOKEN_COUNT
            or (unsupported_old and not (recovered_packed or source_repair))
            or (source_missing > max(1, _MAX_SOURCE_TOKEN_LOSS_RATIO * sum(source_numbers.values())) and not source_repair)
        ):
            rejected["numeric_token_conflict"] += 1
            continue
        if (
            any(
                packed_numeric_cell(cell)
                for row in grid.cells[grid.header_rows :]
                for cell in row
            )
            or (old_body_slots > new_body_slots and not source_repair)
        ):
            # Preserving a token multiset is insufficient if independent numeric
            # values have been collapsed into one cell.
            rejected["collapsed_numeric_cells"] += 1
            continue
        damaged_labels = any(
            "\ufffd" in v or "\x00" in v for row in grid.cells for v in row
        )
        if (
            damaged_labels
            and previous
            and all(not t.requires_review and "\ufffd" not in t.text for t in previous)
        ):
            rejected["damaged_labels"] += 1
            continue
        if (
            len(previous) == 1
            and not _weak(previous[0])
            and old_body_slots >= new_body_slots
        ):
            current = previous[0]
            same_grid = (
                len(current.cells),
                max(map(len, current.cells)),
                current.header_row_count,
            ) == (
                len(grid.cells),
                len(grid.cells[0]),
                grid.header_rows,
            )
            original_spans = {tuple(s) for s in current.cell_spans}
            new_spans = {tuple(s) for s in grid.spans}
            if (
                not same_grid
                or not original_spans <= new_spans
                or not new_spans - original_spans <= grid.verified_spans
            ):
                # A complete native grid remains authoritative unless source rules
                # independently confirm additional merges or the candidate restores data.
                rejoined = rejoin_wrapped_rows(current, grid)
                if rejoined is None:
                    rejected["existing_grid_has_stronger_evidence"] += 1
                    continue
                grid = rejoined
        if len(previous) == 1 and (
            len(previous[0].cells),
            max(map(len, previous[0].cells), default=0),
            previous[0].header_row_count,
            sorted(previous[0].cell_spans),
        ) == (
            len(grid.cells),
            len(grid.cells[0]),
            grid.header_rows,
            sorted(grid.spans),
        ):
            rejected["same_structure"] += 1
            continue
        covered = [
            b
            for b in blocks
            if b.bbox
            and b.kind == "text"
            and b.role not in {"caption", "footnote", "header", "footer", "page_number"}
            and contained(pymupdf.Rect(b.bbox), grid.bounds) >= _MIN_COVERED_TEXT_CONTAINMENT
        ]
        if numeric_tokens([b.text for b in covered]) - new_numbers:
            rejected["covered_text_numeric_conflict"] += 1
            continue
        # Preserve the parent identifier and any original extraction text for evidence review.
        parent = (
            max(previous, key=lambda t: pymupdf.Rect(t.bbox).get_area())
            if previous
            else None
        )
        accepted += 1
        locator = (
            parent.locator
            if parent
            else f"page:{page.page_idx + 1}:table-v2:{accepted}"
        )
        filename = (
            parent.filename
            if parent
            else f"page-{page.page_idx + 1:04d}-table-v2-{accepted:03d}.csv"
        )
        members = previous + covered
        content = "\n".join(" | ".join(row) for row in grid.cells)
        table = Table(
            page.page_idx + 1,
            locator,
            tuple(grid.bounds),
            content,
            grid.cells,
            grid.header_rows,
            grid.paths,
            filename,
            _crop(native_page, grid.bounds).tobytes("png") if images else b"",
            cell_spans=grid.spans,
            value_boxes=grid.value_boxes,
            ocr_cross_checks=list(grid.ocr_cross_checks),
            original_text="\n".join(b.original_text or b.text for b in members) or None,
            requires_review=damaged_labels
            or bool(source_missing)
            or any(t.requires_review for t in previous),
        )
        at = min(
            (blocks.index(b) for b in members),
            default=next(
                (
                    i
                    for i, b in enumerate(blocks)
                    if b.bbox and b.bbox[1] > grid.bounds.y0
                ),
                len(blocks),
            ),
        )
        blocks = [b for b in blocks if b not in members]
        blocks.insert(at, table)
    if source_reconstruction:
        for header in list(blocks):
            if not isinstance(header, Table) or not header.bbox or header.header_row_count != len(header.cells):
                continue
            hbox = pymupdf.Rect(header.bbox)
            width = len(header.cells[0])
            candidates = []
            for body in blocks:
                if not isinstance(body, Table) or body is header or not body.bbox or len(body.cells) < _MIN_ADJACENT_BODY_ROWS:
                    continue
                bbox = pymupdf.Rect(body.bbox)
                if not (body.header_row_count == 1 and all(len(row) == width for row in body.cells)
                        and 0 <= bbox.y0 - hbox.y1 <= _MAX_ADJACENT_PANEL_GAP_POINTS
                        and abs(bbox.x0 - hbox.x0) <= _HEADER_ALIGNMENT_WIDTH_RATIO * hbox.width
                        and abs(bbox.x1 - hbox.x1) <= _HEADER_ALIGNMENT_WIDTH_RATIO * hbox.width):
                    continue
                first = numeric_tokens(body.cells[0])
                if sum(first.values()) >= _MIN_ADJACENT_BODY_NUMERALS and numeric_slots([body.cells[1]]) >= _MIN_ADJACENT_BODY_NUMERALS and not (first - lexical_numeric_tokens(native.within(bbox))):
                    candidates.append(body)
            if len(candidates) != 1:
                continue
            body = candidates[0]
            offset = len(header.cells)
            bounds = hbox | pymupdf.Rect(body.bbox)
            cells = header.cells + body.cells
            def shifted(mapping: dict[str, Any], separator: str = ":") -> dict[str, Any]:
                rebased = {}
                for key, value in mapping.items():
                    row, column = key.split(separator)
                    rebased[f"{int(row) + offset}{separator}{column}"] = value
                return rebased
            joined = replace(body, bbox=tuple(bounds), cells=cells, header_row_count=offset,
                             column_header_paths=header.column_header_paths,
                             text="\n".join(" | ".join(row) for row in cells),
                             cell_spans=header.cell_spans + [[r + offset, c, h, w] for r, c, h, w in body.cell_spans],
                             value_boxes={**header.value_boxes, **shifted(body.value_boxes)},
                             ocr_candidates={**header.ocr_candidates, **shifted(body.ocr_candidates)},
                             ocr_unverified_cells=header.ocr_unverified_cells + [[r + offset, c] for r, c in body.ocr_unverified_cells],
                             ocr_glyph_cells=header.ocr_glyph_cells + [[r + offset, c] for r, c in body.ocr_glyph_cells],
                             ocr_cross_checks=header.ocr_cross_checks + [{**check, "row": check["row"] + offset if isinstance(check.get("row"), int) else check.get("row")} for check in body.ocr_cross_checks],
                             cell_styles={**header.cell_styles, **shifted(body.cell_styles, ",")},
                             number_notes={**header.number_notes, **shifted(body.number_notes)},
                             original_text="\n".join(t.original_text or t.text for t in (header, body)),
                             preview=_crop(native_page, bounds).tobytes("png") if images else b"",
                             requires_review=header.requires_review or body.requires_review)
            at = min(blocks.index(header), blocks.index(body))
            blocks = [b for b in blocks if b is not header and b is not body]
            blocks.insert(at, joined)
            accepted += 1
    color_header_repairs = color_numeric_repairs = 0
    if getattr(model,"color_geometry",False):
        for index,block in enumerate(blocks):
            if not isinstance(block,Table) or block.locator in cited:
                continue
            recovered = recover_color_table(block,native,model)
            if recovered is not None:
                block = recovered
                blocks[index] = block
                color_numeric_repairs += 1
            repaired = repair_color_header(block,native)
            if repaired is not None:
                blocks[index] = repaired
                color_header_repairs += 1
        accepted += color_header_repairs+color_numeric_repairs
    processing = {
        **page.processing,
        "table_structure_v2": dict(
            model_revision=getattr(model, "revision", DEFAULT_MODEL_REVISION),
            proposals=len(proposals),
            attempted=attempted,
            accepted=accepted,
            **({"color_header_repairs": color_header_repairs,"color_numeric_repairs":color_numeric_repairs} if getattr(model,"color_geometry",False) else {}),
            rejected=dict(rejected),
            elapsed_seconds=round(perf_counter() - started, 6),
        ),
    }
    if native.nuqta and (native.nuqta.calls or native.nuqta.repairs):
        previous = processing.get("nuqta_table_ocr", {})
        calls = previous.get("calls", 0) + native.nuqta.calls
        processing["nuqta_table_ocr"] = {
            "calls": calls,
            "confirmed_cells": previous.get("confirmed_cells", 0) + native.nuqta.repairs,
            "available": native.nuqta.available,
        }
        processing["ocr_calls"] = {**processing.get("ocr_calls", {}), "nuqta_table_cells": calls}
    if not accepted:
        return replace(page, processing=processing)
    return replace(
        page,
        blocks=blocks,
        text="\n\n".join(b.text for b in blocks if b.text),
        processing=processing,
    )


def recover_units(
    model: TableStructureModel, page: pymupdf.Page, units: list[dict], plan: dict,
    *, scan_regions: list[Region] | None = None, scan_assets: Path | None = None,
) -> list[dict]:
    """Apply the identical recovery to the low-level evidence API used by extraction workers."""
    from .extract import _display_box, _unit
    from .pdf import Block, Page, Table

    blocks = []
    original = {}
    for unit in units:
        meta = unit["locatorJson"]
        bbox = _display_box(unit, page.rotation_matrix)
        if (
            not bbox
            or meta.get("kind") not in (None, "text", "paragraph_title")
            and "cells" not in meta
        ):
            continue
        locator = unit["locator"]
        fields = (page.number + 1, locator, bbox, unit["textContent"])
        if "cells" in meta:
            block = Table(
                *fields,
                meta["cells"],
                meta.get("headerRowCount", 1),
                meta.get("columnHeaderPaths", []),
                f"page-{page.number + 1:04d}-table-{len(blocks) + 1:03d}.csv",
                cell_spans=meta.get("cellSpans", []),
                value_boxes=meta.get("valueBoxes", {}),
                number_notes=meta.get("numberNotes", {}),
                cell_styles=meta.get("cellStyles", {}),
                requires_review=meta.get("requiresReview", False),
                column_header_source=meta.get("columnHeaderSource"),
                column_edges=meta.get("columnEdges", []),
                ocr_unverified_cells=meta.get("ocrUnverifiedCells", []),
                ocr_cross_checks=meta.get("ocrCrossChecks", []),
                ocr_candidates=meta.get("ocrCandidates", {}),
                ocr_glyph_cells=meta.get("ocrGlyphCells", []),
                original_text=unit.get("originalText"),
            )
        else:
            block = Block(
                *fields,
                role=meta.get("kind", ""),
                original_text=unit.get("originalText"),
            )
        original[locator] = (unit, block)
        blocks.append(block)
    result = recover_page(
        model,
        page,
        Page(page.number, "", "extracted", blocks, page.rect.width, page.rect.height),
        [],
        False,
    )
    plan["table_structure_v2"] = result.processing["table_structure_v2"]
    if result.processing.get("nuqta_table_ocr"):
        plan["nuqta_table_ocr"] = result.processing["nuqta_table_ocr"]
        plan["ocr_calls"] = {**plan.get("ocr_calls", {}), "nuqta_table_cells": result.processing["nuqta_table_ocr"]["calls"]}
    if scan_regions is not None and scan_assets:
        from .scanned_tables import recover_scanned_tables

        result = recover_scanned_tables(page, result, scan_regions, scan_assets, False)
        if result.processing.get("scanned_tables"):
            plan["scanned_tables"] = result.processing["scanned_tables"]
        if result.processing.get("nuqta_table_ocr"):
            plan["nuqta_table_ocr"] = result.processing["nuqta_table_ocr"]
            plan["ocr_calls"] = {**plan.get("ocr_calls", {}),
                                 "nuqta_table_cells": result.processing["nuqta_table_ocr"]["calls"]}
    if not plan["table_structure_v2"]["accepted"] and not plan.get("scanned_tables"):
        return units
    output = []
    by_locator = {b.locator: b for b in result.blocks}
    for unit in units:
        locator = unit["locator"]
        if locator not in original:
            output.append(unit)
            continue
        block = by_locator.pop(locator, None)
        if block is None:
            continue
        if block is original[locator][1]:
            output.append(unit)
        else:
            assert isinstance(block, Table)
            output.append(_grid_unit(block, unit))
    output.extend(
        _grid_unit(
            b,
            _unit(
                b.locator,
                b.locator,
                b.text,
                extraction_method="s3dyeh-table-structure-v2",
                page=page.number + 1,
                bounds=list(b.bbox),
            ),
        )
        for b in by_locator.values()
        if isinstance(b, Table)
    )
    return output


def _grid_unit(table: Table, unit: dict) -> dict:
    meta = dict(unit["locatorJson"])
    for key in (
        "positionedHeader",
        "positionedBody",
        "valueBoxes",
        "cellStyles",
        "numberNotes",
    ):
        meta.pop(key, None)
    meta.update(
        bbox=list(table.bbox),
        cells=table.cells,
        headerRowCount=table.header_row_count,
        columnHeaderPaths=table.column_header_paths,
        cellSpans=table.cell_spans,
        valueBoxes=table.value_boxes,
        requiresReview=table.requires_review,
    )
    if table.cell_styles:
        meta["cellStyles"] = table.cell_styles
    if table.number_notes:
        meta["numberNotes"] = table.number_notes
    if table.column_header_source:
        meta["columnHeaderSource"] = table.column_header_source
    if table.column_edges:
        meta["columnEdges"] = table.column_edges
    if table.ocr_unverified_cells:
        meta["ocrUnverifiedCells"] = table.ocr_unverified_cells
    if table.ocr_cross_checks:
        meta["ocrCrossChecks"] = table.ocr_cross_checks
    if table.ocr_candidates:
        meta["ocrCandidates"] = table.ocr_candidates
    if table.ocr_glyph_cells:
        meta["ocrGlyphCells"] = table.ocr_glyph_cells
    return {
        **unit,
        "textContent": table.text,
        "originalText": table.original_text,
        "locatorJson": meta,
        "extractionMethod": "s3dyeh-table-structure-scanned" if ":scanned-table:" in table.locator else "s3dyeh-table-structure-v2",
    }


def reconcile_scan_units(units: list[dict]) -> list[dict]:
    from .pdf import Page, Table
    from .scanned_tables import reconcile_scanned_editions

    by_page = defaultdict(list)
    original = {}
    for unit in units:
        meta = unit["locatorJson"]
        if not meta.get("columnEdges") or ":scanned-table:" not in unit["locator"]:
            continue
        table = Table(meta["page"], unit["locator"], tuple(meta["bbox"]), unit["textContent"], meta["cells"],
                      meta.get("headerRowCount", 1), meta.get("columnHeaderPaths", []), "scanned.csv",
                      value_boxes=meta.get("valueBoxes", {}), requires_review=meta.get("requiresReview", False),
                      column_header_source=meta.get("columnHeaderSource"), column_edges=meta["columnEdges"],
                      ocr_unverified_cells=meta.get("ocrUnverifiedCells", []), ocr_cross_checks=meta.get("ocrCrossChecks", []),
                      ocr_candidates=meta.get("ocrCandidates", {}), ocr_glyph_cells=meta.get("ocrGlyphCells", []))
        original[table.locator] = table
        by_page[table.page_number].append(table)
    if not by_page:
        return units
    pages = [Page(number - 1, "", "needs_ocr", blocks) for number, blocks in by_page.items()]
    changed = {table.locator: table for page in reconcile_scanned_editions(pages) for table in page.tables
               if table != original[table.locator]}
    return [_grid_unit(changed[unit["locator"]], unit) if unit["locator"] in changed else unit for unit in units]
