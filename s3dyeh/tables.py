"""Recover collapsed statistical table columns from positioned native PDF words."""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from decimal import Decimal
from itertools import pairwise
from typing import TYPE_CHECKING

from . import defaults
from .cell_assignment import assign_cells
from .defaults import PERCENT
from .digits import numeric_literal
from .ligatures import restore_arabic_word_ligatures
from .resources import VOCABULARY, YEAR_PATTERN

# Extraction tolerances and evidence requirements.
_COMPARISON_CARD_SOURCE_ROWS = 2
_CARD_PAIR_TOKEN_COUNT = 2
_MIN_NATIVE_NUMBER_BODY_ROWS = 2
_MIN_NATIVE_NUMBER_CHANGES = 2
_DETACHED_BODY_SOURCE_COLUMNS = 3
_MIN_PACKED_NUMERIC_CELL_TOKENS = 2
_MIN_DENSE_STATISTICAL_ROWS = 2
_MIN_SPLIT_YEAR_LABELS = 2
_MIN_MULTILEVEL_HEADER_BANDS = 2
_MIN_REPEATED_HEADER_SUPPORT_ROWS = 2
_SPLIT_EDGE_HEADER_COLUMNS = 2
_MAX_SPLIT_HEADER_BASELINE_DELTA_POINTS = 2
_MAX_SIDE_LABEL_BODY_COLUMNS = 2
_MIN_NUMBERED_LABEL_ROW_SPAN = 2
_PARALLEL_NUMBERED_LABEL_SIDES = 2
_MAX_DETACHED_HEADER_EDGE_DELTA_POINTS = 2
_FOUR_COLUMN_HEADER_BOUNDARY_COUNT = 5
_MISSING_DIVIDER_HEADER_COLUMNS = 2
_DETACHED_TAIL_ROWS = 2
_MIN_DENSE_DETACHED_ROWS = 2
_MIN_DETACHED_LABEL_ROW_SPAN = 2
_MIN_PACKED_ROW_LABEL_TOKENS = 2
_DETACHED_LABEL_REPAIR_PAIR_COUNT = 2
_NUMERIC_PANEL_OFFSET_WITH_SIDE_LABEL = 2
_PARALLEL_NUMERIC_PANEL_AXES = 2
_MIN_MONTHLY_PANEL_BODY_COLUMNS = 2
_MONTHLY_PANEL_WITHOUT_TRAILING_LABEL_COLUMNS = 2
_MONTHLY_PANEL_WITH_TRAILING_LABEL_COLUMNS = 3
_MIN_MONTHLY_PANEL_MATCHED_ROWS = 2
_YEAR_PAIR_HEADER_ROWS = 2
_YEAR_PAIR_NUMERIC_VALUES = 4
_MIN_PARALLEL_HEADER_WORDS = 2
_MAX_PARALLEL_HEADER_REPAIR_ROWS = 3
_UNRULED_ANNUAL_BODY_COLUMNS = 2
_COMPLETE_PANEL_BODY_COLUMNS = 3
_MIN_COMPLETE_PANEL_HEADER_ROWS = 2
_MIN_NESTED_HEADER_YEAR_LABELS = 2
_MIN_PACKED_HEADER_YEAR_LABELS = 2
_MIN_UNRESOLVED_EMPTY_COLUMNS = 2
_MAX_REPAIRED_EDGE_DELTA_POINTS = 2
_MAX_GRID_STUB_EDGE_DELTA_POINTS = 2
_MIN_COLLAPSED_TABLE_ROWS = 3
_MAX_PRECEDING_FRAGMENT_ROWS = 3
_MIN_COLLAPSED_ROW_TOKENS = 3
_MAX_JOINED_ROW_BASELINE_DELTA_POINTS = 3
_MIN_PAIRED_HEADER_BODY_MATCHES = 3
_MIN_DETACHED_BODY_ROWS = 3
_MAX_REPAIR_HEADER_ROWS = 3
_MIN_DETACHED_HEADER_COLUMNS = 3
_MIN_FOLLOWING_PANEL_ROWS = 3
_WORD_LINE_BASELINE_TOLERANCE_POINTS = 3
_MIN_OCCUPIED_GRID_VALUES = 3
_MIN_DETACHED_COLUMNS = 5
_MAX_DETACHED_HEADER_ROWS = 4
_MIN_REPAIR_HEADER_COLUMNS = 4
_MAX_REPAIR_BODY_COLUMNS = 5
_MIN_HEADER_REPAIR_WIDTH = 5
_MIN_YEAR_PAIR_GRID_ROWS = 5
_YEAR_PAIR_SOURCE_COLUMNS = 5
_MIN_RECOVERED_GRID_COLUMNS = 5
_MIN_RECOVERED_ROW_HITS = 4
_MAX_RECOVERED_YEAR_EDGE_DELTA_POINTS = 5
_MAX_RECOVERED_YEAR_BASELINE_DELTA_POINTS = 3
_MAX_RECOVERED_HEADING_BASELINE_DELTA_POINTS = 4
_MIN_HEADER_RECOVERY_GRID_ROWS = 4
_MIN_MERGED_HEADER_COLUMNS = 5
_MIN_RECOVERED_RAW_VALUES = 4
_MIN_RECOVERED_BODY_ROWS = 4
_MIN_MEASURE_BODY_ROWS = 5

_MAX_LABEL_SIDE_GAP_POINTS = 8
_MAX_PANEL_GAP_POINTS = 6
_MIN_PANEL_COLUMNS = 6
_MIN_GRID_ROW_COUNT = 6
_MAX_AXIS_GAP_POINTS = 6
_MIN_HEADER_COLUMNS = 6
_MIN_RECOVERED_GRID_ROWS = 7
_MIN_ANCHOR_GAP_POINTS = 8
_MAX_FOOTER_GAP_POINTS = 12
_MIN_GRID_BODY_ROWS = 9
_MIN_VERTICAL_CELL_WORD_OVERLAP = 0.7
_MAX_NESTED_HEADER_WIDTH_RATIO = 0.93
_ANCHOR_COLUMN_TOLERANCE_RATIO = 0.28


_MAX_DETACHED_COLUMNS = 32
_MAX_DETACHED_LABEL_LENGTH = 80
_BOTTOM_TEXT_TOLERANCE = 0.8
_OVERFLOW_SEARCH_WIDTH = 32
_LONG_CAPTION_LENGTH = 30
_MIN_SUPERSCRIPT_RISE = 1.5
_MAX_SUPERSCRIPT_RISE = 7
_MAX_SUPERSCRIPT_GAP = 18
_MAX_MONTH_AXIS_GAP = 20
_MIN_STAMP_GAP = 12
_STAMP_TOLERANCE_RATIO = 0.4
_PANEL_ALIGNMENT_TOLERANCE = 12
_SIDE_HEADING_SEARCH_HEIGHT = 52

if TYPE_CHECKING:
    from pymupdf import Page

Bounds = tuple[float, float, float, float]
_YEAR = re.compile(r"(?:\(\d{1,2}\))?(" + YEAR_PATTERN + r")(?:\(\d{1,2}\))?")
_NUMERIC = re.compile(r"[+\-\u2212]?(?:\d{1,3}(?:[,\u066c]\d{3})+|\d+)(?:[.\u066b]\d+)?[%\u066a]?")
_NO_VALUE = frozenset(VOCABULARY["missing_markers"])
_MONTHS = tuple(VOCABULARY["months_short"])
_FULL_MONTHS = tuple(VOCABULARY["months"])
_MONTH_COUNT = len(_FULL_MONTHS)
_MONTHS_AND_TOTAL = _MONTH_COUNT + 1
_MONTH_UNIT_TERMS = frozenset(VOCABULARY["monthly_units"])
_MONTH_MISSING = re.compile(r"[-–—ـ]+")
_COUNT_HEADING = frozenset(VOCABULARY["count_labels"])
_TABLE_NOTE = re.compile(VOCABULARY["table_note_pattern"], re.I)
_MIN_YEARS = 3
_MIN_DATA_ROWS = 3
_MIN_ROW_VALUES = 2
_MIN_GROUP_YEARS = 2
_MIN_COLUMN_GROUPS = 2
_GROUP_HEADER_BANDS = 2
_MAX_HEADER_BANDS = 3
_MAX_HEADER_GAP = 28
_TABLE_EDGE_TOLERANCE = 6
_ROW_EDGE_TOLERANCE = 1
_MIN_YEAR_COLUMN_WIDTH = 12
_MAX_YEAR_WIDTH_RATIO = 1.6
_MIN_PERIOD_PANELS = 2
_MAX_CAPTION_WORDS = 24
_MAX_MERGED_HEADER_COLUMNS = 40
_MAX_MERGED_HEADER_LEVELS = 6
_DEMOGRAPHIC_COLUMNS = ("total", "female", "male")
_DEMOGRAPHIC_ALIASES = VOCABULARY["demographic_aliases"]


@dataclass(frozen=True)
class PdfGrid:
    bounds: Bounds
    row_tops: tuple[float, ...]
    cells: list[list[str]]
    parent_cells: tuple[Bounds | None, ...] = ()
    row_cells: tuple[tuple[Bounds | None, ...], ...] = ()

    def spans(self, cells: list[list[str]]) -> list[list[int]]:
        """Return [row, column, row count, column count] from actual drawn cell edges."""
        starts = sorted({cell[0] for row in self.row_cells for cell in row if cell})
        if len(self.row_cells) != len(self.row_tops) or len(cells) != len(self.row_cells):
            return []
        if any(len(row) != len(starts) for row in (*self.row_cells, *cells)):
            return []
        spans = []
        for i, row in enumerate(self.row_cells):
            for j, cell in enumerate(row):
                if not cell:
                    continue
                bottom = bisect_left(self.row_tops, cell[3] - defaults.CELL_EDGE_EPSILON)
                end = bisect_left(starts, cell[2] - defaults.CELL_EDGE_EPSILON)
                if bottom <= i or end <= j or (bottom == i + 1 and end == j + 1):
                    continue
                # Recovered statistical columns may split one wide body cell.
                if all(
                    self.row_cells[r][c] is None and not cells[r][c]
                    for r in range(i, bottom)
                    for c in range(j, end)
                    if (r, c) != (i, j)
                ):
                    spans.append([i, j, bottom - i, end - j])
        return spans


@dataclass(frozen=True)
class StatisticalGrid:
    grid_indices: tuple[int, ...]
    bounds: Bounds
    cells: list[list[str]]
    header_rows: int
    cover_contiguous_bounds: bool = False
    column_header_paths: list[list[str]] | None = None
    cell_spans: list[list[int]] | None = None
    coverage_bounds: tuple[Bounds, ...] = ()
    extraction_method: str = ""


def comparison_card(index: int, grid: PdfGrid) -> StatisticalGrid | None:
    """Recover a framed metric with two explicit year/value pairs and a printed change."""
    if len(grid.cells) != _COMPARISON_CARD_SOURCE_ROWS or any(len(row) != 1 for row in grid.cells):
        return None
    title = " ".join(grid.cells[0][0].split())
    lines = [line.strip() for line in grid.cells[1][0].splitlines() if line.strip()]
    if not any(char.isalpha() for char in title) or len(lines) not in {4, 5}:
        return None
    unit, first, change, *second = lines
    if not any(char.isalpha() for char in unit) or any(char.isdigit() for char in unit):
        return None
    first_pair = _card_pair(first)
    second_pair = _card_pair(" ".join(second))
    if first_pair is None or second_pair is None:
        return None
    (later, later_value), (earlier, earlier_value) = sorted(
        (first_pair, second_pair), key=lambda pair: int(pair[0]), reverse=True
    )
    if int(later) - int(earlier) != 1:
        return None
    change = numeric_literal("".join(change.split()))
    if change.count("%") != 1 or "%" not in (change[:1], change[-1:]):
        return None
    printed = change.strip("%")
    if not re.fullmatch(r"[+\-]?\d+(?:\.\d+)?", printed):
        return None
    if not matches_reported_change(later_value, earlier_value, printed):
        return None
    is_arabic = bool(re.search(r"[\u0621-\u064a]", title))
    year_label, change_label = ("السنة", "مقدار التغير المنشور") if is_arabic else ("Year", "Reported change magnitude")
    headers = [year_label, f"{title} ({unit})", change_label]
    cells = [headers, [later, later_value, f"{printed}%"], [earlier, earlier_value, ""]]
    return StatisticalGrid((index,), grid.bounds, cells, 1)


def matches_reported_change(later: str, earlier: str, printed: str) -> bool:
    """Check a printed change at its own precision without deriving a value for release."""
    base = Decimal(numeric_literal(earlier).replace(",", ""))
    if base <= 0:
        return False
    rate = Decimal(printed)
    observed = (Decimal(numeric_literal(later).replace(",", "")) - base) * PERCENT / base
    tolerance = Decimal("0.5") * Decimal(10) ** rate.as_tuple().exponent
    # The sign may be drawn as an arrow. The source still provides the magnitude.
    return abs(abs(observed) - abs(rate)) <= tolerance


def _card_pair(line: str) -> tuple[str, str] | None:
    tokens = line.split()
    if len(tokens) != _CARD_PAIR_TOKEN_COUNT:
        return None
    year, value = tokens if re.fullmatch(YEAR_PATTERN, tokens[0]) else tokens[::-1]
    if not re.fullmatch(YEAR_PATTERN, year) or re.fullmatch(YEAR_PATTERN, value):
        return None
    if re.fullmatch(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", numeric_literal(value)):
        return year, value
    return None


@dataclass(frozen=True)
class _PositionedWord:
    x: float
    y: float
    text: str
    bounds: Bounds | None = None


def _display_words(page: Page, origin: tuple[float, float]) -> list[_PositionedWord]:
    import pymupdf

    x_origin, y_origin = origin
    matrix = page.rotation_matrix
    flags = pymupdf.TEXTFLAGS_WORDS & ~pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE
    text_page = page.get_textpage(flags=flags)
    words = text_page.extractWORDS()
    corrected = restore_arabic_word_ligatures(page, text_page, words)
    positioned = []
    for x0, y0, x1, y1, text, block, line, number in words:
        box = pymupdf.Rect(x0, y0, x1, y1) * matrix
        bounds = box.x0 + x_origin, box.y0 + y_origin, box.x1 + x_origin, box.y1 + y_origin
        positioned.append(_PositionedWord(
            (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2,
            corrected.get((block, line, number), text), bounds,
        ))
    return positioned


def restore_native_numbers(
    grid: PdfGrid, header_rows: int, words: list[_PositionedWord]
) -> list[list[str]] | None:
    """Repair omitted glyphs using complete words from the same physical cell."""
    if (
        len(grid.cells) - header_rows < _MIN_NATIVE_NUMBER_BODY_ROWS
        or len(grid.row_tops) != len(grid.cells)
        or len(grid.row_cells) != len(grid.cells)
        or any(len(row) != len(boxes) for row, boxes in zip(grid.cells, grid.row_cells, strict=True))
    ):
        return None
    changes = []
    confirmed = 0
    for r, band in enumerate(_row_words(grid, words)):
        if r < header_rows:
            continue
        for c, (raw, box) in enumerate(zip(grid.cells[r], grid.row_cells[r], strict=True)):
            fragment = numeric_literal("".join(raw.split()))
            if not box or not re.fullmatch(r"[+\-]?[\d,.]+%?", fragment) or not any(ch.isdecimal() for ch in fragment):
                continue
            inside = [word for word in band if _in_cell(word, box)]
            if len(inside) != 1 or not inside[0].bounds:
                continue
            word = inside[0]
            value = numeric_literal(word.text)
            if not _NUMERIC.fullmatch(value):
                continue
            left, top, right, bottom = word.bounds
            # The font's line box can extend past a tight horizontal rule.
            # The word center and most of its height must still be in this row.
            overlap = min(bottom, box[3]) - max(top, box[1])
            if not (box[0] <= left and right <= box[2] and bottom > top and overlap >= _MIN_VERTICAL_CELL_WORD_OVERLAP * (bottom - top)):
                continue
            if value == fragment:
                confirmed += 1
                if raw.strip() != word.text and len(raw.split()) > 1:
                    changes.append((r, c, word.text))
                continue
            # Only restore lost characters. A different sign or an exchanged
            # digit can indicate a displaced value or conflicting text layers.
            if fragment.startswith(("+", "-")) != value.startswith(("+", "-")):
                continue
            remaining = iter(value)
            if len(value) > len(fragment) and all(ch in remaining for ch in fragment):
                changes.append((r, c, word.text))
    if len(changes) < _MIN_NATIVE_NUMBER_CHANGES or not confirmed:
        return None
    cells = [row.copy() for row in grid.cells]
    for row, column, value in changes:
        cells[row][column] = value
    return cells


def _row_words(grid: PdfGrid, words: list[_PositionedWord]) -> list[list[_PositionedWord]]:
    left, _, right, bottom = grid.bounds
    rows: list[list[_PositionedWord]] = [[] for _ in grid.row_tops]
    for word in words:
        if left <= word.x <= right and grid.row_tops[0] <= word.y < bottom:
            row = bisect_right(grid.row_tops, word.y) - 1
            rows[row].append(word)
    return rows


def _year_columns(words: list[_PositionedWord]) -> list[float]:
    matches = []
    for word in words:
        year = _YEAR.fullmatch(unicodedata.normalize("NFKC", word.text))
        if year:
            matches.append((word.x, int(year[1])))
    matches.sort()
    if len(matches) < _MIN_YEARS:
        return []
    steps = {right[1] - left[1] for left, right in pairwise(matches)}
    if steps not in ({1}, {-1}):
        return []
    centers = [x for x, _ in matches]
    widths = [right - left for left, right in pairwise(centers)]
    if min(widths) < _MIN_YEAR_COLUMN_WIDTH or max(widths) > min(widths) * _MAX_YEAR_WIDTH_RATIO:
        return []
    return [
        centers[0] - widths[0] / 2,
        *((left + right) / 2 for left, right in pairwise(centers)),
        centers[-1] + widths[-1] / 2,
    ]


def _columns(words: list[_PositionedWord], boundaries: list[float]) -> list[str]:
    columns: list[list[str]] = [[] for _ in range(len(boundaries) + 1)]
    for word in words:
        columns[bisect_right(boundaries, word.x)].append(word.text)
    return [" ".join(column) for column in columns]


def _month_columns(words: list[_PositionedWord]) -> list[float]:
    months = sorted(
        (word for word in words if word.text.casefold().rstrip(".") in _MONTHS),
        key=lambda word: word.x,
    )
    names = tuple(word.text.casefold().rstrip(".") for word in months)
    if names not in (_MONTHS, _MONTHS[::-1]):
        return []
    centers = [word.x for word in months]
    widths = [right - left for left, right in pairwise(centers)]
    if min(widths) < _MIN_YEAR_COLUMN_WIDTH or max(widths) > min(widths) * _MAX_YEAR_WIDTH_RATIO:
        return []
    return [
        centers[0] - widths[0] / 2,
        *((left + right) / 2 for left, right in pairwise(centers)),
        centers[-1] + widths[-1] / 2,
    ]


def _monthly_grid(index: int, grid: PdfGrid, bands: list[list[_PositionedWord]]) -> StatisticalGrid | None:
    for header_index, band in enumerate(bands[:_MAX_HEADER_BANDS]):
        boundaries = _month_columns(band)
        if not boundaries or not _collapsed_rows(grid.cells[header_index + 1 :], len(_MONTHS) + 2):
            continue
        header = [_columns(row, boundaries) for row in bands[: header_index + 1] if row]
        body = [row for row in bands[header_index + 1 :] if row]
        if body and all(word.text.casefold().strip("().") in _MONTH_UNIT_TERMS for word in body[0]):
            header.append(_columns(body.pop(0), boundaries))
        rows = [_columns(row, boundaries) for row in body]
        if len(rows) < _MIN_DATA_ROWS or any(
            not (row[0] or row[-1])
            or any(not (_NUMERIC.fullmatch(value) or _MONTH_MISSING.fullmatch(value)) for value in row[1:-1])
            for row in rows
        ):
            continue
        return StatisticalGrid((index,), grid.bounds, [*header, *rows], len(header))
    return None


def _body_rows(bands: list[list[_PositionedWord]], boundaries: list[float]) -> list[list[str]] | None:
    rows = []
    data_rows = 0
    for words in bands:
        if not words:
            continue
        row = _columns(words, boundaries)
        values = [value for value in row[1:-1] if value]
        if not row[0] and not row[-1]:
            return None
        if any(not _NUMERIC.fullmatch(value) and value not in _NO_VALUE for value in values):
            return None
        if sum(bool(_NUMERIC.fullmatch(value)) for value in values) >= _MIN_ROW_VALUES:
            data_rows += 1
        rows.append(row)
    return rows if data_rows >= _MIN_DATA_ROWS else None


def _collapsed_rows(cells: list[list[str]], expected_columns: int) -> bool:
    return any(
        len(row) != expected_columns
        or any(
            len(parts) > 1 and all(_NUMERIC.fullmatch(part) for part in parts)
            for cell in row
            if (parts := cell.split())
        )
        for row in cells
    )


def _following_grid(first: PdfGrid, second: PdfGrid) -> bool:
    first_left, _, first_right, first_bottom = first.bounds
    second_left, second_top, second_right, _ = second.bounds
    return (
        0 <= second_top - first_bottom <= _MAX_HEADER_GAP
        and abs(first_left - second_left) <= _TABLE_EDGE_TOLERANCE
        and abs(first_right - second_right) <= _TABLE_EDGE_TOLERANCE
    )


def align_statistical_bands(units: list[dict], grids: list[PdfGrid], words: list[_PositionedWord]) -> list[dict]:
    """Use native word centers when apparent row boundaries split printed numbers."""
    result = []
    for unit in units:
        i = int(unit["locator"].rsplit(":", 1)[1])
        meta = unit["locatorJson"]
        cells = meta["cells"]
        if i >= len(grids) or len(cells) < _MIN_COLLAPSED_TABLE_ROWS or not _collapsed_rows(cells, len(cells[0])):
            result.append(unit)
            continue
        grid = grids[i]
        detached = (
            len(cells[0]) == _DETACHED_BODY_SOURCE_COLUMNS
            and i > 0
            and result
            and result[-1]["locator"].endswith(f":table:{i - 1}")
            and _following_grid(grids[i - 1], grid)
            and len(grids[i - 1].cells) <= _MAX_PRECEDING_FRAGMENT_ROWS
        )
        header = grids[i - 1] if detached else grid
        labels = result[-1]["locatorJson"] if detached else meta
        width = len(labels["cells"][0])
        edges = sorted({v for row in header.row_cells for box in row if box for v in (box[0], box[2])})
        if (
            not _MIN_DETACHED_COLUMNS <= width <= _MAX_DETACHED_COLUMNS
            or len(edges) != width + 1
            or len(cells) != len(grid.row_tops)
            or any(len(row) != (3 if detached else width) for row in cells)
            or len(cells) != len(grid.cells)
            or len(labels["cells"]) != len(header.cells)
        ):
            result.append(unit)
            continue
        if not any(_YEAR.fullmatch(unicodedata.normalize("NFKC", w.text)) for w in words if _in_cell(w, header.bounds)):
            result.append(unit)
            continue
        bands = _row_words(grid, words)
        start = 0 if detached else meta["headerRowCount"]
        if not detached:
            for offset in range(start, min(6, len(cells))):
                if any(
                    len(cell.split()) >= _MIN_PACKED_NUMERIC_CELL_TOKENS and all(_NUMERIC.fullmatch(t) for t in cell.split())
                    for cell in cells[offset][1:-1]
                ):
                    break
                if any(_YEAR.fullmatch(w.text) for w in bands[offset]) or (
                    not any(_NUMERIC.fullmatch(w.text) for w in bands[offset])
                    and any(_YEAR.fullmatch(w.text) for band in bands[offset + 1 : 5] for w in band)
                ):
                    start = offset + 1
            if start > 1:
                while start < min(6, len(cells)) and not any(_NUMERIC.fullmatch(w.text) for w in bands[start]):
                    start += 1
        rows = cells[:start]
        dense = 0
        for values, band in zip(cells[start:], bands[start:], strict=True):
            if not detached and not any(values[1:]) and _is_table_note(band):
                rows.append(values)
                continue
            if not detached and not any(values[1:]) and len(values[0]) > _MAX_DETACHED_LABEL_LENGTH:
                rows.append(values)
                continue
            middle = [""] * (width - 2)
            for word in band:
                col = bisect_right(edges, word.x) - 1
                if not 1 <= col < width - 1:
                    continue
                if middle[col - 1] or not (
                    _NUMERIC.fullmatch(word.text) or _MONTH_MISSING.fullmatch(word.text) or word.text in _NO_VALUE
                ):
                    break
                middle[col - 1] = word.text
            else:
                if all(middle):
                    dense += 1
                old = " ".join(values[1:-1]).split()
                if old and not any(middle) and not all(t in {w.text for w in bands[len(rows) - 1]} for t in old):
                    break
                if any(not (_NUMERIC.fullmatch(t) or _MONTH_MISSING.fullmatch(t) or t in _NO_VALUE) for t in old):
                    if not detached or not all(middle):
                        break
                rows.append([values[0], *middle, values[-1]])
                continue
            break
        if dense < _MIN_DENSE_STATISTICAL_ROWS or len(rows) != len(cells):
            result.append(unit)
            continue
        if detached:
            unit = result.pop()
            labels["headerRowCount"] = len(labels["cells"])
            _fix_split_years(labels["cells"], header, words, edges)
            labels["cells"].extend(rows)
            labels["bbox"][3] = meta["bbox"][3]
        else:
            _fix_split_years(rows[:start], header, words, edges)
            labels["cells"] = rows
            labels["headerRowCount"] = start
            if "cellSpans" in labels:
                labels["cellSpans"] = grid.spans(rows)
        unit["textContent"] = "\n".join(" | ".join(row) for row in labels["cells"] if any(row))
        unit["extractionMethod"] = "s3dyeh-positioned-grid"
        result.append(unit)
    return result


def _fix_split_years(cells: list[list[str]], header: PdfGrid, words: list[_PositionedWord], edges: list[float]) -> None:
    """Recover a group heading that straddles two ruled columns."""
    bands = _row_words(header, words)
    for i, band in enumerate(bands[: len(cells) - 1]):
        years = sorted((w.x, w.text) for w in band if _YEAR.fullmatch(unicodedata.normalize("NFKC", w.text)))
        if len(years) < _MIN_SPLIT_YEAR_LABELS or 2 * len(years) != len(edges) - 3 or any(cells[i][1:-1]):
            continue
        if not all(edges[1 + j * 2] < x < edges[3 + j * 2] for j, (x, _) in enumerate(years)):
            continue
        subheads = []
        for left, right in pairwise(edges[1:-1]):
            parts = [w.text for w in bands[i + 1] if left <= w.x < right]
            if not parts or any(t.isdecimal() for t in parts):
                break
            subheads.append(
                unicodedata.normalize(
                    "NFKC",
                    "".join(t for t in parts if not t.isascii()) + "\n" + " ".join(t for t in parts if t.isascii()),
                ).strip()
            )
        if len(subheads) == len(edges) - 3:
            cells[i][1:-1] = [v for _, year in years for v in (year, "")]
            cells[i + 1][1:-1] = subheads


def _detached_annual_grid_before_full_width_panel(
    index: int, header: PdfGrid, body: PdfGrid, words: list[_PositionedWord]
) -> StatisticalGrid | None:
    """Recover an annual table whose final ruled row also encloses an independent panel."""
    if len(header.row_tops) != 1 or not body.row_cells or not _following_grid(header, body):
        return None
    panel = [cell for cell in body.row_cells[-1] if cell is not None]
    if len(panel) != 1 or panel[0] != (
        body.bounds[0],
        body.row_tops[-1],
        body.bounds[2],
        body.bounds[3],
    ):
        return None
    columns = sorted(cell for cell in header.parent_cells if cell is not None)
    if len(columns) < _MIN_YEARS + 2 or any(
        abs(left[2] - right[0]) > _ROW_EDGE_TOLERANCE for left, right in pairwise(columns)
    ):
        return None

    boundaries = [cell[0] for cell in columns[1:]]
    heading = _columns(_row_words(header, words)[0], boundaries)
    if not (heading[0] or heading[-1]) or not all(
        _YEAR.fullmatch(unicodedata.normalize("NFKC", label)) for label in heading[1:-1]
    ):
        return None
    source_rows = body.cells[:-1]
    if not _collapsed_rows(source_rows, len(heading)):
        return None
    data = _body_rows(_row_words(body, words)[:-1], boundaries)
    if (
        data is None
        or len(data) != len(source_rows)
        or any(
            [token for cell in original[1:-1] for token in cell.split()] != [value for value in row[1:-1] if value]
            for original, row in zip(source_rows, data, strict=True)
        )
    ):
        return None

    gap_words = [
        word
        for word in words
        if header.bounds[0] <= word.x <= header.bounds[2] and header.bounds[3] <= word.y < body.bounds[1]
    ]
    if len(gap_words) > _MAX_CAPTION_WORDS:
        return None
    qualifier = [_columns(gap_words, boundaries)] if gap_words else []
    return StatisticalGrid(
        (index, index + 1),
        (header.bounds[0], header.bounds[1], header.bounds[2], panel[0][1]),
        [heading, *qualifier, *data],
        1 + len(qualifier),
        cover_contiguous_bounds=True,
    )


def _monthly_year_grid(index: int, grids: list[PdfGrid], words: list[_PositionedWord]) -> StatisticalGrid | None:
    # A unit strip can separate two header bands from the calendar rows in the PDF ruling.
    header = grids[index]
    if (
        len(header.row_tops) != _GROUP_HEADER_BANDS
        or len(header.row_cells) != _GROUP_HEADER_BANDS
        or index + 1 >= len(grids)
    ):
        return None
    body = grids[index + 1]
    if len(body.row_tops) not in (len(_MONTHS), len(_MONTHS) + 1) or not _following_grid(header, body):
        return None

    parents = sorted(cell for cell in header.parent_cells if cell is not None)
    children = sorted(cell for cell in header.row_cells[1] if cell is not None)
    if (
        len(parents) < _MIN_GROUP_YEARS + 2
        or not children
        or abs(parents[0][2] - children[0][0]) > _ROW_EDGE_TOLERANCE
        or abs(parents[-1][0] - children[-1][2]) > _ROW_EDGE_TOLERANCE
        or any(
            abs(left[2] - right[0]) > _ROW_EDGE_TOLERANCE
            for cells in (parents, children)
            for left, right in pairwise(cells)
        )
        or not _collapsed_rows(body.cells, len(children) + 2)
    ):
        return None

    first, second = _row_words(header, words)
    boundaries = [*(cell[0] for cell in children), children[-1][2]]
    left, *_, right = _columns([*first, *second], boundaries)
    month_columns = [column for column, label in ((0, left), (-1, right)) if label.casefold() == "months"]
    if len(month_columns) != 1:
        return None
    fields = _columns(second, boundaries)
    groups: list[tuple[str, ...]] = []
    years: list[int] = []
    headings = [left]
    for parent in parents[1:-1]:
        upper = [word.text for word in first if _in_cell(word, parent)]
        if len(upper) != 1 or not (year := _YEAR.fullmatch(unicodedata.normalize("NFKC", upper[0]))):
            return None
        group = tuple(
            " ".join(sorted(unicodedata.normalize("NFKC", field).casefold().split()))
            for cell, field in zip(children, fields[1:-1], strict=True)
            if parent[0] - _ROW_EDGE_TOLERANCE <= cell[0] and cell[2] <= parent[2] + _ROW_EDGE_TOLERANCE
        )
        if len(group) < _MIN_ROW_VALUES or any(not any(character.isalpha() for character in field) for field in group):
            return None
        groups.append(group)
        years.append(int(year[1]))
        headings.extend([upper[0]] * len(group))
    if (
        len(headings) != len(boundaries)
        or len(set(groups)) != 1
        or {right_year - left_year for left_year, right_year in pairwise(years)} not in ({1}, {-1})
    ):
        return None

    data = _body_rows(_row_words(body, words), boundaries)
    if data is None or len(data) != len(body.row_tops) or any(not all(row[1:-1]) for row in data):
        return None
    labels = [row[month_columns[0]].casefold().rstrip(".") for row in data]
    if any(
        label not in (short, full)
        for label, short, full in zip(labels[: len(_MONTHS)], _MONTHS, _FULL_MONTHS, strict=True)
    ) or (len(labels) > len(_MONTHS) and labels[-1] not in tuple(VOCABULARY["english_totals"])):
        return None
    return StatisticalGrid(
        (index, index + 1),
        (header.bounds[0], header.bounds[1], header.bounds[2], body.bounds[3]),
        [[*headings, right], ["", *fields[1:-1], ""], *data],
        _GROUP_HEADER_BANDS,
    )


def _aligned_side_labels(main: PdfGrid, candidate: PdfGrid, data_top: float) -> bool:
    return (
        0 <= candidate.bounds[0] - main.bounds[2] <= _TABLE_EDGE_TOLERANCE
        and abs(candidate.bounds[1] - data_top) <= _ROW_EDGE_TOLERANCE
        and candidate.bounds[3] <= main.bounds[3] + _ROW_EDGE_TOLERANCE
        and all(len(row) == 1 for row in candidate.cells)
        and all(any(abs(y - start) <= _ROW_EDGE_TOLERANCE for start in main.row_tops) for y in candidate.row_tops)
    )


def _demographic_grid(index: int, grids: list[PdfGrid], words: list[_PositionedWord]) -> StatisticalGrid | None:
    # A detached demographic header repeats the same sex columns under each population.
    header = grids[index]
    if len(header.row_tops) != _GROUP_HEADER_BANDS or index + 2 >= len(grids):
        return None
    body, labels = grids[index + 1 : index + 3]
    if not _following_grid(header, body) or not _aligned_side_labels(body, labels, body.bounds[1]):
        return None
    first, second = _row_words(header, words)
    headings: list[str] = []
    column_starts: list[float] = []
    groups = 0
    for bounds in header.parent_cells:
        if bounds is None:
            continue
        left, _, right, _ = bounds
        upper = [word for word in first if left <= word.x < right]
        lower = [word for word in second if left <= word.x < right]
        by_field: dict[str, list[_PositionedWord]] = {}
        for word in lower:
            folded = word.text.casefold()
            key = _DEMOGRAPHIC_ALIASES.get(folded, folded)
            if key in _DEMOGRAPHIC_COLUMNS:
                by_field.setdefault(key, []).append(word)
        if not by_field and not groups and not headings and (upper or lower):
            headings.append(" ".join(word.text for word in [*upper, *lower]))
            column_starts.append(left)
            continue
        if set(by_field) != set(_DEMOGRAPHIC_COLUMNS) or not upper:
            return None
        centers = []
        for key in _DEMOGRAPHIC_COLUMNS:
            xs = [word.x for word in by_field[key]]
            if max(xs) - min(xs) > _TABLE_EDGE_TOLERANCE:
                return None
            centers.append(sum(xs) / len(xs))
        if any(a >= b for a, b in pairwise(centers)):
            return None
        if not headings:
            headings.append("")
            column_starts.append(left)
        group = " ".join(word.text for word in upper)
        headings.extend([group] * len(centers))
        column_starts.extend([left, *((a + b) / 2 for a, b in pairwise(centers))])
        groups += 1
    if groups < _MIN_COLUMN_GROUPS or not _collapsed_rows(body.cells, len(headings) + 1):
        return None
    column_starts.append(body.bounds[2])
    boundaries = column_starts[1:]
    merged_bounds = (body.bounds[0], body.bounds[1], labels.bounds[2], body.bounds[3])
    data = _body_rows(_row_words(PdfGrid(merged_bounds, body.row_tops, body.cells), words), boundaries)
    if data is None:
        return None
    right_heading = " ".join(
        w.text for w in words if body.bounds[2] <= w.x <= labels.bounds[2] and header.bounds[1] <= w.y < body.bounds[1]
    )
    headings.append(right_heading)
    fields = _columns(second, boundaries)
    if headings[0]:
        fields[0] = ""
    return StatisticalGrid(
        (index, index + 1, index + 2),
        (header.bounds[0], header.bounds[1], labels.bounds[2], body.bounds[3]),
        [headings, fields, *data],
        _GROUP_HEADER_BANDS,
    )


def _grouped_year_grid(index: int, grids: list[PdfGrid], words: list[_PositionedWord]) -> StatisticalGrid | None:
    grid = grids[index]
    if len(grid.row_tops) < _MIN_DATA_ROWS + _GROUP_HEADER_BANDS or not grid.parent_cells:
        return None
    first, years, *body = _row_words(grid, words)
    parents = []
    year_sequence: list[int] = []
    series = 0
    for bounds in grid.parent_cells:
        if bounds is None:
            continue
        left, _, right, _ = bounds
        label = " ".join(word.text for word in first if left <= word.x < right)
        if not label:
            continue
        year_words = sorted((word for word in years if left <= word.x < right), key=lambda w: w.x)
        if not year_words:
            parents.append((left, label, ""))
            continue
        matches = [_YEAR.fullmatch(unicodedata.normalize("NFKC", word.text)) for word in year_words]
        values = [int(match[1]) for match in matches if match]
        if len(values) != len(year_words) or len(values) < _MIN_GROUP_YEARS:
            return None
        if year_sequence and values != year_sequence:
            return None
        if {b - a for a, b in pairwise(values)} not in ({-1}, {1}):
            return None
        year_sequence = values
        series += 1
        starts = [left, *((a.x + b.x) / 2 for a, b in pairwise(year_words))]
        parents.extend((start, label, word.text) for start, word in zip(starts, year_words, strict=True))
    if series < _MIN_COLUMN_GROUPS or not parents or parents[0][2]:
        return None
    indices: tuple[int, ...] = (index,)
    bounds = grid.bounds
    if index + 1 < len(grids):
        adjacent = grids[index + 1]
        first_body_row = next(
            (y for y, row in zip(grid.row_tops[_GROUP_HEADER_BANDS:], body, strict=True) if row),
            None,
        )
        if first_body_row is not None and _aligned_side_labels(grid, adjacent, first_body_row):
            indices = (index, index + 1)
            bounds = (bounds[0], bounds[1], adjacent.bounds[2], bounds[3])
            expanded = PdfGrid(bounds, grid.row_tops, grid.cells)
            expanded_bands = _row_words(expanded, words)
            label = " ".join(word.text for word in expanded_bands[0] if word.x >= grid.bounds[2])
            parents.append((grid.bounds[2], label, ""))
            body = expanded_bands[_GROUP_HEADER_BANDS:]
    if parents[-1][2] or not _collapsed_rows(grid.cells[_GROUP_HEADER_BANDS:], len(parents)):
        return None
    boundaries = [start for start, _, _ in parents[1:]]
    data = _body_rows(body, boundaries)
    if data is None:
        return None
    return StatisticalGrid(
        indices,
        bounds,
        [[label for _, label, _ in parents], [year for _, _, year in parents], *data],
        _GROUP_HEADER_BANDS,
    )


def _panel_caption(grid: PdfGrid, row: int, band: list[_PositionedWord]) -> tuple[str, ...]:
    if not band or len(band) > _MAX_CAPTION_WORDS or row >= len(grid.row_cells):
        return ()
    cells = [cell for cell in grid.row_cells[row] if cell is not None]
    if len(cells) != 1 or (
        abs(cells[0][0] - grid.bounds[0]) > _TABLE_EDGE_TOLERANCE
        or abs(cells[0][2] - grid.bounds[2]) > _TABLE_EDGE_TOLERANCE
    ):
        return ()
    return tuple(sorted(unicodedata.normalize("NFKC", word.text).casefold() for word in band))


def _is_table_note(band: list[_PositionedWord]) -> bool:
    return bool(_TABLE_NOTE.match(" ".join(word.text for word in band)))


def _in_cell(word: _PositionedWord, cell: Bounds) -> bool:
    left, top, right, bottom = cell
    return left <= word.x < right and top <= word.y < bottom


def _expand_numeric_cells(
    grid: PdfGrid, start: int, words: list[_PositionedWord], edges: list[float]
) -> list[list[str]] | None:
    """Split a ruled rectangle only when both independent reads agree on its numbers."""
    rows = [row.copy() for row in grid.cells]
    bands = _row_words(grid, words)
    repaired_months = []
    for r in range(start, len(rows)):
        for c, box in enumerate(grid.row_cells[r]):
            if not box:
                continue
            tokens = grid.cells[r][c].split()
            if box[2] <= edges[c + 1]:
                # A vertically merged measure may contain one value per
                # separately labelled row. Never expand a shared ID or label.
                end = bisect_left(grid.row_tops, box[3] - defaults.CELL_EDGE_EPSILON)
                if (
                    end <= r + 1 or len(tokens) != end - r
                    or grid.cells[r][c].splitlines() != tokens
                    or not all(_NUMERIC.fullmatch(t) or t in _NO_VALUE for t in tokens)
                    or not any(
                        k != c and all(
                            grid.row_cells[i][k] and any(ch.isalpha() for ch in rows[i][k])
                            for i in range(r, end)
                        )
                        for k in (0, len(rows[r]) - 1)
                    )
                ):
                    continue
            # A second decimal point can be an overprinted fragment. Only
            # trust the native row for a complete Jan-Dec series followed by
            # a total, with exactly one token per slot and a matching prefix.
            if (
                r >= _MONTH_COUNT - 1
                and r + 1 < len(rows)
                and rows[r + 1][0].strip().casefold() == "total"
                and tuple(row[0].strip().casefold() for row in rows[r - (_MONTH_COUNT - 1) : r + 1]) == _FULL_MONTHS
                and len(tokens) >= _MIN_COLLAPSED_ROW_TOKENS
                and re.fullmatch(r"\d+\.\d+\.\d+", tokens[-1])
            ):
                native = sorted((v for v in bands[r] if _in_cell(v, box)), key=lambda v: v.x)
                if (
                    len(native) == len(tokens) == bisect_left(edges, box[2]) - c
                    and [v.text for v in native[:-1]] == tokens[:-1]
                    and re.fullmatch(r"\d+\.\d+", native[-1].text)
                    and tokens[-1].startswith(native[-1].text)
                    and re.fullmatch(r"\d+\.\d+", tokens[-1][len(native[-1].text) :])
                ):
                    tokens[-1] = native[-1].text
                    repaired_months.append((r, c + len(tokens) - 1))
            if not tokens or not all(_NUMERIC.fullmatch(t) or t in _NO_VALUE or t in frozenset(VOCABULARY["blank_fillers"]) for t in tokens):
                continue
            right = bisect_left(edges, box[2])
            bottom = bisect_left(grid.row_tops, box[3] - defaults.CELL_EDGE_EPSILON)
            if len(tokens) < _MIN_PACKED_NUMERIC_CELL_TOKENS or bottom <= r:
                return None
            if (
                bottom == r + 2
                and len(tokens) == right - c
                and c > 0
                and right < len(rows[r])
                and not any(rows[r + 1][1:-1])
            ):
                # One printed value per column shared across two named rows.
                # Retain the joint scope once, never fill a value down.
                if not all(
                    rows[j][k].strip() and any(ch.isalpha() for ch in rows[j][k]) for j in (r, r + 1) for k in (0, -1)
                ):
                    return None
                joint = sorted([v for band in bands[r:bottom] for v in band if _in_cell(v, box)], key=lambda v: v.x)
                if (
                    [v.text for v in joint] != tokens
                    or [bisect_right(edges, v.x) - 1 for v in joint] != list(range(c, right))
                    or any(abs(v.y - grid.row_tops[r + 1]) > _MAX_JOINED_ROW_BASELINE_DELTA_POINTS for v in joint)
                ):
                    return None
                for k in (0, -1):
                    rows[r][k] += " + " + rows[r + 1][k]
                    rows[r + 1][k] = ""
                rows[r][c:right] = tokens
                continue
            if bottom > r + 1 and (right - c) * (bottom - r) != len(tokens):
                return None
            native = [
                word for band in bands[r:bottom] for word in band
                if _in_cell(word, box) and (box[3] - word.y >= _BOTTOM_TEXT_TOLERANCE or word.text in tokens)
            ]
            assigned = assign_cells(native, edges[c : right + 1], [*grid.row_tops[r:bottom], box[3]])
            if assigned is None:
                return None
            slots = {(r + i, c + j): value for (i, j), value in assigned.items()}
            if any((i, j) != (r, c) and rows[i][j] for i, j in slots):
                return None
            if right == c + 1 and [slots[key] for key in sorted(slots)] != tokens:
                return None
            # One leading value may be printed in the label margin. Require
            # twelve months, eleven exact slots and only that one extra number.
            if bottom == r + 1 and right - c == len(tokens) == _MONTH_COUNT and (r, c) not in slots and len(slots) == _MONTH_COUNT - 1:
                overflow = [v for v in bands[r] if box[0] - _OVERFLOW_SEARCH_WIDTH <= v.x < box[0] and _NUMERIC.fullmatch(v.text)]
                if (
                    len(overflow) == 1
                    and overflow[0].text == tokens[0]
                    and any(
                        [v.casefold() for v in line[c:right]]
                        == ["dec", "nov", "oct", "sep", "aug", "jul", "jun", "may", "apr", "mar", "feb", "jan"]
                        for line in rows[:start]
                    )
                ):
                    slots[r, c] = tokens[0]
            # A wrapped baseline can reorder tokens within a printed row.
            # Only a fully occupied rectangle permits that ambiguity.
            if [slots[key] for key in sorted(slots)] != tokens and (
                len(slots) != (right - c) * (bottom - r) or sorted(slots.values()) != sorted(tokens)
            ):
                # Adjacent rows occasionally lose the space at a rule. Only
                # accept an exact character match in fully occupied columns.
                if (
                    len(slots) != (right - c) * (bottom - r)
                    or "".join(slots[key] for key in sorted(slots)) != "".join(tokens)
                    or not all(_NUMERIC.fullmatch(x) for x in slots.values())
                ):
                    return None
            rows[r][c] = ""
            for (i, j), v in slots.items():
                rows[i][j] = v
    for r, c in repaired_months:
        raw = [row[c] for row in rows[r - (_MONTH_COUNT - 1) : r + 2]]
        if not all(re.fullmatch(r"\d{1,3}(?:,\d{3})*\.\d|\d+\.\d", v) for v in raw):
            return None
        values = [Decimal(v.replace(",", "")) for v in raw]
        # Twelve months and the total are each rounded to tenths.
        if abs(sum(values[:_MONTH_COUNT]) - values[-1]) > Decimal("0.65"):
            return None
    return rows


def align_native_merged_headers(
    index: int, grid: PdfGrid, header_bands: int, words: list[_PositionedWord]
) -> StatisticalGrid | None:
    """Follow physically ruled header spans and only separate verified packed values."""
    width = len(grid.cells[0]) if grid.cells else 0
    if (
        not 1 <= header_bands <= _MAX_MERGED_HEADER_LEVELS
        or not 1 < width <= _MAX_MERGED_HEADER_COLUMNS
        or len(grid.cells) != len(grid.row_cells)
        or len(grid.cells) != len(grid.row_tops)
        or any(len(row) != width for row in grid.cells)
        or any(len(row) != width for row in grid.row_cells)
    ):
        return None
    boundaries = sorted({edge for row in grid.row_cells for cell in row if cell for edge in (cell[0], cell[2])})
    if len(boundaries) > width + 1 and header_bands >= _MIN_MULTILEVEL_HEADER_BANDS:
        # A unit strip may end short of the last (text) column. Accept
        # only a fully ruled header and no new boundaries in the data.
        head = grid.row_cells[header_bands - 1]
        if (
            all(head)
            and sum(
                year is not None
                for year in (_YEAR.fullmatch(unicodedata.normalize("NFKC", v)) for v in grid.cells[header_bands - 1])
            )
            >= _MIN_REPEATED_HEADER_SUPPORT_ROWS
        ):
            candidate = sorted({x for b in head if b for x in (b[0], b[2])})
            if len(candidate) == width + 1 and all(
                not b or (b[0] in candidate and b[2] in candidate)
                for row in grid.row_cells[header_bands + 1 :]
                for b in row
            ):
                boundaries = candidate
    if len(boundaries) != width + 1:
        return None
    edges = {edge: column for column, edge in enumerate(boundaries)}
    if header_bands >= _MIN_MULTILEVEL_HEADER_BANDS and any(not any(row[1:-1]) for row in grid.cells[: header_bands - 1]):
        rows = [r.copy() for r in grid.cells]
        _fix_split_years(rows[:header_bands], grid, words, boundaries)
        if rows != grid.cells:
            grid = replace(grid, cells=rows)
    paths: list[list[str]] = [[] for _ in range(width)]
    has_merged_heading = False
    for r, (row, geometry) in enumerate(zip(grid.cells, grid.row_cells, strict=True)):
        for column, (label, cell) in enumerate(zip(row, geometry, strict=True)):
            if cell and (cell[0] not in edges or cell[2] not in edges):
                if (r < header_bands and not any(row)) or (
                    r == header_bands
                    and column == width - 1
                    and cell[0] == boundaries[-2]
                    and cell[2] < boundaries[-1]
                    and any(ch.isalpha() for ch in label)
                ):
                    continue
                return None
            if cell and (edges[cell[0]] != column or edges[cell[2]] <= column):
                return None
            if label.strip() and cell is None:
                return None
    for row, geometry in zip(grid.cells[:header_bands], grid.row_cells[:header_bands], strict=True):
        for label, cell in zip(row, geometry, strict=True):
            if not cell or not label.strip():
                continue
            start, end = edges[cell[0]], edges[cell[2]]
            if end - start == _SPLIT_EDGE_HEADER_COLUMNS and header_bands == 1 and (start == 0 or end == width):
                # Parallel label columns sometimes share a borderless heading.
                # Require one native word per physical column, with matching text.
                hits = sorted((w for w in words if _in_cell(w, cell)), key=lambda w: w.x)
                if (
                    len(hits) == _SPLIT_EDGE_HEADER_COLUMNS
                    and hits[0].x < boundaries[start + 1] <= hits[1].x
                    and abs(hits[0].y - hits[1].y) < _MAX_SPLIT_HEADER_BASELINE_DELTA_POINTS
                    and sorted(label.split()) == sorted(w.text for w in hits)
                    and all(w.text.isalpha() for w in hits)
                    and sum(bool(row[start] and row[start + 1]) for row in grid.cells[1:]) >= _MIN_PAIRED_HEADER_BODY_MATCHES
                ):
                    for j, w in enumerate(hits, start):
                        paths[j].append(w.text)
                    has_merged_heading = True
                    continue
            has_merged_heading |= end - start > 1
            for path in paths[start:end]:
                path.append(label)
    cells = _expand_numeric_cells(grid, header_bands, words, boundaries)
    if cells is None or (not has_merged_heading and cells == grid.cells):
        return None
    return StatisticalGrid((index,), grid.bounds, cells, header_bands, column_header_paths=paths)


def _shared_row_labels(
    grid: PdfGrid,
    bands: list[list[_PositionedWord]],
    first: int,
    end: int,
    bottom: float,
    boundaries: list[float],
) -> list[list[_PositionedWord]]:
    body = bands[first:end]
    words = [word for band in body for word in band]
    shared: dict[Bounds, list[_PositionedWord]] = {}
    for row in range(first, end - 1):
        for cell in grid.row_cells[row]:
            if cell is None:
                continue
            left, top, right, cell_bottom = cell
            if (
                top >= grid.row_tops[first] - _ROW_EDGE_TOLERANCE
                and cell_bottom <= bottom + _ROW_EDGE_TOLERANCE
                and cell_bottom > grid.row_tops[row + 1] + _ROW_EDGE_TOLERANCE
                and (right <= boundaries[0] or left >= boundaries[-1])
            ):
                shared[cell] = [word for word in words if _in_cell(word, cell)]
    output = []
    for row, band in enumerate(body, first):
        parents = {
            cell: label
            for cell, label in shared.items()
            if cell[1] - _ROW_EDGE_TOLERANCE <= grid.row_tops[row] < cell[3] - _ROW_EDGE_TOLERANCE and band
        }
        output.append(
            [word for label in parents.values() for word in label]
            + [word for word in band if not any(_in_cell(word, cell) for cell in parents)]
        )
    return output


def _separate_period_panels(index: int, grid: PdfGrid, bands: list[list[_PositionedWord]]) -> list[StatisticalGrid]:
    if len(grid.row_cells) != len(bands):
        return []
    headers = [(i, boundaries) for i, band in enumerate(bands) if (boundaries := _year_columns(band))]
    if len(headers) < _MIN_PERIOD_PANELS or headers[0][0] != 1:
        return []
    caption = _panel_caption(grid, 0, bands[0])
    column_edges = headers[0][1]
    all_years: set[int] = set()
    repaired = []
    for position, (header, boundaries) in enumerate(headers):
        if (
            header < 1
            or not caption
            or _panel_caption(grid, header - 1, bands[header - 1]) != caption
            or len(boundaries) != len(column_edges)
            or any(abs(a - b) > _TABLE_EDGE_TOLERANCE for a, b in zip(boundaries, column_edges, strict=True))
        ):
            return []
        years = {
            int(match[1])
            for word in bands[header]
            if (match := _YEAR.fullmatch(unicodedata.normalize("NFKC", word.text)))
        }
        if years & all_years:
            return []
        all_years.update(years)
        end = headers[position + 1][0] - 1 if position + 1 < len(headers) else len(bands)
        while end > header + 1 and (not bands[end - 1] or _is_table_note(bands[end - 1])):
            end -= 1
        if any(_is_table_note(band) for band in bands[header + 1 : end]):
            return []
        bottom = grid.row_tops[end] if end < len(bands) else grid.bounds[3]
        body = _shared_row_labels(grid, bands, header + 1, end, bottom, boundaries)
        data = _body_rows(body, boundaries)
        heading = _columns(bands[header], boundaries)
        if data is None or not (heading[0] or heading[-1]):
            return []
        title = " ".join(word.text for word in bands[header - 1])
        repaired.append(
            StatisticalGrid(
                (index,),
                (grid.bounds[0], grid.row_tops[header - 1], grid.bounds[2], bottom),
                [[title, *([""] * (len(heading) - 1))], heading, *data],
                _GROUP_HEADER_BANDS,
            )
        )
    return repaired


def _packed_number(value: str) -> bool:
    return bool(
        _NUMERIC.fullmatch(value)
        or value in _NO_VALUE
        or re.fullmatch(r"(?:\(\d+\)|⁽[⁰¹²³⁴⁵⁶⁷⁸⁹]⁾)?" + YEAR_PATTERN + r"(?:\(\d+\)|[⁰¹²³⁴⁵⁶⁷⁸⁹]+|⁽[⁰¹²³⁴⁵⁶⁷⁸⁹]⁾)?", value)
    )


def _with_side_labels(index: int, grids: list[PdfGrid], words: list[_PositionedWord]) -> StatisticalGrid | None:
    """A narrow detached axis must match every row and have its own printed heading."""
    if index + 2 >= len(grids):
        return None
    head, body, side = grids[index : index + 3]
    if not (
        1 <= len(head.cells) <= _MAX_DETACHED_HEADER_ROWS
        and len(body.cells) >= _MIN_DETACHED_BODY_ROWS
        and _following_grid(head, body)
        and len(side.row_tops) == len(body.row_tops) == len(body.cells) == len(side.cells)
        and 0 <= side.bounds[0] - body.bounds[2] <= _MAX_LABEL_SIDE_GAP_POINTS
        and all(len(row) == 1 for row in side.cells)
        and abs(body.bounds[3] - side.bounds[3]) <= _ROW_EDGE_TOLERANCE
        and all(abs(a - b) <= _ROW_EDGE_TOLERANCE for a, b in zip(body.row_tops, side.row_tops, strict=True))
        and len(body.row_cells) == len(body.cells)
        and len(head.row_cells) == len(head.cells)
        and all(len(row) <= _MAX_SIDE_LABEL_BODY_COLUMNS for row in body.cells)
        and all(row[0].strip() for row in side.cells)
    ):
        return None
    left, right = body.bounds[2], side.bounds[2]
    title = " ".join(w.text for w in words if left <= w.x < right and head.bounds[1] <= w.y < body.bounds[1])
    if not title or not any(ch.isalpha() for ch in title):
        return None

    def extend(grid: PdfGrid, labels: list[str], merged: bool) -> PdfGrid:
        top = grid.row_tops
        bottom = grid.bounds[3]
        boxes = tuple(
            (
                *row,
                (grid.bounds[2], top[i], right, bottom if merged or i + 1 == len(top) else top[i + 1])
                if not merged or not i
                else None,
            )
            for i, row in enumerate(grid.row_cells)
        )
        return replace(
            grid,
            bounds=(*grid.bounds[:2], right, bottom),
            row_cells=boxes,
            cells=[[*row, label] for row, label in zip(grid.cells, labels, strict=True)],
        )

    joined = _detached_values(
        0,
        [
            extend(head, [title] + [""] * (len(head.cells) - 1), True),
            extend(body, [row[0] for row in side.cells], False),
        ],
        words,
        force_strict=True,
    )
    return replace(joined, grid_indices=(index, index + 1, index + 2)) if joined else None


def _split_numbered_labels(
    rows: list[list[str]], spans: list[list[int]], row_edges: dict[int, tuple[float, float]],
    words: list[_PositionedWord], edges: list[float],
) -> None:
    """Require matching numbered labels on both edges and an independent physical row for each."""
    last = len(edges) - 2
    for span in spans.copy():
        r, c, height, width = span
        opposite = [r, last, height, 1]
        if c or width != 1 or height < _MIN_NUMBERED_LABEL_ROW_SPAN or opposite not in spans or r + height > len(rows):
            continue
        indices = range(r, r + height)
        if any(i not in row_edges or not all(rows[i][1:-1]) for i in indices):
            continue
        ys = [row_edges[i][0] for i in indices] + [row_edges[r + height - 1][1]]
        sides = {}
        for j in (0, last):
            parts = [v.strip() for v in rows[r][j].splitlines()]
            if len(parts) != height or any(rows[i][j] for i in range(r + 1, r + height)):
                break
            numbers = [re.fullmatch(r"(\d+)\s*[.)]\s*.*[a-zA-Zء-ي].*", v) for v in parts]
            codes = [int(m[1]) for m in numbers if m]
            if not codes or codes != list(range(codes[0], codes[0] + height)):
                break
            markers = [
                w for w in words if edges[j] <= w.x < edges[j + 1] and ys[0] <= w.y < ys[-1]
                and re.fullmatch(r"[.)]?\d+[.)]?", w.text)
            ]
            placed = assign_cells(markers, edges[j : j + 2], ys)
            if not placed or [int(placed[i, 0].strip(".)")) for i in range(height) if (i, 0) in placed] != codes:
                break
            sides[j] = (parts, codes)
        if len(sides) == _PARALLEL_NUMBERED_LABEL_SIDES and sides[0][1] == sides[last][1]:
            for j, (parts, _) in sides.items():
                for i, label in zip(indices, parts, strict=True):
                    rows[i][j] = label
            spans.remove(span)
            spans.remove(opposite)


def _detached_values(
    index: int, grids: list[PdfGrid], words: list[_PositionedWord], *, force_strict: bool = False
) -> StatisticalGrid | None:
    """Intersect ruled body and header boundaries. Check every numeric column against native word centers."""
    if index + 1 >= len(grids):
        return None
    header, body = grids[index : index + 2]
    if not 1 <= len(header.cells) <= _MAX_DETACHED_HEADER_ROWS or len(body.cells) < _MIN_DETACHED_BODY_ROWS or not body.row_cells or not header.row_cells:
        return None
    if not 0 <= body.bounds[1] - header.bounds[3] <= _MAX_HEADER_GAP or abs(body.bounds[2] - header.bounds[2]) > _MAX_DETACHED_HEADER_EDGE_DELTA_POINTS:
        return None
    if len(header.cells[0]) < _MIN_REPAIR_HEADER_COLUMNS or len(body.cells[0]) > _MAX_REPAIR_BODY_COLUMNS:
        return None
    edges = sorted({x for row in header.row_cells for c in row if c for x in (c[0], c[2])})
    if len(edges) != len(header.cells[0]) + 1:
        return None
    packed = next(
        (
            c
            for c in body.row_cells[0]
            if c
            and c[0] >= edges[0] - 2
            and c[2] < edges[-1] - 4
            and sum(c[0] + 1 < x < c[2] - 1 for x in edges) >= (1 if len(edges) == _FOUR_COLUMN_HEADER_BOUNDARY_COUNT else 2)
        ),
        None,
    )
    if not packed:
        return None
    for x in (packed[0], packed[2]):
        if min(abs(x - edge) for edge in edges) > _MAX_REPAIRED_EDGE_DELTA_POINTS:
            edges.append(x)
    edges.sort()

    def column(x: float) -> int:
        return min(range(len(edges)), key=lambda n: abs(x - edges[n]))

    start, stop = column(packed[0]), column(packed[2])
    width = len(edges) - 1
    if not 0 <= start < stop < width:
        return None
    rows = []
    spans = []
    for i, (line, boxes) in enumerate(zip(header.cells, header.row_cells, strict=True)):
        row = [""] * width
        for label, box in zip(line, boxes, strict=True):
            if not box or (not any(line) and not label):
                continue
            a, b = column(box[0]), column(box[2])
            h = bisect_left(header.row_tops, box[3] - defaults.CELL_EDGE_EPSILON) - i
            if h < 1 or b <= a:
                return None
            if a < start < b or a < stop < b:
                # A missing rule in a single-level header can hide a percent or year column.
                if h != 1 or b - a != _MISSING_DIVIDER_HEADER_COLUMNS:
                    return None
                for j in range(a, b):
                    hits = [w for w in words if _in_cell(w, box) and edges[j] <= w.x < edges[j + 1]]
                    if not hits:
                        return None
                    row[j] = "\n".join(w.text for w in sorted(hits, key=lambda w: w.y))
            else:
                row[a] = label
                if max(h, b - a) > 1:
                    spans.append([i, a, h, b - a])
        rows.append(row)
    paths = [[] for _ in range(width)]
    for r, line in enumerate(rows):
        for c, value in enumerate(line):
            if value.strip():
                span = next((w for i, j, _, w in spans if i == r and j == c), 1)
                for k in range(c, c + span):
                    paths[k].append(value)
    # The reference year may be in the caption, or the dimension may be
    # categorical. Require independent agreement of native text and geometry
    # when the existing year-based recognizer would not apply.
    strict = (
        force_strict
        or len(header.cells) > _MAX_REPAIR_HEADER_ROWS
        or start == 0
        or width < _MIN_HEADER_REPAIR_WIDTH
        or not any(re.search(VOCABULARY["year_evidence_pattern"], v, re.I) for row in rows for v in row)
    )
    if strict and (
        not _following_grid(header, body)
        or len(edges) != len(header.cells[0]) + 1
        or not all(paths)
        or len({tuple(p) for p in paths}) != width
        or not all(
            any(ch.isalpha() for label in p for ch in label)
            or any(re.fullmatch(r"(?:⁽[¹²³⁴⁵⁶⁷⁸⁹]+⁾)?(?:\d{2}/\d{2}|[%٪]|" + YEAR_PATTERN + r")", v.strip()) for v in p)
            for p in paths[start:stop]
        )
    ):
        return None
    indices = [index, index + 1]
    bottom = body.bounds[3]
    if index + 2 < len(grids):
        tail = grids[index + 2]
        if (
            (
                len(tail.cells) == 1
                or (
                    len(tail.cells) == _DETACHED_TAIL_ROWS
                    and re.fullmatch("total", tail.cells[0][0].strip(), re.I)
                    and not any(tail.cells[1][1:])
                    and len(tail.cells[1][0]) > _LONG_CAPTION_LENGTH
                )
            )
            and _following_grid(body, tail)
            and len(tail.cells[0]) == len(body.cells[0])
        ):
            indices.append(index + 2)
            bottom = tail.bounds[3]
    dense_rows = 0
    row_edges = {}
    for k in indices[1:]:
        grid = grids[k]
        pending = None
        for i, (line, boxes, band) in enumerate(zip(grid.cells, grid.row_cells, _row_words(grid, words), strict=True)):
            row = [""] * width
            if k > index + 1 and i == 1 and re.match(r"^⁽[¹²³⁴⁵⁶⁷⁸⁹]+⁾", line[0]) and not any(line[1:]):
                notes = " ".join(word.text for word in band)
                if not notes:
                    return None
                spans.append([len(rows), 0, 1, width])
                rows.append([notes, *([""] * (width - 1))])
                continue
            if (
                i == len(grid.cells) - 1
                and boxes[0]
                and abs(boxes[0][2] - edges[-1]) <= _MAX_GRID_STUB_EDGE_DELTA_POINTS
                and abs(boxes[0][0] - edges[0]) <= _MAX_GRID_STUB_EDGE_DELTA_POINTS
                and not any(line[1:])
                and len(line[0]) > _LONG_CAPTION_LENGTH
                and re.match(VOCABULARY["footnote_start_pattern"], line[0].strip(), re.I)
            ):
                spans.append([len(rows), 0, 1, width])
                rows.append([line[0], *([""] * (width - 1))])
                continue
            if strict:
                originals = [
                    token
                    for value, box in zip(line, boxes, strict=True)
                    if box and box[0] >= edges[start] - 2 and box[2] <= edges[stop] + 2
                    for token in re.sub(r"(?<=\d)\s+\.\s*(?=\d)", ".", value).split()
                ]
                if originals and len(originals) != stop - start:
                    return None
            for label, box in zip(line, boxes, strict=True):
                if not box or box[0] < edges[0] - 2:
                    continue
                a, b = column(box[0]), column(box[2])
                if start <= a < stop:
                    continue
                if a >= width or b <= a or (a < start and b > start):
                    return None
                row[a] = label
                h = bisect_left(grid.row_tops, box[3] - defaults.CELL_EDGE_EPSILON) - i
                if h > 1 or b > a + 1:
                    spans.append([len(rows), a, h, b - a])
            lower = grid.row_tops[i + 1] if i + 1 < len(grid.row_tops) else grid.bounds[3]
            row_edges[len(rows)] = grid.row_tops[i], lower
            # Solve the complete numeric strip before committing a word to
            # its nearest column. Keep superscripts on the marker-aware path.
            values = [w for w in band if edges[start] <= w.x < edges[stop]]
            if len(values) == stop - start and all(_packed_number(w.text) for w in values):
                solution = assign_cells(values, edges[start : stop + 1], [grid.row_tops[i], lower])
                if solution and not pending:
                    row[start:stop] = [solution[0, j] for j in range(stop - start)]
                    if strict and sorted(row[start:stop]) != sorted(originals):
                        return None
                    rows.append(row)
                    dense_rows += 1
                    continue
            placed = {}
            markers = {}
            for w in sorted(band, key=lambda v: v.x):
                c = bisect_right(edges, w.x) - 1
                if not start <= c < stop:
                    continue
                marker = re.fullmatch(r"\(([1-9])\)", w.text)
                if marker and not strict and c not in markers:
                    markers[c] = w
                    continue
                if not _packed_number(w.text) and not re.fullmatch(r"ـ+|_|\([1-9]\)\d+(?:,\d{3})*", w.text):
                    if strict:
                        return None
                    if any("\u0600" <= ch <= "\u06ff" or "\ufb50" <= ch <= "\ufeff" for ch in w.text) and re.search(
                        r"[a-zA-Z\u0600-\u06ff\ufb50-\ufeff]", w.text
                    ):
                        continue
                    return None
                if row[c]:
                    if (
                        not strict
                        and re.fullmatch(YEAR_PATTERN, row[c])
                        and any(re.search(VOCABULARY["plural_year_pattern"], v, re.I) for v in paths[c])
                        and re.fullmatch(r"[1-9]", w.text)
                        and 0 < placed[c].x < w.x
                        and _MIN_SUPERSCRIPT_RISE <= placed[c].y - w.y <= _MAX_SUPERSCRIPT_RISE
                    ):
                        row[c] += "⁽" + "⁰¹²³⁴⁵⁶⁷⁸⁹"[int(w.text)] + "⁾"
                        continue
                    return None
                placed[c] = w
                row[c] = w.text
            for c, mark in markers.items():
                if c not in placed or abs(mark.x - placed[c].x) > _MAX_SUPERSCRIPT_GAP or abs(mark.y - placed[c].y) > _MAX_SUPERSCRIPT_RISE:
                    return None
                if mark.x > placed[c].x:
                    if not _YEAR.fullmatch(row[c]):
                        return None
                    row[c] += mark.text
                else:
                    row[c] = mark.text + " " + row[c]
            if (
                not any(row[start:stop])
                and start == 1
                and stop == width - 1
                and len(line) == _DETACHED_BODY_SOURCE_COLUMNS
                and not line[1].strip()
                and all(any(ch.isalpha() for ch in v) for v in (line[0], line[-1]))
                and not pending
            ):
                rows.append(row)
                continue
            if strict and sorted(row[start:stop]) != sorted(originals):
                return None
            if (
                not strict
                and len(line) == _DETACHED_BODY_SOURCE_COLUMNS
                and start == 1
                and stop == width - 1
                and not row[stop - 1]
                and any(re.search(VOCABULARY["singular_year_pattern"], v, re.I) for v in paths[stop - 1])
                and all(row[start : stop - 1])
                and row[start : stop - 1] == line[1].split()
            ):
                rows.append(row)
                continue
            if not all(row[start:stop]):
                # A rule running through the last label sometimes creates a spurious extra row.
                if (
                    not any(row[start:stop])
                    and i == len(grid.cells) - 2
                    and grid.bounds[0] < edges[0] - 2
                    and any(box and box[3] > grid.row_tops[i + 1] + 1 for box in boxes)
                ):
                    pending = row
                    continue
                return None
            if pending:
                for j in range(width):
                    if pending[j] and row[j] and row[j] != pending[j]:
                        return None
                    row[j] = row[j] or pending[j]
                spans = [v for v in spans if v[0] != len(rows)]
                pending = None
            rows.append(row)
            dense_rows += 1
    if dense_rows < _MIN_DENSE_DETACHED_ROWS:
        return None
    _split_numbered_labels(rows, spans, row_edges, words, edges)
    # A missing horizontal rule can join two mirrored classification codes.
    # Both the opposite spans and the printed centers must confirm the split.
    for span in spans.copy():
        r, c, h, w = span
        if c != width - 1 or w != 1 or h < _MIN_DETACHED_LABEL_ROW_SPAN or r + h > len(rows):
            continue
        tokens = rows[r][c].split()
        if len(tokens) < _MIN_PACKED_ROW_LABEL_TOKENS or not all(t.isdecimal() for t in tokens):
            continue
        opposite = sorted(s for s in spans if s[1] == 0 and s[3] == 1 and r <= s[0] < r + h)
        if [rows[s[0]][0] for s in opposite] != tokens or sum(s[2] for s in opposite) != h:
            continue
        if len(indices) != _DETACHED_LABEL_REPAIR_PAIR_COUNT or r < len(header.cells):
            continue
        bands = _row_words(body, words)
        if all(
            [
                v.text
                for band in bands[i - len(header.cells) : i - len(header.cells) + size]
                for v in band
                if edges[c] <= v.x < edges[c + 1]
            ]
            == [rows[i][0]]
            for i, _, size, _ in opposite
        ):
            spans.remove(span)
            for i, _, size, _ in opposite:
                rows[i][c] = rows[i][0]
                spans.append([i, c, size, 1])
    return StatisticalGrid(
        tuple(indices),
        (edges[0], header.bounds[1], edges[-1], bottom),
        rows,
        len(header.cells),
        column_header_paths=paths,
        cell_spans=spans,
    )


def _numeric_panel(index: int, grids: list[PdfGrid], words: list[_PositionedWord]) -> StatisticalGrid | None:
    """Reassemble a detached body on the header lattice, including detached row labels."""
    head = grids[index]
    if not (1 <= len(head.cells) <= _MAX_DETACHED_HEADER_ROWS and head.row_cells and len(head.cells[0]) >= _MIN_DETACHED_HEADER_COLUMNS):
        return None
    edges = sorted({v for line in head.row_cells for b in line if b for v in (b[0], b[2])})
    if len(edges) != len(head.cells[0]) + 1:
        return None
    # Find the matching numeric rectangle and, if present, two parallel label bands.
    for offset, panel in enumerate(grids[index + 1 : index + 3], 1):
        if len(panel.cells) >= _MIN_FOLLOWING_PANEL_ROWS and _following_grid(head, panel):
            break
    else:
        return None
    if not panel.row_cells or len(panel.cells) != len(panel.row_tops):
        return None
    axes = []
    if offset == _NUMERIC_PANEL_OFFSET_WITH_SIDE_LABEL:
        left = grids[index + 1]
        if not 0 <= panel.bounds[0] - left.bounds[2] <= _MAX_PANEL_GAP_POINTS:
            return None
        axes.append(left)
        if len(panel.cells[0]) == 1:
            if index + 3 >= len(grids):
                return None
            right = grids[index + 3]
            if not _aligned_side_labels(panel, right, panel.bounds[1]):
                return None
            axes.append(right)
        if not all(
            len(g.cells) == len(panel.cells) == len(g.row_tops)
            and abs(g.bounds[3] - panel.bounds[3]) <= 1
            and all(len(row) == 1 and row[0].strip() for row in g.cells)
            and all(abs(a - b) <= 1 for a, b in zip(g.row_tops, panel.row_tops, strict=True))
            for g in axes
        ):
            return None
    elif len(panel.cells[0]) < _MIN_PANEL_COLUMNS or len(head.cells[0]) < len(panel.cells[0]):
        return None
    header = align_native_merged_headers(index, head, len(head.cells), words)
    rows = [row.copy() for row in head.cells]
    if header and header.column_header_paths:
        paths = header.column_header_paths
    elif len(head.cells) == 1 and axes and all(_packed_number(v) for v in head.cells[0][:-1]):
        paths = [[v] for v in head.cells[0]]
    elif len(head.cells) == 1 and len(axes) == _PARALLEL_NUMERIC_PANEL_AXES:
        # A rotated heading may be reversed by the ruled-table extractor.
        # Read the native words in each ruled cell and require agreement with
        # its extracted tokens, allowing reversed Latin words on that axis.
        def header_tokens(text: str) -> list[str]:
            return sorted(min(v, v[::-1]) if v.isascii() and v.isalpha() else v for v in text.split())

        labels = []
        for raw, box in zip(head.cells[0], head.row_cells[0], strict=True):
            if box is None:
                return None
            label = _ordered_header([word for word in words if _in_cell(word, box)])
            if not label or header_tokens(raw) != header_tokens(label):
                return None
            labels.append(label)
        rows = [labels]
        paths = [[label] for label in labels]
    else:
        return None
    if not all(paths):
        return None
    first = 0 if axes else 1
    stop = len(paths) if len(axes) == _PARALLEL_NUMERIC_PANEL_AXES else len(paths) - 1
    spans = head.spans(rows)
    for i, axis in enumerate(axes):
        label = " ".join(
            v.text for v in words if axis.bounds[0] <= v.x <= axis.bounds[2] and head.bounds[1] <= v.y < head.bounds[3]
        )
        if not label or not any(c.isalpha() for c in label):
            return None
        col = 0 if not i else len(rows[0])
        for r, row in enumerate(rows):
            row.insert(col, label if not r else "")
        if not i:
            spans = [[r, c + 1, h, w] for r, c, h, w in spans]
        if len(rows) > 1:
            spans.append([0, col, len(rows), 1])
        paths.insert(col, [label])
    complete_rows = 0
    for r, (values, band) in enumerate(zip(panel.cells, _row_words(panel, words), strict=True)):
        raw = " ".join(values[first : None if len(axes) == _PARALLEL_NUMERIC_PANEL_AXES else -1]).split()
        row = [""] * (stop - first)
        for word in band:
            j = bisect_right(edges, word.x) - 1
            if first <= j < stop:
                if row[j - first] or not _packed_number(word.text):
                    return None
                row[j - first] = word.text
        # A pair of independently aligned label axes can mark a section row
        # with no numeric values. Never infer missing values for a partial row.
        section = len(axes) == _PARALLEL_NUMERIC_PANEL_AXES and not raw and not any(row)
        if not section and (row != raw or not all(row)):
            return None
        complete_rows += not section
        rows.append(
            [axes[0].cells[r][0] if axes else values[0], *row, axes[1].cells[r][0] if len(axes) == _PARALLEL_NUMERIC_PANEL_AXES else values[-1]]
        )
    if complete_rows < _MIN_FOLLOWING_PANEL_ROWS:
        return None
    left = axes[0].bounds[0] if axes else edges[0]
    right = axes[1].bounds[2] if len(axes) == _PARALLEL_NUMERIC_PANEL_AXES else edges[-1]
    return StatisticalGrid(
        tuple(range(index, index + 2 + len(axes))),
        (
            left,
            head.bounds[1],
            right,
            panel.bounds[3],
        ),
        rows,
        len(head.cells),
        column_header_paths=paths,
        cell_spans=spans,
        coverage_bounds=(
            (left, head.bounds[1], right, head.bounds[3]),
            (left, panel.bounds[1], right, panel.bounds[3]),
        ),
    )


def _monthly_panel(index: int, grids: list[PdfGrid], words: list[_PositionedWord]) -> StatisticalGrid | None:
    if index + 1 >= len(grids):
        return None
    head, body = grids[index : index + 2]
    if not (
        len(head.cells) == 1
        and _MONTHS_AND_TOTAL <= len(head.cells[0]) <= _MONTHS_AND_TOTAL + 2
        and _following_grid(head, body)
        and len(body.cells) >= _MIN_DETACHED_BODY_ROWS
        and len(body.cells[0]) in (2, 3)
        and body.row_cells
        and len(body.row_cells) == len(body.row_tops) == len(body.cells)
        and all(len(row) >= _MIN_MONTHLY_PANEL_BODY_COLUMNS for row in body.row_cells)
    ):
        return None
    titles = sorted((w for w in words if _in_cell(w, head.bounds)), key=lambda w: w.x)
    months = [w for w in titles if w.text.casefold() in _FULL_MONTHS]
    if len(months) != _MONTH_COUNT or tuple(w.text.casefold() for w in months) not in (_FULL_MONTHS, _FULL_MONTHS[::-1]):
        return None
    totals = [w for w in titles if w.text.casefold() == "total" and w.x < months[0].x]
    if len(totals) != 1 or not any(w.text.casefold() == "item" for w in titles):
        return None
    right = body.bounds[2]
    indices = [index, index + 1]
    if len(body.cells[0]) == _MONTHLY_PANEL_WITHOUT_TRAILING_LABEL_COLUMNS:
        if index + 2 >= len(grids):
            return None
        axis = grids[index + 2]
        if (
            not 0 <= axis.bounds[0] - right <= _MAX_MONTH_AXIS_GAP
            or len(axis.cells) != len(body.cells)
            or axis.row_tops != body.row_tops
            or any(len(r) != 1 for r in axis.cells)
        ):
            return None
        right = axis.bounds[2]
        indices.append(index + 2)
    labels = [
        w.text
        for w in words
        if months[-1].x < w.x <= right and head.bounds[1] <= w.y < head.bounds[3] and w.text in tuple(VOCABULARY["item_labels"])
    ]
    if len(labels) != 1:
        return None
    heads = [totals[0], *months]
    rows = [["Item", *(w.text for w in heads), labels[0]]]
    count = 0
    for i, (line, band, boxes) in enumerate(zip(body.cells, _row_words(body, words), body.row_cells, strict=True)):
        if not boxes[1] or len(line) != len(body.cells[0]):
            return None
        hits = sorted((w for w in band if _in_cell(w, boxes[1])), key=lambda v: v.x)
        if hits:
            if len(hits) != _MONTHS_AND_TOTAL or [v.text for v in hits] != line[1].split():
                return None
            for j, v in enumerate(hits):
                if not _packed_number(v.text) or min(range(_MONTHS_AND_TOTAL), key=lambda k: abs(v.x - heads[k].x)) != j:
                    return None
            count += 1
        elif line[1].strip():
            return None
        rows.append([line[0], *([v.text for v in hits] or [""] * _MONTHS_AND_TOTAL), line[2] if len(line) == _MONTHLY_PANEL_WITH_TRAILING_LABEL_COLUMNS else axis.cells[i][0]])
    if count < _MIN_MONTHLY_PANEL_MATCHED_ROWS:
        return None
    return StatisticalGrid(tuple(indices), (head.bounds[0], head.bounds[1], right, body.bounds[3]), rows, 1)


def _year_pairs(index: int, grid: PdfGrid, words: list[_PositionedWord]) -> StatisticalGrid | None:
    """A missing divider in one two-year heading must be confirmed by every numeric row."""
    if len(grid.cells) < _MIN_YEAR_PAIR_GRID_ROWS or len(grid.cells[0]) != _YEAR_PAIR_SOURCE_COLUMNS or len(grid.row_cells) < _YEAR_PAIR_HEADER_ROWS:
        return None
    years = grid.cells[1][1:3]
    if (
        years[0] == years[1]
        or not all(_YEAR.fullmatch(y) for y in years)
        or grid.cells[1][3].split() != years
        or not grid.cells[0][1]
        or not grid.cells[0][3]
        or not grid.row_cells[1][3]
    ):
        return None
    bands = _row_words(grid, words)
    stamps = sorted((v.x, v.text) for v in bands[1] if _YEAR.fullmatch(v.text))
    if [v for x, v in stamps] != years * 2:
        return None
    gap = min(b[0] - a[0] for a, b in pairwise(stamps))
    if gap <= _MIN_STAMP_GAP:
        return None
    rows = []
    for r, line in enumerate(grid.cells):
        if len(line) != _YEAR_PAIR_SOURCE_COLUMNS:
            return None
        if r < _YEAR_PAIR_HEADER_ROWS:
            rows.append([*line[:3], *(years if r else [line[3], ""]), line[4]])
            continue
        if r == _YEAR_PAIR_HEADER_ROWS and not any(line[1:]) and any(ch.isalpha() for ch in line[0]):
            rows.append([line[0], *([""] * 5)])
            continue
        raw = " ".join(line[1:-1]).split()
        if len(raw) != _YEAR_PAIR_NUMERIC_VALUES or not all(_NUMERIC.fullmatch(v) for v in raw):
            return None
        hits = sorted((v.x, v.text) for v in bands[r] if stamps[0][0] - gap / 2 < v.x < stamps[-1][0] + gap / 2)
        if [v for x, v in hits] != raw or any(abs(a[0] - b[0]) > gap * _STAMP_TOLERANCE_RATIO for a, b in zip(stamps, hits, strict=True)):
            return None
        rows.append([line[0], *raw, line[4]])
    spans = [[0, 0, 2, 1], [0, 1, 1, 2], [0, 3, 1, 2], [0, 5, 2, 1]]
    if not any(rows[2][1:]):
        spans.append([2, 0, 1, 6])
    return StatisticalGrid((index,), grid.bounds, rows, 2, cell_spans=spans)


def _parallel_header_words(index: int, grid: PdfGrid, words: list[_PositionedWord]) -> StatisticalGrid | None:
    """Split an unruled bilingual header only with two matching lines and complete numeric bands."""
    if (
        len(grid.cells) < _MIN_GRID_ROW_COUNT
        or len(grid.cells[0]) < _MIN_RECOVERED_GRID_COLUMNS
        or not grid.row_cells
        or len(grid.row_tops) != len(grid.cells)
        or len(grid.row_cells) != len(grid.cells)
        or any(len(row) != len(grid.cells[0]) for row in (*grid.row_cells, *grid.cells))
    ):
        return None
    cell = grid.row_cells[0][1]
    if not cell or cell[3] != grid.row_tops[2] or not grid.cells[0][1] or not grid.cells[1][2]:
        return None
    hits = [v for v in words if _in_cell(v, cell)]
    if len(hits) < _MIN_RECOVERED_ROW_HITS:
        return None
    columns = []
    for lo, hi in pairwise(grid.row_tops[:3]):
        line = sorted((v for v in hits if lo <= v.y < hi), key=lambda v: v.x)
        if not line or not all(v.text.isalpha() for v in line):
            return None
        columns.append(line)
    a, b = columns
    if len(a) > len(b) >= _MIN_PARALLEL_HEADER_WORDS and all(unicodedata.bidirectional(v.text[0]) == "AL" for v in a):
        # Ligatures may be individual glyphs. Rejoin right-to-left within
        # each second-line column, then verify every word against the grid.
        cuts = [(left.x + right.x) / 2 for left, right in pairwise(b)]
        groups = [[v for v in a if bisect_right(cuts, v.x) == j] for j in range(len(b))]
        if not all(groups):
            return None
        a = [
            _PositionedWord((group[0].x + group[-1].x) / 2, group[0].y, "".join(v.text for v in reversed(group)))
            for group in groups
        ]
        columns[0] = a
    if sorted(v.text for v in a + b) != sorted(grid.cells[0][1].split()):
        return None
    if len(a) < _MIN_PARALLEL_HEADER_WORDS or len(a) != len(b) or any(abs(x.x - y.x) > _PANEL_ALIGNMENT_TOLERANCE for x, y in zip(a, b, strict=True)):
        return None
    edges = sorted({x for row in grid.row_cells for box in row if box for x in (box[0], box[2])})
    if len(edges) != len(grid.cells[0]) + 1:
        return None
    edges[2:2] = [(left.x + right.x) / 2 for left, right in pairwise(a)]
    rows = [r.copy() for r in grid.cells]
    for i, line in enumerate(columns):
        rows[i][1:2] = [v.text for v in line]
    rows[2][2:2] = [""] * (len(a) - 1)
    for i, band in enumerate(_row_words(grid, words)[3:], 3):
        values = _columns(band, edges)[1:-1]
        if not all(_NUMERIC.fullmatch(v) for v in values) or values != " ".join(rows[i]).split():
            return None
        rows[i] = values
    spans = []
    for r, c, h, w in grid.spans(grid.cells):
        if r >= _MAX_PARALLEL_HEADER_REPAIR_ROWS or (r == 0 and c == 1):
            continue
        spans.append([r, c + (len(a) - 1 if c > 1 else 0), h, w + (len(a) - 1 if c == 1 else 0)])
    return StatisticalGrid((index,), grid.bounds, rows, 2, cell_spans=spans)


def _unruled_annual_header(
    i: int, body: PdfGrid, side: PdfGrid, words: list[_PositionedWord]
) -> StatisticalGrid | None:
    """Require matching English and Arabic row strips and a separate line of year centers."""
    if (
        len(body.cells) < _MIN_DETACHED_BODY_ROWS
        or len(body.row_tops) != len(body.cells)
        or not all(len(r) == _UNRULED_ANNUAL_BODY_COLUMNS for r in body.cells)
        or not all(len(r) == 1 and r[0] for r in side.cells)
        or body.row_tops != side.row_tops
        or len(body.cells) != len(side.cells)
        or abs(body.bounds[3] - side.bounds[3]) > 1
        or not 0 <= side.bounds[0] - body.bounds[2] <= _MAX_LABEL_SIDE_GAP_POINTS
    ):
        return None
    x0, y0, x1, bottom = body.bounds
    above = [v for v in words if x0 <= v.x < side.bounds[2] and y0 - _SIDE_HEADING_SEARCH_HEIGHT < v.y < y0]
    years = [v for v in above if _YEAR.fullmatch(unicodedata.normalize("NFKC", v.text))]
    edges = _year_columns(years)
    if not edges or edges[0] <= x0 or abs(edges[-1] - x1) > _MAX_RECOVERED_YEAR_EDGE_DELTA_POINTS or max(v.y for v in years) - min(v.y for v in years) > _MAX_RECOVERED_YEAR_BASELINE_DELTA_POINTS:
        return None
    top = min(v.y for v in years)
    heading = _columns([v for v in above if abs(v.y - top) < _MAX_RECOVERED_HEADING_BASELINE_DELTA_POINTS], edges)
    first = _columns([v for v in above if v.y > top + 5], edges)
    if not all(heading + first) or not all(_NUMERIC.fullmatch(v) for v in first[1:-1]):
        return None
    rows = [heading, first]
    for row, label, band in zip(body.cells, side.cells, _row_words(body, words), strict=True):
        values = _columns(band, edges)[1:-1]
        if not row[0] or not all(_NUMERIC.fullmatch(v) for v in values) or values != row[1].split():
            return None
        rows.append([row[0], *values, label[0]])
    return StatisticalGrid((i, i + 1), (x0, top - 7, side.bounds[2], bottom), rows, 1, cover_contiguous_bounds=True)


def _complete_panels(
    repairs: list[StatisticalGrid], grids: list[PdfGrid], words: list[_PositionedWord]
) -> list[StatisticalGrid]:
    """Join aligned label strips or a further section under the same annual heading."""
    used = {i for repair in repairs for i in repair.grid_indices}
    result = []
    for i, (body, side) in enumerate(pairwise(grids)):
        if i not in used and i + 1 not in used and (panel := _unruled_annual_header(i, body, side, words)):
            result.append(panel)
            used.update(panel.grid_indices)
    for repair in repairs:
        i = repair.grid_indices[0]
        if (
            i > 0
            and i - 1 not in used
            and len(repair.grid_indices) == 1
            and len(repair.cells) >= _MIN_DETACHED_BODY_ROWS
            and all(row and not row[0] for row in repair.cells)
        ):
            axis = grids[i - 1]
            if (
                len(axis.cells) == len(repair.cells)
                and all(len(r) == 1 for r in axis.cells)
                and axis.row_tops == grids[i].row_tops
                and abs(axis.bounds[3] - repair.bounds[3]) <= 1
                and 0 <= repair.bounds[0] - axis.bounds[2] <= _MAX_AXIS_GAP_POINTS
            ):
                cells = [[a[0], *row[1:]] for a, row in zip(axis.cells, repair.cells, strict=True)]
                repair = replace(
                    repair, grid_indices=(i - 1, i), bounds=(axis.bounds[0], *repair.bounds[1:]), cells=cells
                )
                used.add(i - 1)
        result.append(repair)
    for j, body in enumerate(grids):
        if (
            not j
            or j in used
            or len(body.cells) < _MIN_DETACHED_BODY_ROWS
            or len(body.cells[0]) != _COMPLETE_PANEL_BODY_COLUMNS
            or body.cells[0][1]
            or not _following_grid(grids[j - 1], body)
            or not body.cells[0][0].strip().endswith((":", ":-"))
        ):
            continue
        prior = next((r for r in result if r.grid_indices[-1] == j - 1), None)
        i = prior.grid_indices[0] if prior else j - 1
        head = grids[i]
        if len(head.cells) < _MIN_COMPLETE_PANEL_HEADER_ROWS or len(head.cells[0]) < _MIN_HEADER_COLUMNS or not head.row_cells:
            continue
        if not any(_YEAR.fullmatch(v) for v in head.cells[0]):
            continue
        if not all(v.strip() for v in head.cells[1][1:-1]):
            continue
        # Align against the two header tiers alone, ignoring the preceding panel's body.
        header = replace(
            head,
            cells=head.cells[:2],
            row_cells=head.row_cells[:2],
            row_tops=head.row_tops[:2],
            bounds=(*head.bounds[:3], grids[j - 1].bounds[3]),
        )
        extra = _detached_values(0, [header, body], words, force_strict=True)
        if not extra:
            continue
        if prior:
            if prior.cells[:2] != extra.cells[:2]:
                continue
            result.remove(prior)
        else:
            prior = align_native_merged_headers(i, head, 2, words)
            if not prior or prior.cells[:2] != extra.cells[:2]:
                continue
        result.append(
            replace(
                prior,
                grid_indices=(*prior.grid_indices, j),
                bounds=(*prior.bounds[:3], body.bounds[3]),
                cells=prior.cells + extra.cells[2:],
                cell_spans=prior.cell_spans or head.spans(prior.cells),
            )
        )
        used.add(j)
    return result


def _nested_statistical_header(index: int, grids: list[PdfGrid], words: list[_PositionedWord]) -> StatisticalGrid | None:
    """Use a separately ruled heading to split a collapsed numeric table body."""
    grid = grids[index]
    if len(grid.cells) < _MIN_HEADER_RECOVERY_GRID_ROWS or len(grid.row_tops) != len(grid.cells):
        return None
    left, top, right, bottom = grid.bounds
    headers = [
        (i, header) for i, header in enumerate(grids)
        if i != index and 1 <= len(header.cells) <= _MAX_REPAIR_HEADER_ROWS and header.cells[0]
        and _MIN_MERGED_HEADER_COLUMNS <= len(header.cells[0]) <= _MAX_MERGED_HEADER_COLUMNS and len(header.cells[0]) > len(grid.cells[0])
        and abs(header.bounds[0] - left) <= _TABLE_EDGE_TOLERANCE
        and abs(header.bounds[2] - right) <= _TABLE_EDGE_TOLERANCE
        and top < header.bounds[1] < header.bounds[3] <= grid.row_tops[1]
        and sum(bool(_YEAR.fullmatch(word.text)) for word in words if _in_cell(word, header.bounds)) >= _MIN_NESTED_HEADER_YEAR_LABELS
    ]
    if len(headers) != 1:
        return None
    header_index, header = headers[0]
    width = len(header.cells[0])
    edges = sorted({x for row in header.row_cells for cell in row if cell for x in (cell[0], cell[2])})
    if len(edges) != width + 1 or any(len(row) != width for row in header.cells):
        return None
    rows = []
    bands = _row_words(grid, words)
    for row_index, (old, band) in enumerate(zip(grid.cells[1:], bands[1:], strict=True), 1):
        if row_index == len(grid.cells) - 1 and _TABLE_NOTE.match(" ".join(old).strip()):
            bottom = grid.row_tops[row_index]
            break
        row = _columns(band, edges[1:-1])
        before = [numeric_literal(value) for cell in old[1:-1] for value in cell.split()]
        after = [numeric_literal(value) for value in row[1:-1] if value]
        if before != after or len(after) < _MIN_ROW_VALUES or any(not _NUMERIC.fullmatch(v) for v in after):
            return None
        if not (old[0] or old[-1]):
            return None
        rows.append([old[0], *row[1:-1], old[-1]])
    if len(rows) < _MIN_DATA_ROWS:
        return None
    return StatisticalGrid(
        (index, header_index), (left, header.bounds[1], right, bottom), [*header.cells, *rows], len(header.cells),
        cell_spans=header.spans(header.cells), coverage_bounds=(header.bounds, (left, grid.row_tops[1], right, bottom)),
    )


def _ruled_value(text: str) -> bool:
    return bool(_NUMERIC.fullmatch(numeric_literal(text)) or _MONTH_MISSING.fullmatch(text) or text in _NO_VALUE)


def _ordered_header(words: list[_PositionedWord]) -> str:
    lines: list[list[_PositionedWord]] = []
    for word in sorted(words, key=lambda item: item.y):
        if not lines or word.y - lines[-1][0].y > _WORD_LINE_BASELINE_TOLERANCE_POINTS:
            lines.append([])
        lines[-1].append(word)
    labels = []
    for line in lines:
        rtl = sum(bool(re.search(r"[\u0621-\u064a]", word.text)) for word in line) > len(line) / 2
        labels.append(" ".join(word.text for word in sorted(line, key=lambda item: item.x, reverse=rtl)))
    return " ".join(labels)


def _packed_header_paths(
    header: PdfGrid, outer: Bounds, body_top: float, centers: list[float], words: list[_PositionedWord],
) -> tuple[list[list[str]], Bounds] | None:
    if len(header.cells) != len(header.row_cells) or any(
        len(row) != len(boxes) for row, boxes in zip(header.cells, header.row_cells, strict=True)
    ):
        return None
    boxes = list(dict.fromkeys(
        (cell, label.strip()) for row, geometry in zip(header.cells, header.row_cells, strict=True)
        for label, cell in zip(row, geometry, strict=True)
        if cell and label.strip() and cell[3] <= body_top + _ROW_EDGE_TOLERANCE
        and cell[2] - cell[0] < (outer[2] - outer[0]) * _MAX_NESTED_HEADER_WIDTH_RATIO
    ))
    if not boxes:
        return None
    top = min(cell[1] for cell, _ in boxes)
    bottom = max(cell[3] for cell, _ in boxes)
    head = (outer[0], top, outer[2], bottom)
    if len({match for word in words if _in_cell(word, head) for match in re.findall(YEAR_PATTERN, word.text)}) < _MIN_PACKED_HEADER_YEAR_LABELS:
        return None
    paths: list[list[str]] = [[] for _ in centers]
    cuts = [outer[0], *((a + b) / 2 for a, b in pairwise(centers)), outer[2]]
    for rect, label in sorted(boxes, key=lambda item: item[0][1]):
        left, start, right, end = rect
        slots = [i for i, x in enumerate(centers) if left <= x < right]
        if not slots:
            continue
        children = [
            box for box, _ in boxes if start < box[1] < end and left <= box[0] and box[2] <= right
            and box[2] - box[0] < right - left - _ROW_EDGE_TOLERANCE
        ] if len(slots) > 1 else []
        if children:
            split = min(box[1] for box in children)
            label = _ordered_header([word for word in words if _in_cell(word, (left, start, right, split))])
        years = label.split()
        if years and len(set(years)) == 1 and re.fullmatch(YEAR_PATTERN, years[0]):
            label = years[0]
        for col in slots:
            if label and label not in paths[col]:
                paths[col].append(label)
            if children and not any(box[0] <= centers[col] < box[2] for box in children):
                leaf = (max(left, cuts[col]), split, min(right, cuts[col + 1]), end)
                label_in_column = _ordered_header([word for word in words if _in_cell(word, leaf)])
                if not label_in_column:
                    return None
                paths[col].append(label_in_column)
    # A detached header can omit the left or right row-label cell.
    for col in (0, len(paths) - 1):
        if not paths[col]:
            leaf = (cuts[col], top, cuts[col + 1], bottom)
            label = _ordered_header([word for word in words if _in_cell(word, leaf)])
            if label and all(c.isalpha() or c.isspace() for c in label):
                paths[col].append(label)
    if not all(paths) or len({tuple(s.casefold() for s in path) for path in paths}) != len(paths):
        return None
    return paths, head


def _packed_statistical_rows(index: int, grids: list[PdfGrid], words: list[_PositionedWord]) -> StatisticalGrid | None:
    """Recover measured columns when the physical body cells span several printed numbers."""
    grid = grids[index]
    if (
        len(grid.cells) < _MIN_RECOVERED_GRID_ROWS or len(grid.cells) != len(grid.row_tops) or len(grid.row_cells) != len(grid.cells)
        or any(len(row) != len(boxes) for row, boxes in zip(grid.cells, grid.row_cells, strict=True))
    ):
        return None
    bands = _row_words(grid, words)
    for first in range(1, min(8, len(bands) - 3)):
        row = grid.cells[first]
        cell_boxes = grid.row_cells[first]
        occupied = [(box, value) for box, value in zip(cell_boxes, row) if box and value.strip()]
        if len(occupied) < _MIN_OCCUPIED_GRID_VALUES:
            continue
        (left, label_left), (right, label_right) = occupied[0], occupied[-1]
        if not any(c.isalpha() for c in label_left) or not any(c.isalpha() for c in label_right):
            continue
        raw = [word for box, value in occupied[1:-1] for word in value.split()]
        if len(raw) < _MIN_RECOVERED_RAW_VALUES or len(raw) <= len(occupied) - 2 or not all(map(_ruled_value, raw)):
            continue
        lanes = left[2], right[0]
        anchors = sorted(w.x for w in bands[first] if lanes[0] <= w.x < lanes[1] and _ruled_value(w.text))
        if len(anchors) != len(raw) or min(b - a for a, b in pairwise(anchors)) < _MIN_ANCHOR_GAP_POINTS:
            continue
        centers = [(left[0] + left[2]) / 2, *anchors, (right[0] + right[2]) / 2]
        top = grid.row_tops[first]
        match = _packed_header_paths(grid, grid.bounds, top, centers, words)
        indices = (index,)
        if not match:
            nested = [
                (i, h) for i, h in enumerate(grids) if i != index and grid.bounds[1] < h.bounds[1] < h.bounds[3] <= top
                and h.bounds[0] <= anchors[0] and anchors[-1] < h.bounds[2]
                and grid.bounds[0] - 1 <= h.bounds[0] and h.bounds[2] <= grid.bounds[2] + 1
            ]
            if len(nested) != 1:
                continue
            head_index, head_grid = nested[0]
            match = _packed_header_paths(head_grid, grid.bounds, top, centers, words)
            indices = (index, head_index)
        if not match:
            continue
        paths, header = match
        body = []
        bottom = grid.bounds[3]
        tolerance = min(b - a for a, b in pairwise(anchors)) * _ANCHOR_COLUMN_TOLERANCE_RATIO
        for r in range(first, len(bands)):
            band = bands[r]
            current = grid.cells[r]
            note = " ".join(current).strip()
            if (_TABLE_NOTE.match(note) or re.match(r"\(\d{1,2}\)\s*[A-Za-z\u0621-\u064a]", note)) and not any(current[1:]):
                bottom = grid.row_tops[r]
                break
            if r == len(bands) - 1:
                # A nested footer can share the last apparent ruled band.
                # Keep its text outside the table when its baseline is separate.
                footers = [
                    w.y for w in band if w.text.casefold().strip("():-* ")
                    in {"source", "provisional", "المصدر", "مبدئي", "مبدئى"}
                ]
                if footers and min(footers) - grid.row_tops[r] > _MAX_FOOTER_GAP_POINTS:
                    bottom = min(footers) - 3
                    band = [w for w in band if w.y < bottom]
            values = sorted((w for w in band if lanes[0] <= w.x < lanes[1]), key=lambda w: w.x)
            tokens = [
                token for box, value in zip(grid.row_cells[r], current, strict=True)
                if box and box[0] >= lanes[0] - 1 and box[2] <= lanes[1] + 1
                for token in value.split()
            ]
            if len(values) != len(anchors) or not all(_ruled_value(w.text) for w in values) or not all(map(_ruled_value, tokens)) or any(
                abs(w.x - x) > tolerance for w, x in zip(values, anchors, strict=True)
            ):
                return None
            # The native reader can retain a styled dash that the table reader
            # drops. The ordered sequence of actual numbers must still agree.
            native_numbers = [numeric_literal(w.text) for w in values if _NUMERIC.fullmatch(numeric_literal(w.text))]
            table_numbers = [numeric_literal(v) for v in tokens if _NUMERIC.fullmatch(numeric_literal(v))]
            if native_numbers != table_numbers or len(tokens) > len(values):
                return None
            row_bottom = grid.row_tops[r + 1] if r + 1 < len(grid.row_tops) else bottom
            left_labels, right_labels = [], []
            for box, value in zip(grid.row_cells[r], current, strict=True):
                if box and value.strip() and box[3] <= row_bottom + 1:
                    if box[2] <= lanes[0] + 1:
                        left_labels.append(value)
                    elif box[0] >= lanes[1] - 1:
                        right_labels.append(value)
            labels = [
                " ".join(left_labels) or _ordered_header([w for w in band if w.x < lanes[0]]),
                " ".join(right_labels) or _ordered_header([w for w in band if w.x >= lanes[1]]),
            ]
            if not all(any(c.isalpha() for c in label) for label in labels):
                return None
            body.append([labels[0], *(w.text for w in values), labels[1]])
        else:
            r = len(bands)
        if len(body) < _MIN_RECOVERED_BODY_ROWS or (r < len(bands) and bottom != grid.row_tops[r]):
            continue
        bounds = (grid.bounds[0], header[1], grid.bounds[2], bottom)
        return StatisticalGrid(
            indices, bounds, [["\n".join(path) for path in paths], *body], 1,
            column_header_paths=paths, coverage_bounds=(header, (bounds[0], top, bounds[2], bottom)),
            extraction_method="s3dyeh-verified-row-bands",
        )
    return None


def _paired_measure_rows(index: int, grid: PdfGrid, words: list[_PositionedWord]) -> StatisticalGrid | None:
    """Recover sparse layout grids with a printed share-and-amount column for each group."""
    if (
        len(grid.cells) < _MIN_GRID_BODY_ROWS or len(grid.cells) != len(grid.row_cells) or len(grid.cells) != len(grid.row_tops)
        or any(len(row) != len(grid.cells[0]) for row in (*grid.cells, *grid.row_cells))
    ):
        return None
    bands = _row_words(grid, words)
    for start in range(2, min(10, len(grid.cells) - 5)):
        populated = [i for i, v in enumerate(grid.cells[start]) if v.strip()]
        if len(populated) not in {5, 7, 9}:
            continue
        numeric, label = populated[:-1], populated[-1]
        if not all(_NUMERIC.fullmatch(numeric_literal(grid.cells[start][c])) for c in numeric):
            continue
        measure_row = grid.cells[start - 1]
        if any(numeric_literal(measure_row[a].strip()) != "%" or measure_row[b].strip() for a, b in zip(numeric[::2], numeric[1::2], strict=True)):
            continue
        paths = []
        group_row = grid.cells[start - 2]
        for a, b in zip(numeric[::2], numeric[1::2], strict=True):
            cell = grid.row_cells[start - 2][a]
            second = grid.row_cells[start][b]
            group = group_row[a].strip()
            if not cell or not second or not group or not cell[0] <= (second[0] + second[2]) / 2 < cell[2]:
                break
            amount = "القيمة" if re.search(r"[\u0621-\u064a]", group) else "Amount"
            paths.extend(([group, "%"], [group, amount]))
        if len(paths) != len(numeric) or len({tuple(path) for path in paths}) != len(paths):
            continue
        row_label = [v.strip() for v in (group_row[label], measure_row[label]) if v.strip()]
        if not row_label:
            continue
        paths.append(row_label)
        body = []
        end = None
        excluded = set(range(len(group_row))) - set(populated)
        for r in range(start, len(grid.cells)):
            row = [grid.cells[r][c].strip() for c in populated]
            if any(tokens and all(map(_ruled_value, tokens)) for i in excluded if (tokens := grid.cells[r][i].split())):
                return None
            if not any(row) and end is not None:
                continue
            if end is not None or not any(c.isalpha() for c in row[-1]) or not all(_NUMERIC.fullmatch(numeric_literal(v)) for v in row[:-1]):
                return None
            for col, value in zip(numeric, row[:-1], strict=True):
                box = grid.row_cells[r][col]
                hits = [numeric_literal(w.text) for w in bands[r] if box and _in_cell(w, box)]
                if hits != [numeric_literal(value)]:
                    return None
            body.append(row)
            if row[-1].casefold() in VOCABULARY["totals"]:
                end = r
        if end is None or len(body) < _MIN_MEASURE_BODY_ROWS or not _measure_totals_match(body):
            continue
        left = grid.row_cells[start][numeric[0]]
        right = grid.row_cells[start][label]
        if not left or not right:
            continue
        top = grid.row_tops[start - 2]
        bottom = grid.row_tops[end + 1] if end + 1 < len(grid.row_tops) else grid.bounds[3]
        bounds = (left[0], top, right[2], bottom)
        return StatisticalGrid(
            (index,), bounds, [["\n".join(path) for path in paths], *body], 1,
            column_header_paths=paths, coverage_bounds=(bounds,), extraction_method="s3dyeh-paired-measures",
        )
    return None


def _measure_totals_match(rows: list[list[str]]) -> bool:
    for col, texts in enumerate(zip(*(row[:-1] for row in rows), strict=True)):
        values = [Decimal(numeric_literal(text).replace(",", "").rstrip("%")) for text in texts]
        if col % 2 == 0 and values[-1] != PERCENT:
            return False
        tolerance = sum(Decimal("0.5") * Decimal(10) ** v.as_tuple().exponent for v in values)
        if abs(sum(values[:-1]) - values[-1]) > tolerance:
            return False
    return True


def recover_unresolved_statistical_grid(
    index: int, grids: list[PdfGrid], words: list[_PositionedWord], cells: list[list[str]], header_rows: int,
) -> StatisticalGrid | None:
    """Try a source-verified repair for packed values or empty layout columns."""
    body = cells[header_rows:]
    if not body or any(len(row) != len(cells[0]) for row in cells):
        return None
    packed = any(
        len(parts) > 1 and all(map(_ruled_value, parts))
        for row in cells for cell in row if (parts := cell.split())
    )
    empty_columns = sum(not any(value.strip() for value in column) for column in zip(*body, strict=True))
    if not packed and empty_columns < _MIN_UNRESOLVED_EMPTY_COLUMNS:
        return None
    result = _packed_statistical_rows(index, grids, words) or _paired_measure_rows(index, grids[index], words)
    if result and (packed or len(result.cells[0]) < len(cells[0])):
        return result
    return None


def repair_statistical_grids(
    page: Page,
    origin: tuple[float, float],
    grids: list[PdfGrid],
    *,
    positioned_words: list[_PositionedWord] | None = None,
) -> list[StatisticalGrid]:
    """Rebuild broken grids only when every data band has a trustworthy alignment."""
    words = _display_words(page, origin) if positioned_words is None else positioned_words
    repaired: list[StatisticalGrid] = []
    consumed: set[int] = set()
    for index, grid in enumerate(grids):
        if index in consumed or not grid.row_tops:
            continue
        grouped = (
            _nested_statistical_header(index, grids, words)
            or _parallel_header_words(index, grid, words)
            or _year_pairs(index, grid, words)
            or _monthly_panel(index, grids, words)
            or _with_side_labels(index, grids, words)
            or _detached_values(index, grids, words)
            or _numeric_panel(index, grids, words)
            or _grouped_year_grid(index, grids, words)
            or _demographic_grid(index, grids, words)
            or _monthly_year_grid(index, grids, words)
        )
        if grouped:
            repaired.append(grouped)
            consumed.update(grouped.grid_indices)
            continue
        bands = _row_words(grid, words)
        monthly = _monthly_grid(index, grid, bands)
        if monthly:
            repaired.append(monthly)
            continue
        panels = _separate_period_panels(index, grid, bands)
        if panels:
            repaired.extend(panels)
            continue
        for year_row, band in enumerate(bands[:_MAX_HEADER_BANDS]):
            boundaries = _year_columns(band)
            if not boundaries:
                continue
            heading = _columns(band, boundaries)
            if not (heading[0] or heading[-1]):
                continue
            # An independent header grid may be followed by a collapsed body grid.
            body_index = index
            body = grid
            body_bands = bands[year_row + 1 :]
            if (
                not any(body_bands)
                and index + 1 < len(grids)
                and grids[index + 1].row_tops
                and _following_grid(grid, grids[index + 1])
            ):
                body_index = index + 1
                body = grids[body_index]
                body_bands = _row_words(body, words)
            if body_index == index and not _collapsed_rows(grid.cells[year_row + 1 :], len(heading)):
                continue
            qualifier = []
            if (
                body_bands
                and (unit_band := body_bands[0])
                and all(word.text.casefold().rstrip(".") in _COUNT_HEADING for word in unit_band)
            ):
                label = " ".join(word.text for word in unit_band)
                qualifier = [["", *([label] * (len(heading) - 2)), ""]]
                body_bands = body_bands[1:]
            data = _body_rows(body_bands, boundaries)
            if data is None:
                if body_index != index and (
                    before_panel := _detached_annual_grid_before_full_width_panel(index, grid, body, words)
                ):
                    consumed.update(before_panel.grid_indices)
                    repaired.append(before_panel)
                    break
                continue
            prefix = [
                [" ".join(word.text for word in row), *([""] * (len(heading) - 1))] for row in bands[:year_row] if row
            ]
            indices = (index,) if body_index == index else (index, body_index)
            consumed.update(indices)
            repaired.append(
                StatisticalGrid(
                    indices,
                    (
                        min(grid.bounds[0], body.bounds[0]),
                        grid.bounds[1],
                        max(grid.bounds[2], body.bounds[2]),
                        body.bounds[3],
                    ),
                    [*prefix, heading, *qualifier, *data],
                    len(prefix) + len(qualifier) + 1,
                )
            )
            break
    return _complete_panels(repaired, grids, words)
