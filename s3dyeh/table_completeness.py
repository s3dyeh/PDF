"""Independently compare printed row and column positions with extracted PDF tables."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from itertools import pairwise
from statistics import median

import pymupdf

from .book import search_key
from .pdf import Page, Table, _crop
from .statistical_checks import literal_number, year
from .tables import _display_words, _ordered_header, _PositionedWord

# Extraction tolerances and evidence requirements.
_MIN_NUMERIC_LINE_VALUES = 2
_SINGLE_LABEL_EXPECTED_COLUMNS = 3
_MIN_PACKED_NUMERIC_TOKENS = 2
_COMPARISON_CARD_GRID_ROWS = 3
_COMPARISON_CARD_GRID_COLUMNS = 3
_COMPARISON_CARD_YEAR_COUNT = 2
_MIN_MISSING_BAND_VALUES = 2
_MIN_COMPLETE_TABLE_COLUMNS = 2
_MIN_PAIRED_YEAR_VALUES = 3
_MIN_MATCHED_ROW_RUN = 3
_MIN_LABEL_LANE_SIZE = 3
_MIN_RECONSTRUCTED_ROWS = 3
_MIN_PACKED_ROW_COUNT = 3
_MIN_COMPLETE_TABLE_ROWS = 3
_MIN_RASTER_LINE_SEPARATION_PIXELS = 3
_MIN_RASTER_GRID_LINES = 3
_MAX_YEAR_HEADER_BASELINE_DELTA_POINTS = 4
_MIN_VERIFIED_VALUE_INSTANCES = 4

_MIN_ROW_NUMBER_COUNT = 6
_MAX_RECONSTRUCTED_LABEL_LENGTH = 140
_MAX_RECONSTRUCTED_COLUMN_X_SPREAD_POINTS = 8
_MIN_RECONSTRUCTED_COLUMN_VALUES = 6
_MIN_REVIEW_CROP_PIXELS = 32
_DARK_REVIEW_PIXEL_THRESHOLD = 160
_MIN_REVIEW_TABLE_ROWS = 6
_MIN_FRAGMENT_ASPECT_RATIO = 1.5
_FRAGMENT_PREVIOUS_ROW_HEIGHT_RATIO = 0.75
_FRAGMENT_LABEL_AXIS_MARGIN_RATIO = 0.15
_FRAGMENT_LABEL_VERTICAL_GAP_POINTS = 6
_FRAGMENT_BODY_MARGIN_RATIO = 0.1
_MIN_FRAGMENT_ROW_PITCH_POINTS = 8
_FRAGMENT_ROW_PITCH_TOLERANCE = 0.35
_FRAGMENT_EXPECTED_ROW_TOLERANCE = 0.3
_BILINGUAL_LABEL_BASELINE_TOLERANCE = 0.22
_MAX_ABOVE_TABLE_SEARCH_POINTS = 85
_MAX_BELOW_TABLE_SEARCH_POINTS = 60
_TABLE_SEARCH_HEIGHT_MARGIN_RATIO = 0.6
_NUMERIC_LINE_BASELINE_TOLERANCE_EM = 0.27
_MIN_NUMERIC_LINE_WIDTH_EM = 2.8
_MIN_SEPARATE_LINE_PITCH_EM = 0.8
_NUMERIC_COLUMN_ALIGNMENT_TOLERANCE_EM = 0.85
_MIN_SERIES_ROW_PITCH_EM = 0.85
_SERIES_ROW_PITCH_TOLERANCE = 0.28
_MIN_SERIES_TABLE_HEIGHT_COVERAGE = 0.45
_MAX_SERIES_TABLE_TOP_OFFSET_RATIO = 0.4
_MIN_SERIES_COLUMN_SPACING_EM = 1.6
_SERIES_LABEL_BASELINE_TOLERANCE = 0.36
_SERIES_LABEL_BOUNDS_MARGIN_EM = 0.25
_MIN_SERIES_STUB_SEPARATION_EM = 1.5
_SERIES_NUMBER_REGION_TOP_MARGIN = 0.35
_SERIES_NUMBER_REGION_BOTTOM_MARGIN = 0.55
_SERIES_HEADER_SEARCH_PITCH = 2.2
_MAX_SERIES_HEADER_SEARCH_POINTS = 105
_HEADER_LABEL_AXIS_GAP_TOLERANCE = 0.47
_MERGED_HEADER_CENTER_TOLERANCE = 0.10
_MERGED_HEADER_CHILD_VERTICAL_EM = 0.65
_LABEL_NUMBER_BASELINE_TOLERANCE_EM = 0.3
_MISSING_ROW_MIDPOINT_TOLERANCE_EM = 0.5
_MAX_EXTENDED_SERIES_MARGIN_POINTS = 180
_EXTENDED_SERIES_WIDTH_MARGIN_RATIO = 0.85
_MIN_DARK_GRID_LINE_COVERAGE = 0.85
_FURTHER_SERIES_WIDTH_MARGIN_RATIO = 0.5
_MIN_OVERLAPPING_SOURCE_BLOCK_AREA = 0.5


Rect = pymupdf.Rect
Word = _PositionedWord


def _bounds(words: list[_PositionedWord]) -> Rect:
    box = Rect()
    for word in words:
        if word.bounds:
            box |= Rect(word.bounds)
    return box


def _year_grid(fragment: Rect, words: list[_PositionedWord]) -> tuple[Rect, list[list[str]]] | None:
    """A narrow label strip may start below the first row and omit both measures."""
    if fragment.height < _MIN_FRAGMENT_ASPECT_RATIO * fragment.width:
        return None
    headers = [
        w
        for w in words
        if fragment.y0 - fragment.height * _FRAGMENT_PREVIOUS_ROW_HEIGHT_RATIO <= w.y < fragment.y0
        and abs(w.x - (fragment.x0 + fragment.x1) / 2) < 2 * fragment.width
        and year(w.text)
    ]
    pairs = [
        (a, b)
        for a in headers
        for b in headers
        if a.x < fragment.x0 and b.x > fragment.x1 and abs(a.y - b.y) <= _MAX_YEAR_HEADER_BASELINE_DELTA_POINTS and year(a.text) != year(b.text)
    ]
    if not pairs:
        return None
    left, right = max(pairs, key=lambda pair: min(w.y for w in pair))
    margin = (right.x - left.x) * _FRAGMENT_LABEL_AXIS_MARGIN_RATIO
    nearby = [
        w
        for w in words
        if left.x - margin <= w.x <= right.x + margin
        and max(left.y, right.y) + _FRAGMENT_LABEL_VERTICAL_GAP_POINTS < w.y < fragment.y1 + fragment.height * _FRAGMENT_BODY_MARGIN_RATIO
    ]
    numbers = [w for w in nearby if literal_number(w.text) is not None]
    columns = [sorted((w for w in numbers if abs(w.x - head.x) <= margin), key=lambda w: w.y) for head in (left, right)]
    first, second = columns
    if len(first) < _MIN_PAIRED_YEAR_VALUES or len(first) != len(second) or len(numbers) != 2 * len(first):
        return None
    gaps = [b.y - a.y for a, b in pairwise(first)]
    pitch = median(gaps)
    if pitch < _MIN_FRAGMENT_ROW_PITCH_POINTS or any(abs(step - pitch) > _FRAGMENT_ROW_PITCH_TOLERANCE * pitch for step in gaps):
        return None
    if first[0].y > fragment.y0 + pitch or first[-1].y < fragment.y1 - pitch:
        return None
    # A following aligned pair just below a truncated fragment is another
    # data row. Never approve a partial series ending at the old crop.
    if any(
        abs(w.y - first[-1].y - pitch) < _FRAGMENT_EXPECTED_ROW_TOLERANCE * pitch
        and min(abs(w.x - head.x) for head in (left, right)) <= margin
        and literal_number(w.text) is not None
        for w in words
    ):
        return None
    body = []
    reference = [[left.text, "", right.text]]
    for a, b in zip(first, second, strict=True):
        label = [
            w
            for w in nearby
            if left.x + margin < w.x < right.x - margin
            and abs(w.y - (a.y + b.y) / 2) < pitch * _FRAGMENT_EXPECTED_ROW_TOLERANCE
            and any(c.isalpha() for c in w.text)
        ]
        if not label or abs(a.y - b.y) > _BILINGUAL_LABEL_BASELINE_TOLERANCE * pitch:
            return None
        body.extend([a, *label, b])
        reference.append([a.text, _ordered_header(label), b.text])
    return _bounds([left, right, *body]) + (-8, -8, 8, 8), reference


def _key(text: str) -> str:
    return search_key(text).replace(" ", "")


@dataclass
class _Grid:
    bounds: Rect
    rows: list[list[str]]
    label: int
    method: str


def _lines(words: list[Word], tolerance: float) -> list[list[Word]]:
    lines: list[list[Word]] = []
    for w in sorted(words, key=lambda w: w.y):
        if not lines or w.y - lines[-1][0].y > tolerance:
            lines.append([])
        lines[-1].append(w)
    return [sorted(line, key=lambda w: w.x) for line in lines]


def _field(words: list[Word]) -> str:
    # Numbers inside a range belong to the row label. Give mixed-script
    # Arabic lines a consistent reading direction even when digits dominate.
    parts = []
    for line in _lines(words, 3):
        if any(re.search("[ء-ي]", w.text) for w in line):
            line.reverse()
        # Font repair can expose a lam-alef ligature as its own PDF word.
        # Rejoin only touching Arabic runs. Never combine adjacent digits.
        text = line[0].text
        for a, b in pairwise(line):
            boundary = a.text[-1:] + b.text[:1]
            join = (
                abs(a.bounds[0] - b.bounds[2]) < 1
                and re.fullmatch(r"[ء-ي\ufe70-\ufefc]{2}", boundary)
                and re.search(r"[\ufe70-\ufefc]", boundary)
            )
            text += ("" if join else " ") + b.text
        text = re.sub(r"[\ufe70-\ufefc]", lambda m: unicodedata.normalize("NFKC", m[0]), text)
        parts.append(text.replace(")%(", "(%)"))
    return " ".join(parts)


def _series(words: list[Word], box: Rect) -> _Grid | None:
    """Find repeated numeric centres independently of the parser's cell count.

    Limit automatic reconstruction to regular tables with one text lane, unambiguous
    headers and a single printed token per measure. Ragged layouts are inconclusive.
    """
    here = [
        w
        for w in words
        if box.x0 - 3 <= w.x <= box.x1 + 3
        and box.y0 - min(_MAX_ABOVE_TABLE_SEARCH_POINTS, box.height * _TABLE_SEARCH_HEIGHT_MARGIN_RATIO) <= w.y <= box.y1 + min(_MAX_BELOW_TABLE_SEARCH_POINTS, box.height * _TABLE_SEARCH_HEIGHT_MARGIN_RATIO)
    ]
    numbers = [w for w in here if literal_number(w.text) is not None]
    if len(numbers) < _MIN_ROW_NUMBER_COUNT:
        return None
    em = median(w.bounds[3] - w.bounds[1] for w in numbers)
    lines = _lines(numbers, max(2, em * _NUMERIC_LINE_BASELINE_TOLERANCE_EM))
    # Values inside a text range are not measures. Recurring numeric columns
    # must be horizontally stable across at least three independent rows.
    runs: list[list[list[Word]]] = []
    for index, line in enumerate(lines):
        if len(line) < _MIN_NUMERIC_LINE_VALUES or line[-1].x - line[0].x < _MIN_NUMERIC_LINE_WIDTH_EM * em:
            continue
        if (
            index
            and line[0].y - lines[index - 1][0].y < _MIN_SEPARATE_LINE_PITCH_EM * em
            and lines[index - 1][0].x < line[0].x
            and lines[index - 1][-1].x > line[-1].x
        ):
            continue
        if (
            not runs
            or len(runs[-1][0]) != len(line)
            or any(abs(a.x - b.x) > em * _NUMERIC_COLUMN_ALIGNMENT_TOLERANCE_EM for a, b in zip(runs[-1][0], line, strict=True))
        ):
            runs.append([])
        runs[-1].append(line)
    matches = [r for r in runs if len(r) >= _MIN_MATCHED_ROW_RUN and r[0][0].y <= box.y1 and r[-1][0].y >= box.y0]
    if len(matches) != 1:
        return None
    run = matches[0]
    ys = [median(w.y for w in line) for line in run]
    pitch = median(b - a for a, b in pairwise(ys))
    if pitch < max(_MIN_FRAGMENT_ROW_PITCH_POINTS, em * _MIN_SERIES_ROW_PITCH_EM) or any(abs(b - a - pitch) > _SERIES_ROW_PITCH_TOLERANCE * pitch for a, b in pairwise(ys)):
        return None
    if ys[-1] - ys[0] < _MIN_SERIES_TABLE_HEIGHT_COVERAGE * box.height or ys[0] > box.y0 + max(pitch * 2, box.height * _MAX_SERIES_TABLE_TOP_OFFSET_RATIO):
        return None
    xs = [median(w.x for w in col) for col in zip(*run, strict=True)]
    if any(b - a < em * _MIN_SERIES_COLUMN_SPACING_EM for a, b in pairwise(xs)):
        return None
    body = []
    label_x = []
    used = []
    for y, line in zip(ys, run, strict=True):
        labels = [w for w in here if abs(w.y - y) < pitch * _SERIES_LABEL_BASELINE_TOLERANCE and w not in line]
        if not labels or not any(any(c.isalpha() for c in w.text) for w in labels):
            return None
        bounds = _bounds(labels)
        if any(bounds.x0 - em * _SERIES_LABEL_BOUNDS_MARGIN_EM < x < bounds.x1 + em * _SERIES_LABEL_BOUNDS_MARGIN_EM for x in xs):
            return None
        label_x.append((bounds.x0 + bounds.x1) / 2)
        used.extend([*line, *labels])
        body.append([w.text for w in line] + [_field(labels)])
    center = median(label_x)
    axes = sorted([*xs, center])
    label = axes.index(center)
    if min(abs(center - x) for x in xs) < _MIN_SERIES_STUB_SEPARATION_EM * em or any(
        min(axes, key=lambda x: abs(x - v)) != center for v in label_x
    ):
        return None
    for row in body:
        row.insert(label, row.pop())
    # Do not drop numbers from intermediate lines or allow a value to drift
    # into a label. A line of years can be a header only above the first row.
    if any(w not in used for w in numbers if ys[0] - _SERIES_NUMBER_REGION_TOP_MARGIN * pitch < w.y < ys[-1] + _SERIES_NUMBER_REGION_BOTTOM_MARGIN * pitch):
        return None
    above = [w for w in here if ys[0] - min(_SERIES_HEADER_SEARCH_PITCH * pitch, _MAX_SERIES_HEADER_SEARCH_POINTS) <= w.y < ys[0] - _SERIES_LABEL_BASELINE_TOLERANCE * pitch]
    header = [[] for _ in axes]
    for word in above:
        j = min(range(len(axes)), key=lambda j: abs(axes[j] - word.x))
        gap = min(abs(x - axes[j]) for x in axes if x != axes[j])
        if abs(word.x - axes[j]) > gap * _HEADER_LABEL_AXIS_GAP_TOLERANCE:
            # A shared parent sits between two distinct child headings.
            pair = next(((a, b) for a, b in pairwise(axes) if abs((a + b) / 2 - word.x) < _MERGED_HEADER_CENTER_TOLERANCE * (b - a)), None)
            if (
                pair
                and any(c.isalpha() for c in word.text)
                and all(any(w.y > word.y + em * _MERGED_HEADER_CHILD_VERTICAL_EM and abs(w.x - x) < em for w in above) for x in pair)
            ):
                for x in pair:
                    header[axes.index(x)].append(word)
                continue
            return None
        header[j].append(word)
    names = [_field(col) for col in header]
    if any(not name and j != label for j, name in enumerate(names)):
        return None
    if len(set(map(_key, names))) != len(names) or any(
        text and not year(text) and not any(c.isalpha() for c in text) for text in names
    ):
        return None
    if any(
        literal_number(w.text) is not None
        and not year(w.text)
        and not any(
            other != w and abs(w.y - other.y) < em * _LABEL_NUMBER_BASELINE_TOLERANCE_EM and any(c.isalpha() for c in other.text) for other in col
        )
        for col in header
        for w in col
    ):
        return None
    if any(year(w.text) for w in used if all(w not in line for line in run)):
        return None
    if any(len(name) > _MAX_RECONSTRUCTED_LABEL_LENGTH or "\ufffd" in name for name in names):
        return None
    return _Grid(_bounds([*above, *used]) + (-4, -4, 4, 4), [names, *body], label, "aligned_columns")


def _consistent(grid: _Grid) -> bool:
    labels = [_key(row[grid.label]) for row in grid.rows[1:]]
    return len(set(labels)) == len(labels) and all(labels)


def _match(cells: list[list[str]], grid: _Grid) -> str:
    """Require an ordered, lossless subset of source cells before filling a gap."""
    expected = [list(map(_key, row)) for row in grid.rows]
    actual = [list(map(_key, row)) for row in cells if any(s.strip() for s in row)]
    if not actual or not _consistent(grid):
        return "inconclusive"
    if actual == expected:
        return "matched"
    # A fragmented grid may split a single row over several sparse lines.
    # Require every printed measure, in the same order, with no additions.
    packed = [v for row in actual for v in row if v]
    if (
        len(actual) > len(expected)
        and all(literal_number(v) is not None for v in packed)
        and packed == [v for row in expected[1:] for i, v in enumerate(row) if i != grid.label]
    ):
        return "recovered"
    labels = [r[grid.label] for r in expected[1:]]
    if all(len(row) == 1 for row in actual):
        lane = [r[0] for r in actual]
        if len(lane) >= _MIN_LABEL_LANE_SIZE and all(v in labels for v in lane) and lane == [v for v in labels if v in lane]:
            return "recovered"
        # A packed row must agree as a whole. Right-to-left PDF extraction
        # can reverse the measures around the same central label.
        if len(actual) == len(labels) and any(
            all(cell == "".join(row[::direction]) for cell, row in zip(lane, expected[1:], strict=True))
            for direction in (1, -1)
        ):
            return "recovered"
        if len(expected[0]) == _SINGLE_LABEL_EXPECTED_COLUMNS and grid.label == 1 and all(expected[0]) and len(actual) < len(labels):
            # A single text block can contain several lines including the
            # headers. Check all source tokens and every paired measurement.
            flat = [_key(w) for row in cells for cell in row for w in cell.split()]
            printed = [_key(w) for row in grid.rows for cell in row for w in cell.split()]
            if Counter(flat) == Counter(printed) and all(
                row[0] + row[2] in "".join(lane) and row[1] in "".join(lane) for row in expected[1:]
            ):
                return "recovered"
        return "inconclusive"
    if len(actual) < _MIN_RECONSTRUCTED_ROWS or not all(len(row) == len(actual[0]) for row in actual):
        return "inconclusive"
    if not all(v in expected[0] for v in actual[0]):
        return "inconclusive"
    indices = [expected[0].index(v) for v in actual[0]]
    if indices != sorted(set(indices)) or grid.label not in indices:
        return "inconclusive"
    label = indices.index(grid.label)
    keys = [row[label] for row in actual[1:]]
    if not all(key in labels for key in keys) or len(set(keys)) != len(keys):
        return "inconclusive"
    if keys != [v for v in labels if v in keys]:
        return "conflict"
    for row in actual[1:]:
        source = expected[1 + labels.index(row[label])]
        if any(value and value != source[j] for value, j in zip(row, indices, strict=True)):
            return "conflict"
    return "recovered"


def _coverage(box: Rect, cells: list[list[str]], words: list[Word], record: dict) -> str:
    """Compare printed numeric tokens including duplicates. Coverage alone never releases a table."""
    inside = [w for w in words if box.x0 <= w.x <= box.x1 and box.y0 <= w.y <= box.y1]

    def token(text: str) -> str:
        return search_key(text).replace(",", "")

    values = [w for w in inside if literal_number(w.text) is not None]
    observed = Counter(token(w.text) for w in values)
    parsed = Counter(token(t) for row in cells for cell in row for t in cell.split() if literal_number(t) is not None)
    if not observed or not parsed:
        return "inconclusive"
    record.update(printed_numbers=observed.total(), parsed_numbers=parsed.total())
    # A well-formed outer rectangle can contain an entire table in one cell.
    # Check actual horizontal positions before flagging a multiline note.
    if not any(literal_number(s) is not None for row in cells for s in row):
        for row in cells:
            for cell in row:
                packed = [
                    line.split()
                    for line in cell.splitlines()
                    if len(line.split()) >= _MIN_PACKED_NUMERIC_TOKENS and all(literal_number(s) is not None for s in line.split())
                ]
                if len(packed) < _MIN_PACKED_ROW_COUNT or len({len(line) for line in packed}) != 1:
                    continue
                positioned = _lines(values, 4)
                for i in range(len(positioned) - len(packed) + 1):
                    run = positioned[i : i + len(packed)]
                    if [[token(w.text) for w in line] for line in run] != [[token(t) for t in row] for row in packed]:
                        continue
                    if all(max(w.x for w in col) - min(w.x for w in col) < _MAX_RECONSTRUCTED_COLUMN_X_SPREAD_POINTS for col in zip(*run, strict=True)):
                        record.update(source_rows=len(run), source_columns=len(run[0]))
                        return "collapsed_rows"
    if observed == parsed:
        return "numeric_coverage"
    # Comparison cards often use a shared year legend and a separately
    # positioned percent glyph. This is weaker evidence than a cell match.
    if len(cells) == _COMPARISON_CARD_GRID_ROWS and all(len(r) == _COMPARISON_CARD_GRID_COLUMNS for r in cells) and all(year(r[0]) for r in cells[1:]):
        years = Counter(token(r[0]) for r in cells[1:])
        percent = sum(w.text in {"%", "٪"} for w in inside)
        needed = parsed - observed
        present = Counter(token(w.text) for w in words if year(w.text))
        candidate = observed.copy()
        candidate.update((needed & years) & present)
        for value in needed:
            if value.endswith(("%", "٪")) and percent and candidate[value[:-1]]:
                candidate[value[:-1]] -= 1
                candidate[value] += 1
                percent -= 1
        if candidate == parsed and len(years) == _COMPARISON_CARD_YEAR_COUNT:
            return "contextual_numbers"
    record.update(unassigned_numbers=(observed - parsed).total(), unmatched_numbers=(parsed - observed).total())
    if parsed - observed or len(values) < _MIN_RECONSTRUCTED_COLUMN_VALUES or parsed.total() < _MIN_VERIFIED_VALUE_INSTANCES:
        return "inconclusive"
    # A missing band must cover the same two or more axes as its neighbours.
    # Never infer absence from the count alone, totals or a header year.
    missing = observed - parsed
    em = median(w.bounds[3] - w.bounds[1] for w in values)
    lines = _lines(values, max(2, _NUMERIC_LINE_BASELINE_TOLERANCE_EM * em))
    for i in range(1, len(lines) - 1):
        prev, row, nxt = lines[i - 1 : i + 2]
        if len(row) < _MIN_MISSING_BAND_VALUES or not len(prev) == len(row) == len(nxt):
            continue
        if any(missing[token(w.text)] != observed[token(w.text)] or year(w.text) for w in row):
            continue
        if (
            all(parsed[token(w.text)] for w in [*prev, *nxt])
            and all(max(abs(a.x - b.x), abs(b.x - c.x)) < em for a, b, c in zip(prev, row, nxt, strict=True))
            and abs(nxt[0].y + prev[0].y - 2 * row[0].y) < _MISSING_ROW_MIDPOINT_TOLERANCE_EM * em
        ):
            return "missing_band"
    return "inconclusive"


def _extended(box: Rect, cells: list[list[str]], words: list[Word]) -> _Grid | None:
    """Test one cut edge at a time. Only an exact existing submatrix can anchor expansion."""
    if len(cells) < _MIN_COMPLETE_TABLE_ROWS or len(cells[0]) < _MIN_COMPLETE_TABLE_COLUMNS or not all(c.strip() for c in cells[0]):
        return None
    margin = min(_MAX_EXTENDED_SERIES_MARGIN_POINTS, box.width * _EXTENDED_SERIES_WIDTH_MARGIN_RATIO)
    candidates = []
    for left, right in ((margin, 0), (0, margin)):
        outer = box + (-left, 0, right, 0)
        if not any(
            outer.contains((w.x, w.y)) and not box.contains((w.x, w.y)) and literal_number(w.text) is not None
            for w in words
        ):
            continue
        found = _series(words, outer)
        if found and len(found.rows[0]) > len(cells[0]) and _match(cells, found) == "recovered":
            candidates.append(found)
    return candidates[0] if len(candidates) == 1 else None


def _line_count(mask: object) -> int:
    import numpy as np

    indices = np.flatnonzero(mask)
    return int(bool(len(indices))) + int(np.count_nonzero(np.diff(indices) > _MIN_RASTER_LINE_SEPARATION_PIXELS))


def _raster_gaps(native: pymupdf.Page, box: Rect, table: Table) -> bool:
    """Use only complete ruling lines as a warning. Never infer digits from pixels."""
    import numpy as np

    scale = min(2, 1200 / max(box.width, box.height))
    pix = native.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box, colorspace=pymupdf.csGRAY, alpha=False)
    if min(pix.width, pix.height) < _MIN_REVIEW_CROP_PIXELS:
        return False
    dark = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width) < _DARK_REVIEW_PIXEL_THRESHOLD
    rows = _line_count(dark.mean(axis=1) > _MIN_DARK_GRID_LINE_COVERAGE)
    cols = _line_count(dark.mean(axis=0) > _MIN_DARK_GRID_LINE_COVERAGE)
    return rows >= _MIN_RASTER_GRID_LINES and cols >= _MIN_RASTER_GRID_LINES and (rows - 1 > len(table.cells) or cols - 1 > max(map(len, table.cells), default=0))


def inspect_table(box: Rect, cells: list[list[str]], words: list[Word]) -> tuple[str, _Grid | None]:
    """Inspect the source independently of the existing review flags."""
    if not cells or box.is_empty or not words:
        return "inconclusive", None
    pair = _year_grid(box, words)
    grid = _Grid(pair[0], pair[1], 1, "paired_years") if pair else _series(words, box)
    if not grid and len(cells) >= _MIN_REVIEW_TABLE_ROWS and all(literal_number(s) is not None for row in cells for s in row if s.strip()):
        extended = _series(words, box + (-box.width * _FURTHER_SERIES_WIDTH_MARGIN_RATIO, 0, box.width * _FURTHER_SERIES_WIDTH_MARGIN_RATIO, 0))
        if extended and _match(cells, extended) == "recovered":
            grid = extended
    if not pair and (not grid or len(grid.rows[0]) == len(cells[0])):
        grid = _extended(box, cells, words) or grid
    if not grid:
        return "inconclusive", None
    status = _match(cells, grid)
    return status, grid


def validate_page(native: pymupdf.Page, page: Page, images: bool, *, cited: frozenset[str] = frozenset()) -> Page:
    """Run before external review, including on tables initially marked ready."""
    if not page.tables:
        return page
    try:
        words = (
            []
            if page.status == "ocr_extracted"
            or page.processing.get("route") in {"forced_ocr", "overlay", "damaged_text"}
            else _display_words(native, (0, 0))
        )
    except (ValueError, RuntimeError, OverflowError):
        words = []
    results = {}
    blocks = page.blocks.copy()
    for i, table in enumerate(blocks):
        if not isinstance(table, Table):
            continue
        from .positioned_tables import detached_percent, repeated_year_columns

        if words and table.locator not in cited:
            table = blocks[i] = detached_percent(table, words)
        previous = page.processing.get("table_completeness", {}).get(table.locator, {})
        if table.value_boxes and previous.get("method") in {"panel_consensus", "paired_border_segments"}:
            results[table.locator] = previous
            continue
        record = results[table.locator] = {"status": "inconclusive"}
        if previous.get("verified_repairs"):
            record["verified_repairs"] = previous["verified_repairs"]
        if not table.bbox or not table.cells:
            continue
        box = Rect(table.bbox) & native.rect
        if box.is_empty:
            continue
        try:
            status, grid = inspect_table(box, table.cells, words)
            if not grid and not any(box.contains((w.x, w.y)) for w in words) and _raster_gaps(native, box, table):
                status = "ruling_gap"
        except (ValueError, RuntimeError, OverflowError):
            continue
        if status == "inconclusive":
            status = _coverage(box, table.cells, words, record)
        if status in {"inconclusive", "numeric_coverage"}:
            from .positioned_tables import packed_body

            if packed_body(table.cells[table.header_row_count:]):
                status = "collapsed_columns"
        record["status"] = status
        if status == "collapsed_columns" and table.locator not in cited and (
            not table.requires_review or previous.get("status") == "collapsed_columns"
        ):
            rebuilt = repeated_year_columns(table, words)
            if rebuilt is not None:
                blocks[i] = rebuilt
                record.update(status="recovered", method="repeated_year_columns", label_column=0)
                continue
        if grid:
            record.update(method=grid.method, source_rows=len(grid.rows) - 1, source_columns=len(grid.rows[0]))
        if status in {"conflict", "ruling_gap", "missing_band", "collapsed_rows", "collapsed_columns"}:
            blocks[i] = replace(table, requires_review=True)
        if not grid or status != "recovered":
            continue
        bounds = grid.bounds & native.rect
        sparse = all(literal_number(s) is not None for row in table.cells for s in row if s.strip())
        if (
            table.requires_review
            or table.locator in cited
            or (table.cell_spans and not sparse)
            or table.value_boxes
            or table.number_notes
            or bounds.is_empty
            or any(
                isinstance(b, Table)
                and b is not table
                and b.bbox
                and (bounds & Rect(b.bbox)).get_area() > _MIN_OVERLAPPING_SOURCE_BLOCK_AREA * bounds.get_area()
                for b in blocks
            )
        ):
            record["status"] = "review"
            blocks[i] = replace(table, requires_review=True)
            continue
        record.update(original_bbox=list(box), label_column=grid.label)
        text = "\n".join(" | ".join(row) for row in grid.rows)
        blocks[i] = replace(
            table,
            cells=grid.rows,
            header_row_count=1,
            column_header_paths=[[s] if s else [] for s in grid.rows[0]],
            cell_spans=[],
            cell_styles={},
            bbox=tuple(bounds),
            text=text,
            original_text=table.original_text or table.text,
            preview=_crop(native, bounds).tobytes("png") if images else b"",
        )
    from .panel_recovery import recover_panels

    validated = replace(
        page,
        blocks=blocks,
        processing={**page.processing, "table_completeness": results},
        text="\n\n".join(b.text for b in blocks if b.text)
        if any(r["status"] == "recovered" for r in results.values())
        else page.text,
    )
    from .segmented_tables import recover_segmented

    return recover_segmented(native, recover_panels(native, validated, images, cited=cited), cited)
