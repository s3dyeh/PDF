"""Conservative recovery of ruled numeric tables from printed baselines and separators."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from decimal import Decimal
from itertools import pairwise
from statistics import median

import pymupdf

from .book import search_key
from .cell_assignment import assign_cells, row_groups
from .defaults import PDF_ROTATION_QUARTER_TURN, PDF_ROTATION_THREE_QUARTER_TURN
from .pdf import Block, Page, Table, _crop
from .printed_text import Ink, physical_lines, read_cell
from .resources import VOCABULARY
from .statistical_checks import literal_number, year
from .tables import _PositionedWord

# Extraction tolerances and evidence requirements.
_MIN_RULED_FRAME_BORDERS = 2
_MIN_FULL_WIDTH_FRAME_RULES = 2
_MIN_SHADED_FRAME_COLUMNS = 3
_OUTER_HEADER_BOUNDARY_COUNT = 2
_TOTAL_AND_TWO_SHARE_COUNT_PAIRS_WIDTH = 5
_MIN_MERGED_LABEL_ROW_NUMBERS = 2
_MIN_MERGED_LABEL_CHANGES = 2
_STACKED_LABEL_BASELINE_COUNT = 2
_MIN_ACTIVE_BODY_DIVIDERS = 2
_MIN_PRINTED_PERIODS = 2
_MIN_STACKED_VALUE_COLUMNS = 3
_MIN_STACKED_NUMERIC_LINES = 2
_MIN_STACKED_VALUE_PAIRS = 2
_MAX_ORIGINAL_GRID_EDGE_DELTA_POINTS = 2
_MIN_RULED_BODY_ROWS = 3
_MIN_RULED_CODE_COUNT = 3
_MIN_RULED_X_EDGES = 4
_MIN_YEAR_LABEL_ROW_COLUMNS = 5

_MIN_RULED_LABEL_LETTERS = 6
_MIN_RULED_GRID_EDGES = 8
_MIN_HORIZONTAL_RULE_WIDTH_EM = 1.5
_MIN_STACKED_LABEL_BASELINE_GAP_EM = 0.22
_MIN_STACKED_LABEL_CHARACTERS = 3
_STACKED_LABEL_X_TOLERANCE_EM = 0.12
_STACKED_LABEL_DIGIT_BASELINE_TOLERANCE_EM = 0.08
_MIN_ADJACENT_ROW_PITCH_EM = 0.9
_MAX_ADJACENT_ROW_PITCH_EM = 1.6
_CLOSE_LETTER_GAP_EM = 0.12
_MIN_CLOSE_LETTER_PAIRS = 4
_MIN_MEASURED_ROW_FRACTION = 0.5
_MAX_PREFIX_FONT_RATIO = 0.75
_PREFIX_BASELINE_OFFSET_EM = 0.2
_MIN_SPLIT_BORDER_WIDTH_RATIO = 0.8
_MIN_BODY_ROW_CENTERS = 3
_MIN_BODY_ROW_PITCH_EM = 0.8
_MIN_WEAK_TABLE_OVERLAP = 0.5
_TABLE_TOP_ALIGNMENT_RATIO = 0.05
_MIN_TAIL_CHILD_OVERLAP = 0.5


# All distances are relative to median text height, including broken/double rules.
_RULE_THICKNESS = 0.22
_JOIN_GAP = 2.6
_COLUMN_SUPPORT = 0.55
_BORDER_COVERAGE = 0.7
_MIN_LINES = 3
_MIN_NUMBERS = 2
_MIN_BODY_SHARE = 0.6
_HEADER_LIMIT = 18
_MAX_GROUP_GAP_EM = 0.45
_GROUPED = re.compile(r"[+−-]?\d{1,3}(?: \d{3})+(?:[.٫]\d+)?[%٪]?")
_MAX_RULES = 6000
_MAX_COLUMNS = 80
_MAX_DEFECT = 0.18
_MISSING = frozenset([*VOCABULARY["missing_markers"], *VOCABULARY["blank_fillers"]])
_UNMAPPED = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


@dataclass(frozen=True)
class Rule:
    at: float
    start: float
    end: float

    @property
    def length(self) -> float:
        return self.end - self.start


@dataclass
class PrintedGrid:
    bounds: pymupdf.Rect
    cells: list[list[str]]
    paths: list[list[str]]
    header_rows: int
    spans: list[list[int]]
    angle: int
    value_boxes: dict[str, list[float]] = field(default_factory=dict)
    number_notes: dict[str, str] = field(default_factory=dict)


def _join(rules: list[Rule], em: float) -> list[Rule]:
    """Collapse adjacent strokes without treating a wide filled rectangle as a divider."""
    groups: list[list[Rule]] = []
    for edge in sorted(rules, key=lambda v: v.at):
        if not groups or edge.at - groups[-1][0].at > em * _RULE_THICKNESS:
            groups.append([])
        groups[-1].append(edge)
    merged = []
    for group in groups:
        pos = median(s.at for s in group)
        ordered = sorted(group, key=lambda v: v.start)
        left, right = ordered[0].start, ordered[0].end
        for s in ordered[1:]:
            if s.start > right + em * _JOIN_GAP:
                merged.append(Rule(pos, left, right))
                left = s.start
            right = max(right, s.end)
        merged.append(Rule(pos, left, right))
    return merged


def _frames(vertical: list[Rule], horizontal: list[Rule], em: float) -> list[tuple[list[Rule], list[Rule]]]:
    frames = []
    pending = [v for v in vertical if v.length >= em * _MIN_LINES]
    while pending:
        anchor = max(pending, key=lambda v: v.length)
        group = [
            v for v in pending if min(anchor.end, v.end) - max(anchor.start, v.start) >= _COLUMN_SUPPORT * anchor.length
        ]
        chosen = set(group)
        pending = [v for v in pending if v not in chosen]
        if not _MIN_NUMBERS <= len(group) <= _MAX_COLUMNS:
            continue
        left, right = group[0].at, group[-1].at
        borders = [
            h
            for h in horizontal
            if anchor.start - em <= h.at <= anchor.end + em
            and min(h.end, right) - max(h.start, left) >= _BORDER_COVERAGE * (right - left)
        ]
        if len(borders) < _MIN_RULED_FRAME_BORDERS:
            continue
        # Open-sided tables use full-width top and bottom lines to bound label columns.
        full = [h for h in borders if h.start <= left + em and h.end >= right - em]
        if len(full) >= _MIN_FULL_WIDTH_FRAME_RULES:
            # Inner separators often stop before a merged label. The outer
            # strokes must agree on both ends before they can override them.
            upper, lower = full[0], full[-1]
            if (
                abs(upper.at - anchor.start) < em
                and abs(lower.at - anchor.end) < em
                and abs(upper.start - lower.start) < em * _RULE_THICKNESS
                and abs(upper.end - lower.end) < em * _RULE_THICKNESS
            ):
                full = [upper, lower]
            left_border = median(h.start for h in full)
            right_border = median(h.end for h in full)
            if left - left_border > em:
                group.insert(0, Rule(left_border, anchor.start, anchor.end))
            if right_border - right > em:
                group.append(Rule(right_border, anchor.start, anchor.end))
        if len(group) > _MIN_NUMBERS and all(b.at - a.at > em for a, b in pairwise(group)):
            frames.append((group, borders))
    return frames


def _field(ink: list[Ink]) -> str:
    text = read_cell(ink)
    if _GROUPED.fullmatch(text):
        # Treat repeated thousands groups as one value only within a single ruled
        # column and only at a normal typeset word space.
        visible = [g for g in ink if g.text.strip()]
        if all(b.left - a.right < _MAX_GROUP_GAP_EM * a.size for a, b in pairwise(visible)):
            return text.replace(" ", ",")
    return text


def _shaded_frames(rectangles: list[pymupdf.Rect], em: float) -> list[tuple[list[Rule], list[Rule]]]:
    """Infer column dividers from repeated bands of adjoining filled cells.

    Many exports paint a second, smaller background behind the text. Only
    outer rectangles forming the same partition on multiple rows count.
    """
    by_top = defaultdict(list)
    for rect in rectangles:
        if rect.height >= em and rect.width > em * _MIN_HORIZONTAL_RULE_WIDTH_EM:
            by_top[round(rect.y0, 1)].append(rect)
    bands = []
    tolerance = em * _RULE_THICKNESS
    for top, group in sorted(by_top.items()):
        row = []
        for rect in sorted(group, key=lambda r: (r.x0, -r.width)):
            if row and rect.x1 <= row[-1].x1:
                continue
            row.append(rect)
        if not _MIN_SHADED_FRAME_COLUMNS <= len(row) <= _MAX_COLUMNS or any(abs(a.x1 - b.x0) > tolerance for a, b in pairwise(row)):
            continue
        xs = [row[0].x0, *((a.x1 + b.x0) / 2 for a, b in pairwise(row)), row[-1].x1]
        bands.append((top, max(r.y1 for r in row), xs))

    frames = []
    for i, (top, bottom, xs) in enumerate(bands):
        if i and top < bands[i - 1][1] - tolerance:
            continue
        aligned = []
        for y, end, edges in bands[i + 1 :]:
            if y < bottom - tolerance or len(edges) < len(xs):
                continue
            if y - (aligned[-1][1] if aligned else bottom) > 3 * em:
                break
            if not all(any(abs(a - b) <= tolerance for b in edges) for a in xs):
                continue
            if aligned and (
                len(aligned[0][2]) != len(edges)
                or any(abs(a - b) > tolerance for a, b in zip(aligned[0][2], edges, strict=True))
            ):
                break
            aligned.append((y, end, edges))
        if len(aligned) < _MIN_LINES:
            continue
        leaf = aligned[0][2]
        # A partial set of subheadings can only split a two-level header.
        middle = min(
            (r.y1 for r in by_top[top] if abs(r.x0 - xs[0]) < tolerance or abs(r.x1 - xs[-1]) < tolerance),
            default=bottom,
        )
        if len(leaf) != len(xs) and bottom - middle < em:
            continue
        last = aligned[-1][1]
        vertical = [Rule(x, top if any(abs(x - a) <= tolerance for a in xs) else middle, last) for x in leaf]
        stops = sorted({top, bottom, *(at for y, end, _ in aligned for at in (y, end))})
        horizontal = [Rule(at, xs[0], xs[-1]) for at in stops]
        frames.append((vertical, horizontal))
        # The following bands are body rows of this frame, not new headers.
        break
    return frames


def _cells(line: list[Ink], xs: list[float]) -> list[str]:
    groups = [[] for _ in xs[1:]]
    for glyph in line:
        col = bisect_right(xs, glyph.x) - 1
        groups[max(0, min(col, len(groups) - 1))].append(glyph)
    return [_field(group) for group in groups]


def _header(
    lines: list[list[Ink]], edges: list[Rule], em: float
) -> tuple[list[list[str]], list[list[str]], list[list[int]]] | None:
    """Infer parents only where an interior rule starts below the printed group."""
    xs = [v.at for v in edges]
    width = len(xs) - 1
    parents = [""] * width
    labels = [[] for _ in range(width)]
    spans = []
    for line in lines:
        y = median(g.y for g in line)
        active = [0, *(c for c in range(1, width) if edges[c].start <= y + em * _MAX_DEFECT), width]
        if len(active) <= _OUTER_HEADER_BOUNDARY_COUNT:
            active = list(range(width + 1))
        fields = _cells(line, [xs[c] for c in active])
        for (a, b), label in zip(pairwise(active), fields, strict=True):
            if not label:
                continue
            if b - a > 1:
                parents[a] = (parents[a] + " " + label).strip()
                span = [0, a, 1, b - a]
                if span not in spans:
                    spans.append(span)
            else:
                labels[a].append(label)
    leaves = [" ".join(v).strip() for v in labels]
    paths = [[label] if label else [] for label in leaves]
    for _, a, _, w in spans:
        for col in range(a, a + w):
            paths[col].insert(0, parents[a])
    if len({c for _, a, _, w in spans for c in range(a, a + w)}) != sum(w for _, _, _, w in spans):
        return None
    # A merged heading can contain a total and two alternating share/count
    # pairs. Keep the parent and the gender in both percentage paths.
    for _, a, _, w in spans:
        if w != _TOTAL_AND_TWO_SHARE_COUNT_PAIRS_WIDTH or search_key(leaves[a]) not in {*VOCABULARY["total_tokens"], "جملة"}:
            continue
        if any(leaves[j] not in ("%", "٪") for j in (a + 1, a + 3)):
            continue
        names = {search_key(leaves[j]) for j in (a + 2, a + 4)}
        if names.intersection(VOCABULARY["female_labels"]) and names.intersection(VOCABULARY["male_labels"]):
            for j in (a + 1, a + 3):
                paths[j] = [*paths[j + 1], leaves[j]]
    keys = [tuple(map(search_key, path)) for path in paths]
    if not all(keys) or len(set(keys)) != width or not any(any(ch.isalpha() for ch in s) for s in leaves):
        return None
    return ([parents, leaves] if spans else [leaves]), paths, spans


def _outer_labels(line: list[Ink], xs: list[float], em: float) -> list[Ink]:
    """Keep the end of a word when the type slightly overprints an outer rule."""
    inside = [g for g in line if xs[0] <= g.x < xs[-1]]
    if not inside:
        return []
    for sign, edge in ((-1, xs[0]), (1, xs[-1])):
        last = inside[0] if sign < 0 else inside[-1]
        outside = [g for g in line if 0 < sign * (g.x - edge) <= em]
        for g in reversed(outside) if sign < 0 else outside:
            gap = last.left - g.right if sign < 0 else g.left - last.right
            if not last.text.isalpha() or not g.text.isalpha() or last.font != g.font or gap > em * _MAX_DEFECT:
                break
            inside.insert(0 if sign < 0 else len(inside), g)
            last = g
    return inside


Window = list[tuple[float, list[Ink], list[str]]]


def _window(lines: list[list[Ink]], edges: list[Rule], em: float) -> Window:
    xs = [v.at for v in edges]
    bottom = median(v.end for v in edges)
    y0 = min(v.start for v in edges)
    window = []
    for line in lines:
        row = _outer_labels(line, xs, em)
        if not row or not any(g.text.strip() for g in row):
            continue
        y = median(g.y for g in row)
        if y0 - em * _HEADER_LIMIT <= y <= bottom + em * _MAX_DEFECT:
            window.append((y, row, _cells(row, xs)))
    return window


def _merged_edge_labels(
    rows: list[list[str]], ys: list[float], xs: list[float], borders: list[Rule], em: float, offset: int
) -> list[list[int]]:
    """Require an unbroken label compartment spanning several independently ruled rows."""
    spans = []
    for col, inner in ((0, 1), (len(xs) - 2, len(xs) - 2)):
        changes = []
        start = 0
        for i in range(1, len(rows) + 1):
            if i < len(rows):
                between = [h for h in borders if ys[i - 1] < h.at < ys[i]]
                if len(between) != 1:
                    break
                line = between[0]
                stop = line.start if col == 0 else line.end
                if abs(stop - xs[inner]) <= em * _RULE_THICKNESS:
                    continue
                if abs(stop - xs[0 if col == 0 else -1]) > em * _RULE_THICKNESS:
                    break
            if i - start > 1:
                marked = [j for j in range(start, i) if rows[j][col]]
                if len(marked) != 1 or not any(ch.isalpha() for ch in rows[marked[0]][col]):
                    break
                if any(sum(literal_number(v) is not None for v in row) < _MIN_MERGED_LABEL_ROW_NUMBERS for row in rows[start:i]):
                    break
                changes.append((start, marked[0], i - start))
            start = i
        else:
            if len(changes) >= _MIN_MERGED_LABEL_CHANGES:
                for top, original, height in changes:
                    rows[top][col], rows[original][col] = rows[original][col], rows[top][col]
                    spans.append([top + offset, col, height, 1])
    return spans


def _overlapping_label(line: list[Ink], xs: list[float], em: float) -> tuple[str, str] | None:
    """Separate two overprinted left labels using the baseline of the current numbers."""
    letters = [g for g in line if g.x < xs[1] and g.text.strip()]
    if len(letters) < _MIN_RULED_LABEL_LETTERS or not all(g.text.isascii() and g.text.isalpha() for g in letters):
        return None
    # Require two distinct words starting at the same position. A superscript,
    # kerning, or a shifted suffix alone is insufficient evidence.
    upper, lower = min(g.y for g in letters), max(g.y for g in letters)
    if lower - upper < _MIN_STACKED_LABEL_BASELINE_GAP_EM * em or len({g.y for g in letters}) != _STACKED_LABEL_BASELINE_COUNT:
        return None
    first = [g for g in letters if g.y == upper]
    second = [g for g in letters if g.y == lower]
    if min(len(first), len(second)) < _MIN_STACKED_LABEL_CHARACTERS or abs(first[0].left - second[0].left) > _STACKED_LABEL_X_TOLERANCE_EM * em:
        return None
    digits = [g.y for g in line if xs[1] <= g.x < xs[-2] and g.text.isdecimal()]
    if not digits or abs(median(digits) - lower) > _STACKED_LABEL_DIGIT_BASELINE_TOLERANCE_EM * em:
        return None
    return read_cell(first), read_cell(second)


def _annual_rows(paths: list[list[str]], rows: list[list[str]]) -> bool:
    """A year axis can replace the text labels of an otherwise entirely numeric table."""
    if len(rows) < _MIN_LINES or any(len(row) != len(paths) for row in rows):
        return False
    for c in (0, -1):
        if not paths[c] or search_key(paths[c][-1]) not in VOCABULARY["year_labels"]:
            continue
        periods = [year(row[c]) for row in rows]
        if all(periods) and len(set(periods)) == len(rows) and all(
            a is not None and b is not None and abs(a - b) == 1 for a, b in pairwise(periods)
        ):
            return True
    return False


def _grid(window: Window, edges: list[Rule], borders: list[Rule], em: float) -> tuple | None:
    xs = [v.at for v in edges]
    top, bottom = median(v.start for v in edges), median(v.end for v in edges)
    if len(window) < _MIN_LINES + 1:
        return None

    def numeric(row: list[str]) -> bool:
        numbers = [s for s in row if literal_number(s) is not None]
        return len(numbers) >= _MIN_NUMBERS and not all(year(s) for s in numbers)

    def data_line(i: int) -> bool:
        y, ink, r = window[i]
        if y < top or not numeric(r):
            return False
        # Do not split a group heading (such as a year) at rules that begin below it.
        if any(v.start > y + em * _MAX_DEFECT for v in edges[1:-1]):
            return False
        if any(h.at > y and h.at < window[i + 1][0] for h in borders):
            return True
        return numeric(window[i + 1][2]) and numeric(window[i + 2][2])

    body = next((i for i in range(len(window) - 2) if data_line(i)), None)
    if not body or body > len(window) - _MIN_LINES:
        return None
    first = window[body][0]
    # Outside borders can extend above a merged title. Start at the first repeated
    # column boundary and include a merged group heading immediately above it.
    header_top = min(v.start for v in edges[1:-1])
    start = next((i for i, (y, _, _) in enumerate(window) if y >= header_top), body)
    while start < body and sum(v.start <= window[start][0] for v in edges[1:-1]) < _MIN_ACTIVE_BODY_DIVIDERS:
        start += 1
    if start == body:
        start -= 1
        if first - window[start][0] > em * _HEADER_LIMIT:
            return None
    if not 0 < body - start <= _HEADER_LIMIT:
        return None
    # No data band can be consumed as a heading, even when a single amount
    # is printed a little higher than other fields in its row.
    for y, _, row in window[start:body]:
        if y >= max(v.start for v in edges[1:-1]) and any(
            literal_number(v) is not None and not year(v) and len(v) > 1 for v in row
        ):
            return None
    # A row caption can begin one line above its numbers, below the last
    # header rule. A band with multiple observations is a section, not one row.
    rules = sorted(h.at for h in borders)
    band = bisect_right(rules, first)
    body_start = body
    if body > start + 1 and band and window[body - 2][0] < rules[band - 1] <= window[body - 1][0]:
        lead = window[body - 1][2]
        if (lead[0] or lead[-1]) and not any(lead[1:-1]) and not any(ch.isdecimal() for s in lead for ch in s):
            body_start -= 1
    heading = _header([v[1] for v in window[start:body_start]], edges, em)
    if not heading:
        return None
    heads, paths, spans = heading
    rows = []
    row_y = []
    stops = [h.at for h in borders if first < h.at < bottom]
    observations = Counter(bisect_right(rules, y) for y, _, row in window[body:] if numeric(row))
    for y, line, row in window[body_start:]:
        if rows and numeric(row) and not any(ch.isdecimal() for s in rows[-1] for ch in s):
            bucket = bisect_right(rules, y)
            lead = rows[-1]
            if (
                observations[bucket] == 1
                and bucket == bisect_right(rules, row_y[-1])
                and not any(lead[1:-1])
                and not any(s[0] == len(heads) + len(rows) - 1 for s in spans)
                and not any(a and literal_number(b) is not None for a, b in zip(lead, row, strict=True))
            ):
                rows.pop()
                row_y.pop()
                row = [" ".join(filter(None, (a, b))) for a, b in zip(lead, row, strict=True)]
        if not any(row):
            continue
        row_spans = []
        active = [0, *(c for c in range(1, len(xs) - 1) if edges[c].end + em * _MAX_DEFECT >= y), len(xs) - 1]
        # When a divider stops above a body label, read the unbroken text once.
        # Never join numeric operands across columns.
        for a, b in pairwise(active):
            if b - a > 1 and not any(ch.isdecimal() for token in row[a:b] for ch in token):
                label = read_cell([g for g in line if xs[a] <= g.x < xs[b]])
                if label:
                    row[a:b] = [label] + [""] * (b - a - 1)
                    row_spans.append([len(heads) + len(rows), a, 1, b - a])
        if rows and not any(ch.isdecimal() for token in row for ch in token):
            same_band = (
                stops
                and observations[bisect_right(rules, y)] == 1
                and bisect_right(stops, y) == bisect_right(stops, row_y[-1])
            )
            # A wrapped bilingual label can finish on a second baseline. The
            # other edge must fill an empty translation on the preceding row.
            wrapped = (
                not stops
                and len(rows) > 1
                and numeric(rows[-1])
                and row[0]
                and row[-1]
                and not any(row[1:-1])
                and bool(rows[-1][0]) != bool(rows[-1][-1])
                and rows[-2][0]
                and rows[-2][-1]
                and y - row_y[-1] < em * _JOIN_GAP
            )
            if (same_band or wrapped) and not any(a and literal_number(b) is not None for a, b in zip(row, rows[-1])):
                rows[-1] = [" ".join(filter(None, (a, b))) for a, b in zip(rows[-1], row, strict=True)]
                continue
        if (
            rows and not row_spans and numeric(row) and numeric(rows[-1])
            and _MIN_ADJACENT_ROW_PITCH_EM * em <= y - row_y[-1] <= _MAX_ADJACENT_ROW_PITCH_EM * em
            and bisect_right(rules, y) == bisect_right(rules, row_y[-1])
            and any(c.isalpha() for c in rows[-1][0])
            and (labels := _overlapping_label(line, xs, em))
        ):
            rows[-1][0] += " " + labels[0]
            row[0] = labels[1]
        spans.extend(row_spans)
        rows.append(row)
        row_y.append(y)
    numeric_rows = [row for row in rows if numeric(row)]
    if len(numeric_rows) < max(_MIN_LINES, len(rows) * _MIN_BODY_SHARE):
        return None
    support = Counter(c for row in numeric_rows for c, s in enumerate(row) if literal_number(s) is not None)
    if sum(v >= _COLUMN_SUPPORT * len(numeric_rows) for v in support.values()) < _MIN_NUMBERS:
        return None
    if not any(any(ch.isalpha() for ch in s) for row in numeric_rows for s in row) and not _annual_rows(paths, rows):
        return None
    if any(_UNMAPPED.search(v) for row in heads + rows for v in row):
        return None
    if not any(s[0] >= len(heads) for s in spans):
        spans.extend(_merged_edge_labels(rows, row_y, xs, borders, em, len(heads)))
    rect = pymupdf.Rect(xs[0], window[start][0] - em, xs[-1], bottom)
    return rect, heads + rows, paths, len(heads), spans


def _measurements(ink: list[Ink], xs: list[float], em: float) -> dict[int, list[Ink]] | None:
    """Keep each contiguous number intact even when its last glyph crosses a rule."""
    groups: dict[int, list[Ink]] = {}
    crossing = False
    previous = None
    for g in ink:
        col = bisect_right(xs, g.x) - 1
        if 0 < col < len(xs) - 2:
            groups.setdefault(col, []).append(g)
        if not g.text.strip():
            continue
        if previous and col != previous[0] and g.left - previous[1].right < em * _MAX_DEFECT:
            if g.text.isdecimal() or previous[1].text.isdecimal():
                if previous[0] == 0 or col == len(xs) - 2:
                    return None
                crossing = True
        previous = col, g
    if not crossing:
        return groups
    runs: list[list[Ink]] = []
    for group in groups.values():
        for glyph in group:
            if not glyph.text.strip():
                continue
            if not runs or glyph.left - runs[-1][-1].right > em * _MAX_DEFECT:
                runs.append([])
            runs[-1].append(glyph)
    if len(runs) != len(xs) - 3:
        return None
    words = []
    for run in runs:
        text = _field(run)
        if literal_number(text) is None:
            return None
        left, right = run[0].left, run[-1].right
        words.append(_PositionedWord((left + right) / 2, 0.5, text, (left, 0, right, 1)))
    assigned = assign_cells(words, xs[1:-1], [0, 1])
    if not assigned or [assigned[0, j] for j in range(len(runs))] != [w.text for w in words]:
        return None
    return dict(enumerate(runs, 1))


def _assigned_grid(
    window: Window, edges: list[Rule], borders: list[Rule], em: float, transform: pymupdf.Matrix
) -> tuple | None:
    """Recover packed rows between two label columns and a ruled header."""
    xs = [e.at for e in edges]
    if len(xs) < _MIN_RULED_X_EDGES:
        return None
    top = min(v.start for v in edges[1:-1])
    data = [(y, ink, row) for y, ink, row in window if y >= top]
    if not data or any(_UNMAPPED.search(s) for _, _, row in data for s in row):
        return None
    first = next(
        (
            y
            for y, _, row in data
            if y >= max(v.start for v in edges[1:-1])
            and any(
                re.fullmatch(r"[+−\d.,٬٫%٪\s-]+", v) and any(c.isdecimal() for c in v) and year(v) is None
                for v in row[1:-1]
            )
        ),
        None,
    )
    if first is None:
        return None
    rules = sorted(h.at for h in borders)
    split = max((y for y in rules if top < y < first), default=top)
    head = [ink for y, ink, _ in data if y < split]
    if not 1 <= len(head) <= _HEADER_LIMIT:
        return None
    heading = _header(head, edges, em)
    if not heading:
        return None
    heads, paths, spans = heading
    body = []
    styles = []
    for y, ink, row in data:
        if y < split:
            continue
        if sum(a.text.isalpha() and b.text.isalpha() and b.x - a.x < _CLOSE_LETTER_GAP_EM * em for a, b in pairwise(ink)) >= _MIN_CLOSE_LETTER_PAIRS:
            return None
        groups = _measurements(ink, xs, em)
        if groups is None:
            return None
        fields = [row[0], *[""] * (len(xs) - 3), row[-1]]
        for col, glyphs in groups.items():
            fields[col] = _field(glyphs)
        baselines = [g.y for glyphs in groups.values() for g in glyphs if g.text.strip()]
        body.append((median(baselines) if baselines else y, groups, fields))
        left = {g.font for g in ink if g.x < xs[1] and g.text.isalpha()}
        right = {g.font for g in ink if g.x >= xs[-2] and g.text.isalpha()}
        styles.append((left.pop() if len(left) == 1 else "", right.pop() if len(right) == 1 else ""))
    if any(y > min(v.end for v in edges[1:-1]) + em * _MAX_DEFECT for y, _, _ in body):
        return None
    if any(v and v not in _MISSING and literal_number(v) is None for _, _, row in body for v in row[1:-1]):
        return None
    groups = row_groups([(y, row) for y, _, row in body], em, [bisect_right(rules, y) for y, _, _ in body], styles)
    if not groups:
        return None
    rows = []
    boxes = {}
    support = Counter()
    measured = 0
    for a, b in groups:
        parts = body[a:b]
        row = [" ".join(v for v in column if v) for column in zip(*(p[2] for p in parts), strict=True)]
        columns = [j for j, v in enumerate(row[1:-1], 1) if literal_number(v) is not None]
        if columns:
            measured += 1
            support.update(columns)
        for j in columns:
            glyphs = [g for g in next(group[j] for _, group, fields in parts if fields[j]) if g.text.strip()]
            rect = pymupdf.Rect(
                min(g.left for g in glyphs),
                min(g.y - g.size for g in glyphs),
                max(g.right for g in glyphs),
                max(g.y for g in glyphs),
            )
            boxes[f"{len(heads) + len(rows)}:{j}"] = [round(x, 3) for x in rect * transform]
        rows.append(row)
    if measured < max(_MIN_LINES, len(rows) * _MIN_MEASURED_ROW_FRACTION):
        return None
    if any(support[j] < _COLUMN_SUPPORT * measured for j in range(1, len(paths) - 1)):
        return None
    if not all(any(ch.isalpha() for row in rows for ch in row[j]) for j in (0, -1)):
        return None
    rect = pymupdf.Rect(xs[0], top, xs[-1], median(v.end for v in edges))
    return rect, heads + rows, paths, len(heads), spans, boxes


def _separate_notes(
    cells: list[list[str]], headers: int, window: Window, edges: list[Rule], lines: list[list[Ink]], bottom: float
) -> dict[str, str]:
    """Separate a raised note only with a matching footnote and an exact printed total."""
    body = cells[headers:]
    if len(body) < _MIN_RULED_BODY_ROWS or not any(search_key(v) in VOCABULARY["totals"] for v in body[-1]):
        return {}
    notes = {}
    for r, row in enumerate(body[:-1]):
        for c, text in enumerate(row):
            match = re.fullmatch(r"([1-9]\d?) (\d[\d,.]*)", text)
            if not match:
                continue
            marker, amount = match.groups()
            value = literal_number(amount)
            total = literal_number(body[-1][c])
            others = [literal_number(other[c]) for j, other in enumerate(body[:-1]) if r != j]
            if value is None or total is None or None in others or sum(others, Decimal(0)) + value != total:
                continue
            hits = [ink for _, ink, fields in window if fields == row]
            if len(hits) != 1:
                continue
            glyphs = [g for g in hits[0] if edges[c].at <= g.x < edges[c + 1].at and g.text.strip()]
            prefix, rest = glyphs[: len(marker)], glyphs[len(marker) :]
            if not rest or read_cell(prefix) != marker or read_cell(rest) != amount:
                continue
            size = median(g.size for g in rest)
            if any(g.size > _MAX_PREFIX_FONT_RATIO * size or g.y > median(x.y for x in rest) - _PREFIX_BASELINE_OFFSET_EM * size for g in prefix):
                continue
            matches = [
                s
                for line in lines
                if line[0].y > bottom and re.match(rf"^[-(]?{marker}[.)-]?\s+[^\d]", s := read_cell(line))
            ]
            if len(matches) == 1:
                row[c] = amount
                notes[f"{headers + r}:{c}"] = matches[0]
    return notes


def _coded_series(
    window: Window, edges: list[Rule], borders: list[Rule], em: float, transform: pymupdf.Matrix
) -> PrintedGrid | None:
    """Resolve a year fused to a label between two mirrored classification lanes."""
    if len(edges) < _MIN_RULED_GRID_EDGES:
        return None
    xs = [v.at for v in edges]
    top, bottom = median(v.start for v in edges), median(v.end for v in edges)
    inside = [(y, line, row) for y, line, row in window if top <= y <= bottom]
    header = [r for y, _, r in inside if all(year(s) for s in r[2:-2])]
    if len(header) != 1:
        return None
    years = header[0][2:-2]
    if len(set(map(year, years))) != len(years):
        return None
    head_y = next(y for y, _, r in inside if r is header[0])
    split = min((b.at for b in borders if b.at > head_y and b.length > _MIN_SPLIT_BORDER_WIDTH_RATIO * (xs[-1] - xs[0])), default=bottom)
    body = [(y, line, row) for y, line, row in inside if y > split]
    # The codes and a majority of observations pin independent row centers.
    centers = [y for y, _, row in body if sum(bool(v) for v in row[2:-2]) > len(years) / 2]
    if len(centers) < _MIN_BODY_ROW_CENTERS or any(b - a < em * _MIN_BODY_ROW_PITCH_EM for a, b in pairwise(centers)):
        return None
    ys = [split, *((a + b) / 2 for a, b in pairwise(centers)), bottom]
    columns = [0, 1, len(xs) - 3, len(xs) - 2]
    sides = [[""] * 4 for _ in centers]
    words = []
    boxes = {}
    for y, line, row in body:
        i = bisect_right(ys, y) - 1
        if not 0 <= i < len(centers) or abs(centers[i] - y) > em:
            return None
        for j, col in enumerate(columns):
            sides[i][j] = (sides[i][j] + " " + row[col]).strip()
        for j, value in enumerate(row[2:-2]):
            if not value:
                continue
            if literal_number(value) is None or (i, j) in boxes:
                return None
            glyphs = [g for g in line if xs[j + 2] <= g.x < xs[j + 3] and g.text.strip()]
            if not glyphs:
                return None
            rect = pymupdf.Rect(min(g.left for g in glyphs), min(g.y - g.size for g in glyphs),
                                max(g.right for g in glyphs), max(g.y for g in glyphs))
            boxes[i, j] = [round(x, 3) for x in rect * transform]
            words.append(_PositionedWord((rect.x0 + rect.x1) / 2, y, value, tuple(rect)))
    if len(words) != len(centers) * len(years) or any(not a or not b for _, a, b, _ in sides):
        return None
    codes = set()
    for left, _, _, right in sides:
        a, b = left.strip(" -"), right.strip(" -")
        if any(ch.isdecimal() for ch in a + b):
            if a != b or not re.fullmatch(r"\d+(?:\.\d+)*", a):
                return None
            codes.add(a)
    if len(codes) < _MIN_RULED_CODE_COUNT:
        return None
    matched = assign_cells(words, xs[2:-2], ys)
    if not matched or any(matched[i, j] != word.text for (i, j), word in zip(boxes, words, strict=True)):
        return None
    # A heading can span the code and name before their shared divider starts.
    labels = [""] * 4
    for y, line, row in inside:
        if y >= split:
            break
        for j, col in enumerate(columns):
            if j in (0, 3):
                if len(row[col]) == 1:
                    labels[j] = row[col]
                continue
            low, high = (0, 2) if j == 1 else (-3, -1)
            label = row[col]
            if edges[1 if j == 1 else -2].start > y and len(row[0 if j == 1 else -1]) > 1:
                label = read_cell([g for g in line if xs[low] <= g.x < xs[high]])
            labels[j] = (labels[j] + " " + label).strip()
    if not labels[1] or not labels[2]:
        return None
    rows = [[*labels[:2], *years, *labels[2:]]]
    for i, (left, a, b, right) in enumerate(sides):
        rows.append([left, a, *(matched[i, j] for j in range(len(years))), b, right])
    bounds = pymupdf.Rect(xs[0], top, xs[-1], bottom) * transform
    angle = (PDF_ROTATION_QUARTER_TURN if transform.b < 0
             else PDF_ROTATION_THREE_QUARTER_TURN if transform.b > 0 else 0)
    values = {f"{i + 1}:{j + 2}": box for (i, j), box in boxes.items()}
    return PrintedGrid(bounds, rows, [[v] if v else [] for v in rows[0]], 1, [], angle, values)


def _fused_year(table: Table) -> bool:
    headers = table.cells[:table.header_row_count]
    for row in headers:
        if len(row) < _MIN_YEAR_LABEL_ROW_COLUMNS or not re.search(r"[a-zA-Zء-ي].*\s\*?(?:19|20)\d\d$", row[0], re.S):
            continue
        if all(year(s) for s in row[1:-1]):
            return True
    return False


def printed_grids(
    page: pymupdf.Page, matrix: pymupdf.Matrix, lines: list[list[Ink]], *,
    prefer_assignment: bool = False, coded: bool = False,
) -> list[PrintedGrid]:
    strokes = page.get_cdrawings()
    if not _MIN_LINES <= len(strokes) <= _MAX_RULES:
        return []
    if len(lines) < _MIN_LINES + 1:
        return []
    em = median(g.size for line in lines for g in line)
    vertical, horizontal = [], []
    for drawing in strokes:
        rect = pymupdf.Rect(drawing["rect"]) * matrix
        if rect.width < em * _RULE_THICKNESS and rect.height > em / 2:
            vertical.append(Rule((rect.x0 + rect.x1) / 2, rect.y0, rect.y1))
        if rect.height < em * _RULE_THICKNESS and rect.width > em / 2:
            horizontal.append(Rule((rect.y0 + rect.y1) / 2, rect.x0, rect.x1))
    result = []
    frames = _frames(_join(vertical, em), _join(horizontal, em), em)
    shaded = not frames
    if shaded:
        fills = [pymupdf.Rect(d["rect"]) * matrix for d in strokes if d.get("fill") is not None]
        frames = _shaded_frames(fills, em)
    for edges, borders in frames:
        window = _window(lines, edges, em)
        if coded and (series := _coded_series(window, edges, borders, em, ~matrix * page.rotation_matrix)):
            result.append(series)
            continue
        candidate = None if prefer_assignment else _grid(window, edges, borders, em)
        boxes = {}
        if not candidate:
            assigned = _assigned_grid(window, edges, borders, em, ~matrix * page.rotation_matrix)
            if assigned:
                candidate, boxes = assigned[:-1], assigned[-1]
            elif prefer_assignment:
                candidate = _grid(window, edges, borders, em)
        if candidate:
            rect, cells, paths, headers, spans = candidate
            if shaded and not _annual_rows(paths, cells[headers:]):
                # Require multiple distinct years and a complete row label.
                # This keeps chart backgrounds and decorative cards out.
                periods = {period for path in paths for s in path if (period := year(s.strip("* ")))}
                if len(periods) < _MIN_PRINTED_PERIODS or not all(
                    any(ch.isalpha() for v in (row[0], row[-1]) for ch in v) for row in cells[headers:]
                ):
                    continue
            angle = (PDF_ROTATION_QUARTER_TURN if matrix.b > 0
                     else PDF_ROTATION_THREE_QUARTER_TURN if matrix.b < 0 else 0)
            bounds = rect * ~matrix * page.rotation_matrix & page.rect
            if not bounds.is_empty:
                notes = _separate_notes(cells, headers, window, edges, lines, rect.y1)
                result.append(PrintedGrid(bounds, cells, paths, headers, spans, angle, boxes, notes))
    return result


_CONTAINMENT = 0.8
_OVERLAP = 0.15


def _coverage(box: pymupdf.Rect, block: Block) -> float:
    if not block.bbox:
        return 0
    other = pymupdf.Rect(block.bbox)
    return (box & other).get_area() / other.get_area() if other.get_area() else 0


def _weak(table: Table) -> bool:
    """Do not disturb a usable grid with distinct headers and one value per cell."""
    if table.requires_review or len(table.cells) <= table.header_row_count or _fused_year(table):
        return True
    width = max(map(len, table.cells))
    if width == 1:
        return True
    names = [
        tuple(map(search_key, table.column_header_paths[c]))
        if c < len(table.column_header_paths)
        else tuple(search_key(row[c]) for row in table.cells[: table.header_row_count] if c < len(row) and row[c])
        for c in range(width)
        if any(c < len(row) and row[c].strip() for row in table.cells)
    ]
    return (
        not all(names)
        or len(set(names)) != len(names)
        or any(
            len(r) != width or any(re.fullmatch(r"\s*\d[\d.,]*(?:\s+\d[\d.,]*)+\s*", s) for s in r)
            for r in table.cells[table.header_row_count :]
        )
    )


def _install(
    native: pymupdf.Page,
    blocks: list[Block],
    grid: PrintedGrid,
    images: bool,
    index: int,
    damaged: bool,
    cited: frozenset[str],
) -> bool:
    overlaps = [(i, _coverage(grid.bounds, b)) for i, b in enumerate(blocks)]
    covered = [i for i, score in overlaps if score >= _CONTAINMENT and blocks[i].kind in {"text", "table"}]
    for i, score in overlaps:
        b = blocks[i]
        # A weak detector may extend the table down through a separate chart.
        # Keep the chart and the raw extraction, and only replace the table
        # when the two regions account for the oversized rectangle.
        if isinstance(b, Table) and b.bbox and _MIN_WEAK_TABLE_OVERLAP < score < _CONTAINMENT and _weak(b):
            original = pymupdf.Rect(b.bbox)
            tail = pymupdf.Rect(original.x0, grid.bounds.y1, original.x1, original.y1)
            if (
                abs(original.x0 - grid.bounds.x0) < _MAX_ORIGINAL_GRID_EDGE_DELTA_POINTS
                and abs(original.x1 - grid.bounds.x1) < _MAX_ORIGINAL_GRID_EDGE_DELTA_POINTS
                and abs(original.y0 - grid.bounds.y0) < _TABLE_TOP_ALIGNMENT_RATIO * original.height
                and any(
                    child.role == "chart"
                    and child.bbox
                    and child.bbox[1] >= grid.bounds.y1
                    and (tail & pymupdf.Rect(child.bbox)).get_area() > _MIN_TAIL_CHILD_OVERLAP * tail.get_area()
                    for child in blocks
                )
            ):
                covered.append(i)
        if isinstance(b, Table) and score > _OVERLAP and (i not in covered or not _weak(b)):
            return False
        if b.role == "chart" and score > _CONTAINMENT:
            return False
    previous = [blocks[i] for i in covered if isinstance(blocks[i], Table)]
    if any(b.locator in cited for b in previous):
        return False
    # A one-column child is often a fragment of a multilevel header. Retain
    # the parent locator so existing citations still address the same grid.
    previous.sort(key=lambda b: pymupdf.Rect(b.bbox).get_area(), reverse=True)
    if not previous and not grid.angle and not damaged:
        return False
    if any(
        b.kind == "image"
        and b.role == "chart"
        and b.bbox
        and (pymupdf.Rect(b.bbox) & grid.bounds).get_area() > grid.bounds.get_area() * _CONTAINMENT
        for b in blocks
    ):
        return False
    number = native.number + 1
    locator = previous[0].locator if previous else f"page:{number}:ruled:{index}"
    name = previous[0].filename if previous else f"page-{number:04d}-ruled-{index:03d}.csv"
    rendered = _crop(native, grid.bounds, grid.angle).tobytes("png") if images else b""
    content = "\n".join(" | ".join(row) for row in grid.cells)
    raw = "\n".join(blocks[i].text for i in covered)
    table = Table(
        number,
        locator,
        tuple(grid.bounds),
        content,
        grid.cells,
        grid.header_rows,
        grid.paths,
        name,
        preview=rendered,
        cell_spans=grid.spans,
        value_boxes=grid.value_boxes,
        number_notes=grid.number_notes,
        original_text=raw or None,
    )
    at = min(
        covered, default=next((i for i, b in enumerate(blocks) if b.bbox and b.bbox[1] > grid.bounds.y1), len(blocks))
    )
    for i in sorted(covered, reverse=True):
        del blocks[i]
    blocks.insert(at, table)
    return True


_MIN_ARABIC_WORDS = 3
_ARABIC_WORD = re.compile(r"[ء-ي]{2,}")
_MAX_PROSE_NUMBERS = 2


def _prose(native: pymupdf.Page, blocks: list[Block], matrix: pymupdf.Matrix, lines: list[list[Ink]]) -> int:
    """Only fill uncovered baselines. Do not turn a held grid into searchable prose."""
    count = 0
    for row in lines:
        if not any(g.restored for g in row):
            continue
        text = read_cell(row)
        words = len(_ARABIC_WORD.findall(text))
        numbers = len(re.findall(r"\d+(?:[.,٫٬]\d+)*", text))
        if (
            "\n" in text
            or _UNMAPPED.search(text)
            or words < _MIN_ARABIC_WORDS
            or numbers > max(_MAX_PROSE_NUMBERS, words // _MIN_ARABIC_WORDS)
        ):
            continue
        y = median(g.y for g in row)
        height = median(g.size for g in row)
        local = pymupdf.Rect(row[0].left, y - height, row[-1].right, y)
        box = local * ~matrix * native.rotation_matrix & native.rect
        if box.is_empty or any(
            b.bbox and (pymupdf.Rect(b.bbox) & box).get_area() > _OVERLAP * box.get_area() for b in blocks
        ):
            continue
        positions = [
            (i, pymupdf.Rect(b.bbox) * native.derotation_matrix * matrix) for i, b in enumerate(blocks) if b.bbox
        ]
        following = [(rect.y0, i) for i, rect in positions if rect.y0 > y]
        bottom, at = min(following, default=(float("inf"), len(blocks)))
        caption = at < len(blocks) and isinstance(blocks[at], Table) and bottom - y < _JOIN_GAP * height
        count += 1
        blocks.insert(
            at,
            Block(
                native.number + 1,
                f"page:{native.number + 1}:restored:{count}",
                tuple(box),
                text,
                role="caption" if caption else "text",
            ),
        )
    return count


def _stacked_values(table: Table) -> bool:
    pairs = 0
    for row in table.cells:
        if len(row) < _MIN_STACKED_VALUE_COLUMNS:
            continue
        for cell in row:
            lines = cell.splitlines()
            if len(lines) < _MIN_STACKED_NUMERIC_LINES or not all(literal_number(v) is not None for v in lines):
                continue
            pairs += 1
            if len(lines) >= _MIN_LINES or pairs >= _MIN_STACKED_VALUE_PAIRS:
                return True
    return False


def recover_printed_page(
    native: pymupdf.Page, page: Page, images: bool, *, cited: frozenset[str] = frozenset()
) -> Page:
    """Final layout pass. Preserve the source status and keep original text for auditing."""
    damaged = page.processing.get("route") == "damaged_text"
    layout = page.processing.get("layout")
    packed = [] if layout else [t for t in page.tables if _stacked_values(t)]
    if not (layout or packed) or not (damaged or any(_weak(t) for t in page.tables)):
        return page
    try:
        matrix, lines, repairs = physical_lines(native)
        grids = printed_grids(native, matrix, lines, prefer_assignment=not layout, coded=any(_fused_year(t) for t in page.tables))
    except (RuntimeError, ValueError, OverflowError):
        # Malformed text or vector streams should leave the first extraction intact.
        return page
    blocks = page.blocks.copy()
    count = sum(
        _install(native, blocks, g, images, i, damaged, cited)
        for i, g in enumerate(grids)
        if layout or any(_coverage(g.bounds, t) >= _CONTAINMENT for t in packed)
    )
    recovered = _prose(native, blocks, matrix, lines) if layout and damaged and repairs else 0
    if not (count or recovered):
        return page
    return replace(
        page,
        blocks=blocks,
        text="\n\n".join(b.text for b in blocks if b.text),
        processing={**page.processing, "ruled_grids": count, "restored_lines": recovered},
    )
