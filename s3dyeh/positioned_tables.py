"""Recover packed statistical body cells from the ruled header and printed row coordinates."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .book import search_key
from .digits import numeric_literal
from .resources import VOCABULARY
from .semantic_facts import _unit
from .statistical_checks import literal_number, year
from .tables import PdfGrid, StatisticalGrid, _PositionedWord, _ruled_value

# Extraction tolerances and evidence requirements.
_DETACHED_PERCENT_STRIP_VALUES = 2
_MAX_PERCENT_STRIP_BASELINE_DELTA_POINTS = 2
_REPEATED_YEAR_HEADER_ROWS = 2
_MIN_REPEATED_YEAR_HEADER_COLUMNS = 4
_MIN_REPEATED_YEAR_GROUPS = 2
_MIN_YEARS_PER_GROUP = 2
_MIN_PACKED_BODY_COLUMNS = 4
_MIN_PACKED_BODY_PRINTED_VALUES = 2
_MIN_PACKED_BODY_PEER_MATCHES = 2
_MIN_PACKED_BODY_SUPPORTED_COLUMNS = 2
_MIN_DETACHED_UNIT_ANNOTATIONS = 2
_MIN_REPAIRED_ROW_VALUES = 2
_MIN_REPAIRED_COLUMN_VALUES = 2
_MIN_POSITIONED_PARENT_GROUPS = 2
_MAX_ADJACENT_GRID_EDGE_DELTA_POINTS = 2
_DETACHED_HEADER_SOURCE_COLUMNS = 3
_MIN_REPAIRED_HEADER_COLUMNS = 4
_MAX_POSITIONED_ROW_BASELINE_SPREAD_POINTS = 2
_MIN_CONSECUTIVE_MONTHS = 3
_MAX_MONTH_BASELINE_SPREAD_POINTS = 3
_MAX_STUB_BASELINE_DELTA_POINTS = 3
_MIN_SELECTED_POSITIONED_ROWS = 3
_MIN_POSITIONED_COLUMN_GAP_POINTS = 5
_MAX_VALUE_MATCH_X_DELTA_POINTS = 5
_MAX_VALUE_MATCH_Y_DELTA_POINTS = 4

_MIN_POSITIONED_TABLE_ROWS = 6
_MAX_POSITIONED_TABLE_YEARS = 32
_MIN_SUPPORTED_COLUMN_VALUES = 8
_MAX_ADJACENT_TABLE_GAP_POINTS = 30
_MIN_MATCHING_COMPONENT_FRACTION = 0.5
_ROW_BOUNDARY_TOLERANCE_RATIO = 0.15
_MIN_CELL_RULE_COVERAGE = 0.7
_MIN_CONFIRMED_POSITION_FRACTION = 0.8


if TYPE_CHECKING:
    from .pdf import Table

_MONTHS = set(VOCABULARY["months_short"]) | set(VOCABULARY["months"])
_MONTH_ORDER = {label: i for names in (VOCABULARY["months_short"], VOCABULARY["months"]) for i, label in enumerate(names)}
_EPSILON = 1.0
_MALFORMED_DECIMAL = re.compile(r"[+−-]?\d+[.,٫٬]{2,}\d+")
_PRINTED_NUMBER = re.compile(r"[+−-]?\d[\d.,٫٬]*[%٪]?")


def month_axis(paths: list[list[str]]) -> list[int]:
    """Return a single contiguous run of distinct month columns."""
    months = {}
    for i, path in enumerate(paths):
        labels = {
            _MONTH_ORDER[token] for s in path for token in re.findall(r"[a-z]+", s.casefold()) if token in _MONTH_ORDER
        }
        if len(labels) == 1:
            months[i] = next(iter(labels))
    if len(months) < _MIN_CONSECUTIVE_MONTHS or max(months) - min(months) + 1 != len(months):
        return []
    order = list(months.values())
    if any(abs(b - a) != 1 for a, b in zip(order, order[1:])) or len(set(order)) != len(order):
        return []
    return list(months)


def detached_percent(table: Table, words: list[_PositionedWord]) -> Table:
    """Retain a paired percentage strip between a month axis and its first data row."""
    paths = table.column_header_paths
    if not paths or not table.bbox or table.requires_review:
        return table
    cols = month_axis(paths)
    if not cols or any(_unit(v) for c in cols for v in paths[c]):
        return table
    left, top, right, bottom = table.bbox
    inside = [w for w in words if left < w.x < right and top < w.y < bottom]
    months = sorted((w for w in inside if _period(w.text) == "month"), key=lambda w: w.x)
    if len(months) != len(cols) or max(w.y for w in months) - min(w.y for w in months) > _MAX_MONTH_BASELINE_SPREAD_POINTS:
        return table
    if any(w.text not in paths[c] for w, c in zip(months, cols, strict=True)):
        return table
    y = max(w.y for w in months)
    first = min((w.y for w in inside if w.y > y and literal_number(w.text) is not None), default=None)
    if first is None:
        return table
    strip = sorted((w for w in inside if y < w.y < first - 2), key=lambda w: w.x)
    if len(strip) != _DETACHED_PERCENT_STRIP_VALUES or abs(strip[0].y - strip[1].y) > _MAX_PERCENT_STRIP_BASELINE_DELTA_POINTS:
        return table
    annotated = [p.copy() for p in paths]
    for w, edge in zip(strip, (0, -1), strict=True):
        if w.text not in {"(%)", "(٪)"} or abs(w.x - months[edge].x) > (months[-1].x - months[0].x) / (len(cols) - 1):
            return table
        annotated[cols[edge]].append(w.text)
    return replace(table, column_header_paths=annotated)


def repeated_year_columns(table: Table, words: list[_PositionedWord]) -> Table | None:
    """Unpack repeated annual groups only if positions, literals and all printed totals agree."""
    if table.header_row_count != _REPEATED_YEAR_HEADER_ROWS or len(table.cells) < _MIN_POSITIONED_TABLE_ROWS or not table.bbox or table.value_boxes or table.number_notes:
        return None
    head, dates, *body = table.cells
    if len(head) < _MIN_REPEATED_YEAR_HEADER_COLUMNS or any(len(row) != len(head) for row in table.cells):
        return None
    groups = [v for v in head[1:-1] if v.strip()]
    years = " ".join(dates[1:-1]).split()
    if len(groups) < _MIN_REPEATED_YEAR_GROUPS or len(years) % len(groups) or not len(head) - 2 < len(years) <= _MAX_POSITIONED_TABLE_YEARS:
        return None
    size = len(years) // len(groups)
    if size < _MIN_YEARS_PER_GROUP or len(set(groups)) != len(groups) or len(set(years)) != size or not all(map(year, years)):
        return None
    if years[:size] * len(groups) != years or any(v.strip() for v in (dates[0], dates[-1])):
        return None
    has_unit = not any(body[0][1:]) and _unit(body[0][0]) is not None
    data = body[int(has_unit) :]
    if search_key(data[-1][0]) not in VOCABULARY["totals"]:
        return None
    rows = []
    for row in data:
        values = " ".join(row[1:-1]).split()
        if not row[0] or not row[-1] or len(values) != len(years) or any(literal_number(s) is None for s in values):
            return None
        rows.append(values)
    for column in zip(*rows, strict=True):
        if sum(map(literal_number, column[:-1])) != literal_number(column[-1]):
            return None
    left, top, right, bottom = table.bbox
    inside = [w for w in words if left < w.x < right and top < w.y < bottom]
    numbers = sorted((w for w in inside if literal_number(w.text) is not None), key=lambda w: w.y)
    width = len(years)
    if len(numbers) != (len(data) + 1) * width:
        return None
    xs = sorted(w.x for w in numbers[:width])
    gap = min(b - a for a, b in zip(xs, xs[1:]))
    if gap < _MIN_POSITIONED_COLUMN_GAP_POINTS:
        return None
    # Axis titles must be centred on the corresponding groups in the native text layer.
    for i, label in enumerate(groups):
        center = (xs[i * size] + xs[(i + 1) * size - 1]) / 2
        ink = {search_key(w.text) for w in inside if w.y < numbers[0].y and abs(w.x - center) < gap * size / 2}
        if not set(search_key(label).split()) <= ink:
            return None
    for i, expected in enumerate([years, *rows]):
        band = sorted(numbers[i * width : (i + 1) * width], key=lambda w: w.x)
        if max(w.y for w in band) - min(w.y for w in band) > _MAX_POSITIONED_ROW_BASELINE_SPREAD_POINTS:
            return None
        if any(abs(w.x - x) > gap / 4 or w.text != v for x, w, v in zip(xs, band, expected, strict=True)):
            return None
        if i:
            label = data[i - 1][0]
            ink = sorted((w for w in inside if w.x < xs[0] - gap / 2 and abs(w.y - band[0].y) <= _MAX_STUB_BASELINE_DELTA_POINTS), key=lambda w: w.x)
            if search_key(" ".join(w.text for w in ink)) != search_key(label):
                return None
    paths = [[head[0]], *[[groups[j // size], v] for j, v in enumerate(years)], [head[-1]]]
    cells = [[head[0], *[groups[j // size] if not j % size else "" for j in range(width)], head[-1]], ["", *years, ""]]
    if has_unit:
        cells.append([body[0][0], *([""] * (width + 1))])
    cells.extend([row[0], *vals, row[-1]] for row, vals in zip(data, rows, strict=True))
    spans = [[0, 0, 2, 1], [0, width + 1, 2, 1], *[[0, i * size + 1, 1, size] for i in range(len(groups))]]
    if has_unit:
        spans.append([2, 0, 1, width + 2])
    return replace(
        table,
        cells=cells,
        column_header_paths=paths,
        cell_spans=spans,
        cell_styles={},
        text="\n".join(" | ".join(r) for r in cells),
        original_text=table.original_text or table.text,
        requires_review=False,
    )


def _printed_value(text: str) -> bool:
    # A malformed printed decimal still occupies a real cell. Preserve its
    # literal when both source readers agree; never invent a numeric value.
    return _ruled_value(text) or bool(_MALFORMED_DECIMAL.fullmatch(numeric_literal(text)))


def packed_body(cells: list[list[str]]) -> bool:
    counts = []
    for row in cells:
        for j, cell in enumerate(row):
            # A spaced dash is a valid missing-value marker, but between
            # endpoints on a numeric table's margin it may denote one band.
            if (len(row) >= _MIN_PACKED_BODY_COLUMNS and j in (0, len(row) - 1)
                    and re.fullmatch(r"\s*\d+\s*[-–−]\s*\d+\s*", cell)
                    and sum(_printed_value(s) for s in row[1:-1]) >= _MIN_PACKED_BODY_PRINTED_VALUES):
                continue
            parts = cell.split()
            count = sum(_printed_value(v) for v in parts)
            if count >= max(3, len(parts) * _MIN_MATCHING_COMPONENT_FRACTION):
                # One collapsed band is enough when surrounding complete
                # rows demonstrate that those blank slots are data columns.
                if (j > 0 and j + count < len(row) and not any(row[j+1:j+count])
                        and sum(len(peer) == len(row)
                                and all(_printed_value(v) for v in peer[j:j+count])
                                for peer in cells if peer is not row) >= _MIN_PACKED_BODY_PEER_MATCHES):
                    return True
                counts.append(count)
    return len(counts) >= _MIN_PACKED_BODY_SUPPORTED_COLUMNS or any(n >= _MIN_SUPPORTED_COLUMN_VALUES for n in counts)


def _period(text: str) -> str:
    value = text.strip().casefold().rstrip(".")
    if value in _MONTHS:
        return "month"
    if year(text) is not None:
        return "year"
    return ""


def _detached_units(paths: list[list[str]], columns: list[int], words: list[_PositionedWord], header: PdfGrid, body: PdfGrid) -> list[list[str]]:
    strip = sorted((w for w in words if header.bounds[3] <= w.y < body.bounds[1] and header.bounds[0] <= w.x <= header.bounds[2]
                    and re.fullmatch(r"[A-Za-z]+|/", w.text)), key=lambda w: w.x)
    clauses = [s.strip() for s in " ".join(w.text for w in strip).split("/") if s.strip()]
    annotated = [p.copy() for p in paths]
    units = set()
    for c in columns:
        leaf = paths[c][-1].splitlines()[-1].strip()
        matches = [clause[len(leaf):].strip() for clause in clauses if clause.casefold().startswith(leaf.casefold() + " ")]
        if len(matches) != 1:
            return paths
        literal = re.sub(r"^in\s+", "", matches[0], flags=re.I)
        if not (unit := _unit(literal)):
            return paths
        annotated[c][-1] += f" ({literal})"
        units.add(unit)
    return annotated if len(units) >= _MIN_DETACHED_UNIT_ANNOTATIONS else paths


def _columns(grid: PdfGrid, header_rows: list[int], body: PdfGrid, width: int) -> list[float]:
    boxes = [box for r in header_rows for box in grid.row_cells[r] if box]
    if not boxes:
        return []
    left, right = min(b[0] for b in boxes), max(b[2] for b in boxes)
    # Header leaf cells establish the measures, while body label cells can add
    # bilingual subcolumns (e.g. maximum/minimum). Ignore off-table artifacts.
    candidates = {x for row in body.row_cells for box in row if box for x in (box[0], box[2]) if left <= x <= right}
    candidates.update(x for box in boxes for x in (box[0], box[2]))
    edges = sorted(candidates)
    return edges if len(edges) == width + 1 else []


def _word_bins(words: list[_PositionedWord], edges: list[float], row: tuple[float, float], columns: list[int]) -> list[list[str]]:
    top, bottom = row
    return [[w.text for w in words if top <= w.y < bottom and edges[c] <= w.x < edges[c + 1] and _printed_value(w.text)]
            for c in columns]


def _numeric_key(value: str) -> str:
    return numeric_literal(value).strip()


def _align_baselines(native: list[_PositionedWord], plumber: list[_PositionedWord]) -> list[_PositionedWord]:
    """The two font readers can straddle a rule with the same printed glyphs."""
    by_value = defaultdict(list)
    for w in native:
        if _printed_value(w.text):
            by_value[_numeric_key(w.text)].append(w)
    aligned = []
    for w in plumber:
        matches = [v for v in by_value.get(_numeric_key(w.text), []) if abs(w.x-v.x) <= _MAX_VALUE_MATCH_X_DELTA_POINTS and abs(w.y-v.y) <= _MAX_VALUE_MATCH_Y_DELTA_POINTS]
        aligned.append(replace(w, y=matches[0].y) if len(matches) == 1 else w)
    return aligned


def _row_values(words: list[_PositionedWord], second: list[_PositionedWord], edges: list[float], row: tuple[float, float],
                columns: list[int], raw: list[str]) -> tuple[list[str], int] | None:
    a = _word_bins(words, edges, row, columns)
    b = _word_bins(second, edges, row, columns)
    values, confirmed = [], 0
    raw_tokens = Counter(_numeric_key(v) for cell in raw for v in cell.split() if _printed_value(v))
    for native, plumber in zip(a, b, strict=True):
        if len(native) > 1 or len(plumber) > 1:
            return None
        if native and plumber:
            if _numeric_key(native[0]) != _numeric_key(plumber[0]):
                return None
            confirmed += 1
            values.append(native[0])
        elif native or plumber:
            # One reader may omit ink or give a word an oversized bounding box.
            # Use the actual position only when the second reading or raw cell
            # also contains the literal or a repeated decimal separator.
            value = (native or plumber)[0]
            key = _numeric_key(value)
            all_raw = numeric_literal(" ".join(raw))
            if _MALFORMED_DECIMAL.fullmatch(key) or (key not in raw_tokens and not re.search(r"(?<![\d.,٫٬])" + re.escape(key) + r"(?![\d.,٫٬])", all_raw)):
                return None
            values.append(value)
        else:
            values.append("")
    return values, confirmed


def _spans(grid: PdfGrid, rows: list[int], edges: list[float], cells: list[list[str]], offset: int = 0) -> list[list[int]]:
    result = []
    for i, r in enumerate(rows):
        for c, box in enumerate(grid.row_cells[r]):
            if not box or c >= len(cells[i]) or not cells[i][c] or box[0] not in edges or box[2] not in edges:
                continue
            start, stop = edges.index(box[0]), edges.index(box[2])
            if start != c:
                continue
            height = sum(grid.row_tops[rr] < box[3] - _EPSILON for rr in rows[i:])
            if height < 1 or (height == 1 and stop - start == 1):
                continue
            if all(not cells[j][k] for j in range(i, i + height) for k in range(start, stop) if (j, k) != (i, c)):
                result.append([i + offset, c, height, stop - start])
    return result


def _shared_values(grid: PdfGrid, selected: list[int], rows: list[list[str]], edges: list[float], columns: list[int],
                   native: list[_PositionedWord], plumber: list[_PositionedWord], horizontal: list[tuple[float, float, float]],
                   offset: int) -> list[list[int]]:
    """Preserve a printed value centered across a missing row divider, once."""
    spans = []
    for i, (r, following) in enumerate(zip(selected, selected[1:])):
        if following != r + 1:
            continue
        boundary = grid.row_tops[following]
        bottom = grid.row_tops[following + 1] if following + 1 < len(grid.row_tops) else grid.bounds[3]
        tolerance = min(boundary - grid.row_tops[r], bottom - boundary) * _ROW_BOUNDARY_TOLERANCE_RATIO
        rules = [(lo, hi) for y, lo, hi in horizontal if abs(y - boundary) <= _EPSILON]
        if not rules:
            continue
        def ruled(c: int) -> bool:
            return any(min(hi, edges[c + 1]) - max(lo, edges[c]) >= (edges[c + 1] - edges[c]) * _MIN_CELL_RULE_COVERAGE for lo, hi in rules)
        if not any(ruled(c) for c in columns):
            continue
        for c in columns:
            first, second = rows[i][c], rows[i+1][c]
            if bool(first) == bool(second) or ruled(c):
                continue
            value = first or second
            if not _ruled_value(value):
                continue
            if not any(box and box[0] <= edges[c] and box[2] >= edges[c + 1] and box[3] >= bottom - _EPSILON
                       for box in grid.row_cells[r]):
                continue
            if all(any(edges[c] <= w.x < edges[c+1] and abs(w.y-boundary) <= tolerance and _numeric_key(w.text) == _numeric_key(value)
                       for w in words) for words in (native, plumber)):
                rows[i][c], rows[i+1][c] = value, ""
                spans.append([offset + i, c, 2, 1])
    return spans


def _repair(index: int, grid: PdfGrid, cells: list[list[str]], header_index: int, header: PdfGrid,
            header_cells: list[list[str]], header_rows: list[int], columns: list[int], body_rows: range,
            native: list[_PositionedWord], plumber: list[_PositionedWord], horizontal: list[tuple[float, float, float]], *, detached: bool = False,
            paths: list[list[str]] | None = None) -> StatisticalGrid | None:
    width = len(header_cells[0])
    edges = _columns(header, header_rows, grid, width)
    if not edges or columns != list(range(columns[0], columns[-1] + 1)):
        return None
    result, selected, confirmed, occupied = [], [], 0, 0
    for r in body_rows:
        row = cells[r]
        if detached:
            left, right = row[0], row[-1]
            labels = [left, *([""] * (width - 2)), right]
        else:
            labels = [value if c not in columns else "" for c, value in enumerate(row)]
        # Body rows must have a physical label on both sides. Overlapping
        # phantom cells and notes must not create additional observations.
        if not any(v.strip() for v in labels[:columns[0]]) or not any(v.strip() for v in labels[columns[-1] + 1:]):
            continue
        bottom = grid.row_tops[r + 1] if r + 1 < len(grid.row_tops) else grid.bounds[3]
        bounds = grid.row_tops[r], bottom
        read = _row_values(native, plumber, edges, bounds, columns, row)
        if read is None:
            return None
        values, agreement = read
        if any(values):
            if sum(bool(v) for v in values) < _MIN_REPAIRED_ROW_VALUES:
                return None
            confirmed += agreement
            occupied += sum(bool(v) for v in values)
        for c, v in zip(columns, values, strict=True):
            labels[c] = v
        result.append(labels)
        selected.append(r)
    if len(selected) < _MIN_SELECTED_POSITIONED_ROWS or occupied < len(columns) * 2 or confirmed < occupied * _MIN_CONFIRMED_POSITION_FRACTION:
        return None
    if any(sum(bool(row[c]) for row in result) < _MIN_REPAIRED_COLUMN_VALUES for c in columns):
        return None
    # A vertically merged raw cell can cover multiple true rows. Its numeric
    # inventory must still be represented exactly, without duplicating a strip.
    raw_numbers = Counter(token for r in selected for c in ([1] if detached else columns)
                          for token in _PRINTED_NUMBER.findall(numeric_literal(cells[r][c])))
    recovered_numbers = Counter(token for row in result for c in columns
                                for token in _PRINTED_NUMBER.findall(numeric_literal(row[c])))
    if raw_numbers - recovered_numbers:
        return None
    # Every physical numeric word inside the body must be assigned to an
    # actual label row, including rows whose native cell was vertically merged.
    top = grid.row_tops[selected[0]]
    last = selected[-1]
    bottom = grid.row_tops[last + 1] if last + 1 < len(grid.row_tops) else grid.bounds[3]
    for r in range(selected[0], last + 1):
        if r not in selected:
            hi = grid.row_tops[r + 1] if r + 1 < len(grid.row_tops) else bottom
            if any(_word_bins(native, edges, (grid.row_tops[r], hi), columns)) or any(_word_bins(plumber, edges, (grid.row_tops[r], hi), columns)):
                return None
    head = [header_cells[r].copy() for r in header_rows]
    header_top = header.row_tops[header_rows[0]]
    header_bottom = max(box[3] for r in header_rows for box in header.row_cells[r] if box)
    coverage = ((edges[0], header_top, edges[-1], header_bottom), (edges[0], top, edges[-1], bottom))
    spans = _spans(header, header_rows, edges, head)
    if not detached:
        spans += _spans(grid, selected, edges, result, len(head))
    spans += _shared_values(grid, selected, result, edges, columns, native, plumber, horizontal, len(head))
    indices = (header_index, index) if detached else (index,)
    return StatisticalGrid(indices, (edges[0], header_top, edges[-1], bottom), head + result, len(head),
                           column_header_paths=paths, cell_spans=spans, coverage_bounds=coverage,
                           extraction_method="s3dyeh-positioned-columns")


def recover_positioned_grids(grids: list[PdfGrid], units: dict[int, dict[str, Any]], native: list[_PositionedWord],
                             plumber: list[_PositionedWord], horizontal: list[tuple[float, float, float]] | None = None) -> list[tuple[int, list[StatisticalGrid]]]:
    """Recover same-grid panels and nearby detached headings with independently read numeric ink."""
    repaired = []
    horizontal = horizontal or []
    plumber = _align_baselines(native, plumber)
    used = set()
    for index, unit in units.items():
        if index in used or index >= len(grids):
            continue
        cells = unit["locatorJson"]["cells"]
        grid = grids[index]
        if not packed_body(cells) or len(cells) != len(grid.cells):
            continue
        width = len(cells[0])
        if (any(len(row) != width for row in cells) or len(grid.row_cells) != len(cells)
                or any(len(row) != width for row in grid.row_cells)):
            continue
        axes = []
        for r, row in enumerate(cells):
            for kind in ("year", "month"):
                cols = [i for i, v in enumerate(row) if _period(v) == kind]
                periods = [year(row[c]) if kind == "year" else _MONTH_ORDER[row[c].strip().casefold().rstrip(".")] for c in cols]
                if (len(cols) >= (12 if kind == "month" else 3) and len(set(periods)) == len(periods)
                        and periods in (sorted(periods), sorted(periods, reverse=True))
                        and cols == list(range(cols[0], cols[-1] + 1))):
                    axes.append((r, kind, cols))
        panels = []
        if axes:
            # A monthly header may contain the Arabic leaf row and its English counterpart.
            if axes[0][1] == "month":
                axes = [axes[0]]
            for i, (r, kind, cols) in enumerate(axes):
                headers = list(range(r + 1)) if kind == "month" else [r]
                end = axes[i + 1][0] if i + 1 < len(axes) else len(cells)
                part = _repair(index, grid, cells, index, grid, cells, headers, cols,
                               range(r + 1, end), native, plumber, horizontal)
                if part is None:
                    panels = []
                    break
                panels.append(part)
        else:
            # Multi-tier year/measure headings have one year over two or more
            # precisely ruled columns. The leaf cells determine each lane.
            for r in range(min(4, len(cells) - 1)):
                parents = [box for v, box in zip(cells[r], grid.row_cells[r], strict=True) if year(v) is not None and box]
                if len(parents) < _MIN_POSITIONED_PARENT_GROUPS:
                    continue
                cols = [c for c, box in enumerate(grid.row_cells[r + 1]) if box and cells[r + 1][c].strip()
                        and any(parent[0] <= box[0] and box[2] <= parent[2] for parent in parents)]
                if len(cols) < len(parents) * 2:
                    continue
                part = _repair(index, grid, cells, index, grid, cells, [r, r + 1], cols,
                               range(r + 2, len(cells)), native, plumber, horizontal)
                if part:
                    panels = [part]
                    break
        if not panels and index > 0 and index - 1 in units and index - 1 not in used:
            previous = units[index - 1]["locatorJson"]
            head, header = previous["cells"], grids[index - 1]
            paths = previous.get("columnHeaderPaths", [])
            if (len(head) == previous.get("headerRowCount") and len(paths) == len(head[0]) and len(head[0]) > width
                    and abs(header.bounds[0] - grid.bounds[0]) <= _MAX_ADJACENT_GRID_EDGE_DELTA_POINTS and abs(header.bounds[2] - grid.bounds[2]) <= _MAX_ADJACENT_GRID_EDGE_DELTA_POINTS
                    and 0 <= grid.bounds[1] - header.bounds[3] <= _MAX_ADJACENT_TABLE_GAP_POINTS and width == _DETACHED_HEADER_SOURCE_COLUMNS):
                cols = [i for i, path in enumerate(paths) if any(_period(v) == "year" for v in path)]
                if len(cols) >= _MIN_REPAIRED_HEADER_COLUMNS:
                    paths = _detached_units(paths, cols, plumber, header, grid)
                    part = _repair(index, grid, cells, index - 1, header, head, list(range(len(head))), cols,
                                   range(len(cells)), native, plumber, horizontal, detached=True, paths=paths)
                    if part:
                        panels = [part]
        if panels:
            repaired.append((panels[0].grid_indices[0], panels))
            used.update(i for part in panels for i in part.grid_indices)
    return repaired
