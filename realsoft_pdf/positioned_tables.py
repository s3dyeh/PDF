"""Recover packed statistical body cells from the ruled header and printed row coordinates."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import re
from typing import Any

from .digits import numeric_literal
from .resources import VOCABULARY
from .semantic_facts import _unit
from .statistical_checks import year
from .tables import PdfGrid, StatisticalGrid, _PositionedWord, _ruled_value

_MONTHS = set(VOCABULARY["months_short"]) | set(VOCABULARY["months"])
_MONTH_ORDER = {label: i for names in (VOCABULARY["months_short"], VOCABULARY["months"]) for i, label in enumerate(names)}
_EPSILON = 1.0
_MALFORMED_DECIMAL = re.compile(r"[+−-]?\d+[.,٫٬]{2,}\d+")
_PRINTED_NUMBER = re.compile(r"[+−-]?\d[\d.,٫٬]*[%٪]?")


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
            if (len(row) >= 4 and j in (0, len(row) - 1)
                    and re.fullmatch(r"\s*\d+\s*[-–−]\s*\d+\s*", cell)
                    and sum(_printed_value(s) for s in row[1:-1]) >= 2):
                continue
            parts = cell.split()
            count = sum(_printed_value(v) for v in parts)
            if count >= max(3, len(parts) * 0.5):
                counts.append(count)
    return len(counts) >= 2 or any(n >= 8 for n in counts)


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
    return annotated if len(units) >= 2 else paths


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
        matches = [v for v in by_value.get(_numeric_key(w.text), []) if abs(w.x-v.x) <= 5 and abs(w.y-v.y) <= 4]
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
        tolerance = min(boundary - grid.row_tops[r], bottom - boundary) * 0.15
        rules = [(lo, hi) for y, lo, hi in horizontal if abs(y - boundary) <= _EPSILON]
        if not rules:
            continue
        def ruled(c: int) -> bool:
            return any(min(hi, edges[c + 1]) - max(lo, edges[c]) >= (edges[c + 1] - edges[c]) * 0.7 for lo, hi in rules)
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
            if sum(bool(v) for v in values) < 2:
                return None
            confirmed += agreement
            occupied += sum(bool(v) for v in values)
        for c, v in zip(columns, values, strict=True):
            labels[c] = v
        result.append(labels)
        selected.append(r)
    if len(selected) < 3 or occupied < len(columns) * 2 or confirmed < occupied * 0.8:
        return None
    if any(sum(bool(row[c]) for row in result) < 2 for c in columns):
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
                           extraction_method="realsoft-positioned-columns")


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
        if any(len(row) != width for row in cells):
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
                if len(parents) < 2:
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
                    and abs(header.bounds[0] - grid.bounds[0]) <= 2 and abs(header.bounds[2] - grid.bounds[2]) <= 2
                    and 0 <= grid.bounds[1] - header.bounds[3] <= 30 and width == 3):
                cols = [i for i, path in enumerate(paths) if any(_period(v) == "year" for v in path)]
                if len(cols) >= 4:
                    paths = _detached_units(paths, cols, plumber, header, grid)
                    part = _repair(index, grid, cells, index - 1, header, head, list(range(len(head))), cols,
                                   range(len(cells)), native, plumber, horizontal, detached=True, paths=paths)
                    if part:
                        panels = [part]
        if panels:
            repaired.append((panels[0].grid_indices[0], panels))
            used.update(i for part in panels for i in part.grid_indices)
    return repaired
