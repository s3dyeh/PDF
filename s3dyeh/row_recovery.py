"""Recover a damaged run within an otherwise aligned annual table."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace
from statistics import median
from typing import TYPE_CHECKING

import pymupdf

from .cell_assignment import assign_cells
from .pdf import Table
from .printed_text import Ink
from .ruled_tables import _cells
from .statistical_checks import literal_number, year
from .tables import _PositionedWord

# Extraction tolerances and evidence requirements.
_MIN_REPEATED_LEGEND_MARKER_OCCURRENCES = 2
_MIN_ROW_PATH_CANDIDATES = 4

_MAX_ROW_PATH_CANDIDATES = 32
_MAX_CANDIDATE_ROW_INDICES = 100
_MAX_ROW_RECOVERY_LINES = 1200
_MAX_ROW_RECOVERY_WORDS = 5000
_GLYPH_ROW_BASELINE_TOLERANCE_EM = 0.45
_MAX_INTERNAL_RULE_WIDTH_RATIO = 0.8
_MIN_COLUMN_CUT_GAP_EM = 0.45
_MIN_ROW_GRID_OVERLAP = 0.90
_GLYPH_BASELINE_CENTER_OFFSET_EM = 0.3
_NEARBY_WORD_BASELINE_TOLERANCE_EM = 0.48
_CELL_ASSIGNMENT_ROW_HALF_HEIGHT_EM = 0.55
_ROW_LABEL_X_MARGIN_EM = 0.2
_DUPLICATE_CANDIDATE_BASELINE_TOLERANCE_EM = 0.5


if TYPE_CHECKING:
    from .panel_recovery import Panel

_NOTE_PREFIX = re.compile(r"(\(\d{1,2}\))\s*(\d[\d,.]*)")
_STRAY = re.compile(r"[A-Za-z]\n(\d[\d,.]*)\n[A-Za-z]")


def _letters(text: str) -> str:
    return "".join(c for c in text if c.isalpha()).casefold().replace("ی", "ي")


def _candidates(table: Table) -> list[int]:
    paths = table.column_header_paths
    if not paths and table.header_row_count:
        paths = [list(p) for p in zip(*table.cells[: table.header_row_count], strict=False)]
    if not (
        _MIN_ROW_PATH_CANDIDATES <= len(paths) <= _MAX_ROW_PATH_CANDIDATES
        and table.bbox
        and not table.requires_review
        and not table.value_boxes
        and not table.number_notes
        and all(any(year(s) for s in path) for path in paths[1:-1])
    ):
        return []
    result = []
    for i, row in enumerate(table.cells[table.header_row_count :], table.header_row_count):
        if len(row) != len(paths) or not _letters(row[0]) or not _letters(row[-1]):
            continue
        known = sum(literal_number(v) is not None for v in row[1:-1])
        if not 0 < known < len(paths) - 2:
            continue
        if (
            (not row[-2] and known == len(paths) - 3)
            or any(_NOTE_PREFIX.fullmatch(s) for s in row[1:-1])
            or re.search(r"[A-Za-z]\d|\d[A-Za-z]", row[1])
            or _STRAY.fullmatch(row[1])
            or row[1].startswith(") ")
        ):
            result.append(i)
    return result


def _overprinted(
    native: pymupdf.Page, xs: list[float], y: float, em: float, row: list[str], values: list[str]
) -> str | None:
    # The PDF may paint the end of a label on top of two measures.
    # Require distinct native drawing spans and a matching text-flow read.
    spans = []
    for s in native.get_texttrace():
        a, b, c, d = s["bbox"]
        if s["type"] != 0 or s["opacity"] <= 0 or abs((b + d) / 2 - y) > em * _GLYPH_ROW_BASELINE_TOLERANCE_EM:
            continue
        text = "".join(chr(g[0]) for g in s["chars"]).strip()
        spans.append((a, c, text))
    labels = [v for a, c, v in spans if xs[0] - em <= a < xs[1] < c and v.startswith(row[0])]
    if len(labels) != 1 or any(
        len([s for a, c, s in spans if xs[j] <= (a + c) / 2 < xs[j + 1] and s == v]) != 1
        for j, v in enumerate(values, 1)
    ):
        return None
    if _letters(labels[0]) != _letters("".join(row[:-1])):
        return None
    return labels[0]


def _reconcile(
    native: pymupdf.Page,
    xs: list[float],
    y: float,
    em: float,
    row: list[str],
    printed: list[str],
    values: list[str],
    legends: set[str],
) -> tuple[list[str], dict[int, str]] | None:
    changes = {}
    fixed = row.copy()
    if printed[0] and _letters(printed[0]) != _letters(row[0]):
        return None
    if not printed[0] and (not printed[-1] or _letters(printed[-1]) != _letters(row[-1])):
        return None
    for j, v in enumerate(values, 1):
        old = row[j]
        if literal_number(old) is not None:
            if old != v:
                return None
            continue
        if m := _NOTE_PREFIX.fullmatch(old):
            if m[1] not in legends or m[2] != v or printed[j].replace(" ", "") not in (v, old.replace(" ", "")):
                return None
            changes[j] = m[1]
        elif j == len(row) - 2 and not old and printed[j] == v:
            if row[-1].startswith(v) and _letters(row[-1]) == _letters(printed[-1]):
                fixed[-1] = row[-1][len(v) :].strip()
            elif not printed[0] or _letters(row[-1]) != _letters(printed[-1]):
                return None
        elif j == 1 and (stray := _STRAY.fullmatch(old)) and stray[1] == v and printed[j] == v:
            changes[j] = old
        elif j == 1 and old == ") " + v and row[0].count("(") == row[0].count(")") + 1 and printed[j] == old:
            fixed[0] += ")"
        elif j == 1 and re.search(r"[A-Za-z]\d|\d[A-Za-z]", old):
            label = _overprinted(native, xs, y, em, row, values)
            if not label:
                return None
            fixed[0] = label
            break
        else:
            return None
    fixed[1:-1] = values
    return fixed, changes


def _ruled_edges(native: pymupdf.Page, box: pymupdf.Rect, width: int, y: float, em: float) -> list[float]:
    # A body may have no shaded header but carry rules through every row.
    edges = [box.x0, box.x1]
    for stroke in native.get_cdrawings():
        rect = pymupdf.Rect(stroke["rect"])
        if rect.y0 < y < rect.y1 and rect.height > em and rect.width < box.width * _MAX_INTERNAL_RULE_WIDTH_RATIO:
            edges.extend([rect.x0, rect.x1])
    cuts = []
    for x in sorted(edges):
        if box.x0 - em < x < box.x1 + em and (not cuts or x - cuts[-1] > em * _MIN_COLUMN_CUT_GAP_EM):
            cuts.append(x)
    return cuts if len(cuts) == width + 1 else []


def repair_rows(
    native: pymupdf.Page,
    table: Table,
    indices: list[int],
    lines: list[list[Ink]],
    frames: list[Panel],
    em: float,
    words: list[_PositionedWord],
    pix: pymupdf.Pixmap,
) -> tuple[Table, dict]:
    from .panel_recovery import _contrast

    box = pymupdf.Rect(table.bbox)
    width = len(table.cells[indices[0]])
    grids = [f for f in frames if len(f.cuts) == width + 1 and (f.box & box).get_area() > _MIN_ROW_GRID_OVERLAP * box.get_area()]
    if len(grids) > 1 or len(indices) > _MAX_CANDIDATE_ROW_INDICES or len(lines) > _MAX_ROW_RECOVERY_LINES or len(words) > _MAX_ROW_RECOVERY_WORDS:
        return table, {}
    axes = [r.at for r in grids[0].cuts] if grids else []
    markers = Counter(
        m[1] for row in table.cells for s in row[1:-1] if (m := re.fullmatch(r"(\(\d{1,2}\))\s*\d[\d,.]*", s))
    )
    text = native.get_text()
    legends = {m for m, n in markers.items() if n >= _MIN_REPEATED_LEGEND_MARKER_OCCURRENCES or re.search(r"(?m)^\s*" + re.escape(m) + r"\s*[A-Za-z]", text)}
    candidates = []
    for line in lines:
        y = median(g.y - _GLYPH_BASELINE_CENTER_OFFSET_EM * g.size for g in line)
        if not box.y0 < y < box.y1:
            continue
        nearby = [w for w in words if abs(w.y - y) < em * _NEARBY_WORD_BASELINE_TOLERANCE_EM and box.x0 < w.x < box.x1]
        if len(nearby) < width - 2:
            continue
        xs = axes or _ruled_edges(native, box, width, y, em)
        if not xs:
            continue
        active = [w for w in nearby if xs[1] <= w.x < xs[-2]]
        if len(active) != width - 2:
            continue
        placement = assign_cells(active, xs[1:-1], [y - _CELL_ASSIGNMENT_ROW_HALF_HEIGHT_EM * em, y + _CELL_ASSIGNMENT_ROW_HALF_HEIGHT_EM * em])
        if not placement:
            continue
        values = [placement[0, j] for j in range(width - 2)]
        fields = _cells([g for g in line if box.x0 - em * _ROW_LABEL_X_MARGIN_EM < g.x < box.x1 + em * _ROW_LABEL_X_MARGIN_EM], xs)
        for i in indices:
            row = table.cells[i]
            if any(literal_number(s) is not None and s != v for s, v in zip(row[1:-1], values, strict=True)):
                continue
            match = _reconcile(native, xs, y, em, row, fields, values, legends)
            if not match:
                continue
            ordered = sorted(active, key=lambda w: w.x)
            if any(
                w.text != v or not _contrast(pix, pymupdf.Rect(w.bounds)) for w, v in zip(ordered, values, strict=True)
            ):
                continue
            candidates.append((i, y, match, ordered))
    rows = table.cells.copy()
    # A second identical row in the input could own the same source line.
    # Require a unique left label and confirmed measurement prefix.

    notes = {}
    evidence = {}
    for i, y, (fixed, ann), ordered in candidates:
        if sum(j == i or abs(y - yy) < em * _DUPLICATE_CANDIDATE_BASELINE_TOLERANCE_EM for j, yy, _, _ in candidates) != 1:
            continue
        if any(
            other != i
            and len(row) == width
            and _letters(row[0]) == _letters(rows[i][0])
            and all(literal_number(v) is None or v == fixed[j] for j, v in enumerate(row[1:-1], 1))
            for other, row in enumerate(rows)
        ):
            continue
        for j, w in enumerate(ordered, 1):
            if rows[i][j] != fixed[j]:
                key = f"{i}:{j}"
                evidence[key] = {"bbox": list(w.bounds), "original": rows[i][j]}
                if j in ann and ann[j].startswith("("):
                    notes[key] = ann[j]
        rows[i] = fixed
    if not evidence:
        return table, {}
    return replace(
        table,
        cells=rows,
        number_notes=notes,
        original_text=table.original_text or table.text,
        text="\n".join(" | ".join(row) for row in rows),
    ), evidence
