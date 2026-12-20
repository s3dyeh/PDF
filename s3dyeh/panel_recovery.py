"""Reconstruct fragmented statistical panels from header rules and printed glyphs."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import pairwise
from statistics import median

import pymupdf

from .cell_assignment import assign_cells
from .defaults import PERCENT
from .pdf import Block, Page, Table, _crop
from .printed_text import Ink, physical_lines
from .ruled_tables import Rule, _cells, _field, _header
from .statistical_checks import annual_percentages, literal_number, year
from .tables import _PositionedWord

# Extraction tolerances and evidence requirements.
_MIN_PANEL_STROKES = 3
_MIN_PANEL_HEADER_RULES = 2
_MAX_PANEL_HEADER_HEIGHT_EM = 15
_MIN_PANEL_AXES = 2
_MIN_PANEL_SIDE_RULES = 2
_MAX_SHORT_PANEL_HEADER_VALUES = 2
_MIN_RECOVERED_PANEL_RECORDS = 3
_MIN_DAMAGED_PANEL_ROW_COLUMNS = 3
_MIN_PANEL_ROW_YEAR_VALUES = 2
_MIN_PRESERVED_CHART_ROWS = 3
_MIN_PANEL_SEPARATORS = 3
_MIN_COLLAPSED_ROW_NUMBERS = 3
_MIN_PANEL_GRID_CUTS = 5
_MAX_NUMERIC_TOKEN_OVERLAP_POINTS = 0.1

_MAX_PANEL_STROKES = 6000
_MAX_OTHER_TEXT_CHARACTERS = 40000
_MIN_PANEL_INK_CONTRAST = 55
_MAX_RECOVERED_PANEL_RECORDS = 1000
_MAX_PANEL_RECOVERY_DIMENSION_POINTS = 3000
_MIN_PANEL_DRAWING_PATHS = 6
_MIN_PANEL_TEXT_BOXES = 12
_MAX_SEPARATOR_WIDTH_EM = 0.3
_MIN_SEPARATOR_HEIGHT_EM = 0.55
_MIN_PANEL_STRIPE_WIDTH_EM = 1.6
_MIN_PANEL_STRIPE_HEIGHT_EM = 0.65
_MAX_VISIBLE_FILL_COMPONENT = 0.96
_MIN_PANEL_FILL_OPACITY = 0.9
_MIN_PANEL_WIDTH_EM = 15
_MAX_ADJACENT_STRIPE_GAP_EM = 0.65
_STRIPE_BOTTOM_TOLERANCE_EM = 0.35
_STRIPE_TOP_TOLERANCE_EM = 0.4
_SEPARATOR_EDGE_TOLERANCE_EM = 0.6
_AXIS_RULE_MATCH_TOLERANCE_EM = 0.55
_HEADER_RULE_VERTICAL_TOLERANCE_EM = 0.35
_HEADER_RULE_CENTER_TOLERANCE_EM = 0.3
_MIN_HEADER_CUT_SPACING_EM = 0.55
_PANEL_GLYPH_MARGIN_EM = 0.15
_GLYPH_BASELINE_CENTER_OFFSET_EM = 0.3
_GLYPH_OVERLAP_TOLERANCE_POINTS = 0.3
_NUMERIC_BASELINE_TOLERANCE_POINTS = 0.2
_NUMERIC_TOKEN_MAX_GAP_POINTS = 0.15
_CONTRAST_SAMPLE_TOP_EM = 0.5
_CONTRAST_SAMPLE_BOTTOM_EM = 0.35
_CONTRAST_SAMPLE_RADIUS_EM = 0.6
_MIN_NUMERIC_RECORD_PITCH_EM = 0.8
_CELL_INK_TOP_EM = 0.62
_CELL_INK_BOTTOM_EM = 0.49
_MIN_NUMERIC_ANCHOR_PITCH_EM = 0.45
_UNIT_BODY_TOP_MARGIN_EM = 0.75
_MIN_NONEMPTY_PANEL_SLOT_RATIO = 0.52
_OBSCURED_VALUE_POSITION_TOLERANCE_EM = 0.3
_MAX_PANEL_INTERSECTION_RATIO = 0.1
_MIN_TABLE_REPLACEMENT_OVERLAP = 0.02
_MAX_UNCONDITIONAL_TABLE_REPLACEMENT_OVERLAP = 0.90
_MAX_TABLE_REPLACEMENT_OVERLAP_WITHOUT_NOTES = 0.92


Rect = pymupdf.Rect
Matrix = pymupdf.Matrix
_MARK = re.compile(r"[-–—ـ_]+")
_LIMIT = 64
_NOTE = re.compile(r"(?<=\d)⁽[⁰¹²³⁴⁵⁶⁷⁸⁹]+⁾$")


@dataclass
class Panel:
    box: Rect
    bottom: float  # bottom of the header
    cuts: list[Rule]


def _frames(page: pymupdf.Page, matrix: Matrix, em: float) -> list[Panel]:
    """A header has vertical rules ending at its foot. The body supplies outer stub boundaries."""
    strokes = page.get_cdrawings()
    if not _MIN_PANEL_STROKES <= len(strokes) <= _MAX_PANEL_STROKES:
        return []
    bands = defaultdict(list)
    dividers = []
    for d in strokes:
        r = Rect(d["rect"]) * matrix
        if r.width < em * _MAX_SEPARATOR_WIDTH_EM and r.height >= em * _MIN_SEPARATOR_HEIGHT_EM:
            dividers.append(r)
        elif (
            r.width > em * _MIN_PANEL_STRIPE_WIDTH_EM
            and r.height >= em * _MIN_PANEL_STRIPE_HEIGHT_EM
            and d.get("fill")
            and min(d["fill"]) < _MAX_VISIBLE_FILL_COMPONENT
            and d.get("fill_opacity", 1) > _MIN_PANEL_FILL_OPACITY
        ):
            bands[round(r.y0), round(r.y1)].append(r)
    stripes = []
    for (top, end), row in sorted(bands.items()):
        row.sort(key=lambda r: r.x0)
        if row[-1].x1 - row[0].x0 < em * _MIN_PANEL_WIDTH_EM or any(abs(a.x1 - b.x0) > _MAX_ADJACENT_STRIPE_GAP_EM * em for a, b in pairwise(row)):
            continue
        stripe = Rect(row[0].x0, top, row[-1].x1, end)
        borders = [Rule((a.x1 + b.x0) / 2, top, end) for a, b in pairwise(row)]
        rules = [
            Rule((r.x0 + r.x1) / 2, r.y0, r.y1)
            for r in dividers
            if abs(r.y1 - end) < em * _STRIPE_BOTTOM_TOLERANCE_EM and top - em * _STRIPE_TOP_TOLERANCE_EM <= r.y0 and stripe.x0 + em < r.x0 < stripe.x1 - em
        ]
        stripes.append((stripe, borders, rules))
    result = []
    for i, (head, borders, rules) in enumerate(stripes):
        if len(rules) < _MIN_PANEL_HEADER_RULES or head.height > em * _MAX_PANEL_HEADER_HEIGHT_EM:
            continue
        end = head.y1
        axes = list(borders)
        for band, side, separators in stripes[i + 1 :]:
            if band.y0 - end > em * 3 or band.y0 < end - 1:
                break
            if max(abs(band.x0 - head.x0), abs(band.x1 - head.x1)) > em:
                break
            if len(separators) >= _MIN_PANEL_SEPARATORS and any(all(abs(r.at - v.at) > em * _SEPARATOR_EDGE_TOLERANCE_EM for v in side) for r in separators):
                break
            if side and not axes:
                axes = [Rule(v.at, head.y0, head.y1) for v in side]
            elif len(axes) < _MIN_PANEL_AXES and len(side) >= _MIN_PANEL_SIDE_RULES:
                axes = [Rule(v.at, head.y0, head.y1) for v in side]
            end = band.y1
        if end - head.y1 < em * 3 or not axes:
            continue
        # Body fills can divide a merged parent into its leaves. Only a
        # printed rule above the split can extend that separator to the top.
        axes = [v for v in axes if not any(abs(v.at - r.at) < em * _AXIS_RULE_MATCH_TOLERANCE_EM for r in rules)]
        for i_rule, rule in enumerate(rules):
            if any(
                abs(r.y1 - rule.start) < em * _HEADER_RULE_VERTICAL_TOLERANCE_EM
                and abs((r.x0 + r.x1) / 2 - rule.at) < em * _HEADER_RULE_CENTER_TOLERANCE_EM
                and abs(r.y0 - head.y0) < em * _HEADER_RULE_VERTICAL_TOLERANCE_EM
                for r in dividers
            ):
                rules[i_rule] = Rule(rule.at, head.y0, head.y1)
        cuts = [Rule(head.x0, head.y0, head.y1)]
        for rule in sorted(axes + rules, key=lambda r: (r.at, r.start)):
            if rule.at - cuts[-1].at < em * _MIN_HEADER_CUT_SPACING_EM:
                if rule.start < cuts[-1].start:
                    cuts[-1] = rule
            else:
                cuts.append(rule)
        cuts.append(Rule(head.x1, head.y0, head.y1))
        if _MIN_PANEL_GRID_CUTS <= len(cuts) <= _LIMIT and all(b.at - a.at > em for a, b in pairwise(cuts)):
            result.append(Panel(Rect(head.x0, head.y0, head.x1, end), head.y1, cuts))
    return result


def _window(panel: Panel, lines: list[list[Ink]], em: float) -> tuple[list[list[Ink]], list[list[Ink]]]:
    head, body = [], []
    for line in lines:
        glyphs = [g for g in line if panel.box.x0 - em * _PANEL_GLYPH_MARGIN_EM <= g.x <= panel.box.x1 + em * _PANEL_GLYPH_MARGIN_EM]
        if not glyphs:
            continue
        y = median(g.y - g.size * _GLYPH_BASELINE_CENTER_OFFSET_EM for g in glyphs)
        if panel.box.y0 <= y <= panel.bottom:
            head.append(glyphs)
        elif panel.bottom < y <= panel.box.y1:
            body.append(glyphs)
    return head, body


def _headings(panel: Panel, head: list[list[Ink]], em: float) -> tuple | None:
    if not head:
        return None
    if len(head) <= _MAX_SHORT_PANEL_HEADER_VALUES:
        labels = ["".join(c) for c in zip(*(_cells(line, [r.at for r in panel.cuts]) for line in head), strict=True)]
        labels = [
            re.sub(
                r"^(?:\((\d)\))?(\d{4})(?:\((\d)\))?$",
                lambda m: (
                    m[2]
                    + (
                        "⁽" + (m[1] or m[3]).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")) + "⁾"
                        if m[1] or m[3]
                        else ""
                    )
                ),
                v,
            )
            for v in labels
        ]
        if annual_percentages([[v] for v in labels]):
            return [labels], [[v] for v in labels], []
    return _header(head, panel.cuts, em)


def _cross_read(page: pymupdf.Page, matrix: Matrix, *, flow: bool = False) -> list[_PositionedWord]:
    """Use a second PDF engine, on this page only. Keep its own token boundaries."""
    from io import BytesIO

    import pdfplumber

    transform = page.derotation_matrix * matrix
    with pymupdf.open() as subset:
        subset.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
        stream = BytesIO(subset.tobytes())
    with pdfplumber.open(stream) as document:
        other = document.pages[0]
        if len(other.chars) > _MAX_OTHER_TEXT_CHARACTERS:
            return []
        words = []
        for token in other.extract_words(x_tolerance=1, y_tolerance=2, use_text_flow=flow, return_chars=flow):
            value = token["text"].strip()
            if flow and (overlap := re.fullmatch(r"([A-Za-z]+)(\d+\.\d+)", value)):
                chars = token["chars"]
                index = len(overlap[1])
                if len(chars) == len(value) and chars[index]["x0"] < chars[index - 1]["x1"] - _GLYPH_OVERLAP_TOLERANCE_POINTS:
                    value = overlap[2]
                    token["x0"] = chars[index]["x0"]
            if flow and (note := re.fullmatch(r"(\(\d{1,2}\))(\d[\d,.]*)", value)):
                if len(token["chars"]) != len(value):
                    continue
                token["x0"] = token["chars"][len(note[1])]["x0"]
                value = note[2]
            if literal_number(_NOTE.sub("", value)) is None:
                continue
            rect = Rect(token["x0"], token["top"], token["x1"], token["bottom"]) * transform
            words.append(_PositionedWord((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2, value, tuple(rect)))
    # Some fonts split off a leading digit even with virtually no gap.
    # Join only touching tokens on the same baseline, never across a gutter.
    merged = []
    for w in words:
        if merged:
            last = merged[-1]
            a, b = Rect(last.bounds), Rect(w.bounds)
            if (
                abs(last.y - w.y) < _NUMERIC_BASELINE_TOLERANCE_POINTS
                and -_MAX_NUMERIC_TOKEN_OVERLAP_POINTS <= b.x0 - a.x1 <= _NUMERIC_TOKEN_MAX_GAP_POINTS
                and last.text.isdecimal()
                and "," in w.text
                and literal_number(last.text + w.text) is not None
            ):
                merged[-1] = _PositionedWord((a.x0 + b.x1) / 2, w.y, last.text + w.text, tuple(a | b))
                continue
        merged.append(w)
    return merged


def _visible(page: pymupdf.Page, box: Rect, transform: Matrix) -> pymupdf.Pixmap:
    return page.get_pixmap(matrix=Matrix(2, 2), clip=box * transform, colorspace=pymupdf.csGRAY)


def _contrast(pix: pymupdf.Pixmap, rect: Rect, minimum: int = 2) -> bool:
    """Reject hidden text in a uniform rendered cell, including covered zeros."""
    clip = (rect * Matrix(2, 2)).irect & pix.irect
    if clip.is_empty:
        return False
    data = pix.samples_mv
    for y in range(clip.y0, clip.y1):
        offset = (y - pix.y) * pix.stride + clip.x0 - pix.x
        scan = data[offset : offset + clip.width]
        if max(scan) - min(scan) >= _MIN_PANEL_INK_CONTRAST:
            minimum -= 1
            if minimum <= 0:
                return True
    return False


def _rows(
    panel: Panel, body: list[list[Ink]], em: float, first: int, transform: Matrix, pix: pymupdf.Pixmap
) -> tuple | None:
    """Find the lowest-cost segmentation of wrapped labels, then assign the printed runs."""
    from .cell_assignment import row_groups

    xs = [cut.at for cut in panel.cuts]
    records = []
    units = []
    obscured = []
    for line in body:
        fields = _cells(line, xs)
        y = median(g.y - _GLYPH_BASELINE_CENTER_OFFSET_EM * g.size for g in line)
        values = [_NOTE.sub("", v) for v in fields[first:-1]]
        bad = [v for v in values if v and literal_number(v) is None and not _MARK.fullmatch(v)]
        if bad:
            if records or any(literal_number(v) is not None for v in values):
                return None
            units.append(_field(line))
            continue
        if not any(v.strip() for v in fields):
            continue
        if not any(values) and not records and re.fullmatch(r"(?i)Mn\.?\s*R\.?\s*O\.?", fields[0]):
            units.append(_field(line))
            continue
        if not fields[-1] and (not first or not fields[0]) and sum(bool(v) for v in values) == 1:
            if all(not v or _MARK.fullmatch(v) for v in values):
                continue
            visible = [g for g in line if g.text.strip()]
            if visible:
                r = Rect(visible[0].left, y - _CONTRAST_SAMPLE_TOP_EM * em, visible[-1].right, y + _CONTRAST_SAMPLE_BOTTOM_EM * em)
                if not _contrast(pix, r * transform, max(3, round(_CONTRAST_SAMPLE_RADIUS_EM * em))):
                    obscured.append(((r.x0 + r.x1) / 2, y, _field(line)))
                    continue
        if (
            records
            and first
            and not any(values)
            and fields[0]
            and fields[-1]
            and y - records[-1][0] < em * _MIN_NUMERIC_RECORD_PITCH_EM
            and all(re.fullmatch(r"⁽[⁰¹²³⁴⁵⁶⁷⁸⁹]+⁾", records[-1][1][j]) for j in (0, -1))
        ):
            for j in (0, -1):
                records[-1][1][j] = fields[j] + records[-1][1][j]
            continue
        if (
            records
            and first
            and not any(values)
            and not any(records[-1][1][1:-1])
            and re.fullmatch(r"(?i)\(\s*Base Year\s+\d{4}\s*\)", fields[0])
        ):
            for col in (0, -1):
                records[-1][1][col] += " " + fields[col]
            continue
        records.append((y, fields, line))
    if not _MIN_RECOVERED_PANEL_RECORDS <= len(records) <= _MAX_RECOVERED_PANEL_RECORDS:
        return None
    if first:
        groups = row_groups([(y, f) for y, f, _ in records], em, [0] * len(records))
        if not groups:
            return None
    else:
        groups = [(i, i + 1) for i in range(len(records))]
    anchors, rows, runs = [], [], []
    notes = {}
    for start, end in groups:
        group = records[start:end]
        row = [" ".join(s for s in parts if s) for parts in zip(*(f for _, f, _ in group), strict=True)]
        # The RTL renderer may put a standalone marker on the wrong side
        # of its label. Only normalize when both stubs show a group marker.
        if first and (sub := re.fullmatch(r"(.+)\n([A-Z]\))", row[0])):
            other = re.fullmatch(r"([ء-ي])\s*\(\s*(.+)", row[-1])
            if other:
                row[0] = f"{sub[2]} {sub[1]}"
                row[-1] = f"{other[1]}) {other[2]}"
        if not row[-1] or (first and not row[0]):
            return None
        centers = []
        for y, fields, line in group:
            for j in range(first, len(row) - 1):
                if not fields[j]:
                    continue
                if note := _NOTE.search(fields[j]):
                    notes[len(rows), j] = note[0]
                    fields[j] = row[j] = fields[j][: note.start()]
                chars = [g for g in line if xs[j] <= g.x < xs[j + 1] and g.text.strip()]
                if not chars:
                    return None
                a, b = min(g.left for g in chars), max(g.right for g in chars)
                centers.append(y)
                rect = (a, y - em * _CELL_INK_TOP_EM, b, y + em * _CELL_INK_BOTTOM_EM)
                runs.append(_PositionedWord((a + b) / 2, y, fields[j], rect))
        anchors.append(median(centers) if centers else median(y for y, _, _ in group))
        rows.append(row)
    if any(b - a < em * _MIN_NUMERIC_ANCHOR_PITCH_EM for a, b in pairwise(anchors)):
        return None
    # A base year in a detached unit strip is outside the first data row.
    top = max(panel.bottom, anchors[0] - em * _UNIT_BODY_TOP_MARGIN_EM) if units else panel.bottom
    ys = [top, *((a + b) / 2 for a, b in pairwise(anchors)), panel.box.y1]
    # The assignment has binary token/slot variables. Each token must occur
    # exactly once, with capacity one per slot. Ties are not releasable.
    placed = assign_cells(runs, xs[first:-1], ys)
    if not placed:
        return None
    boxes = {}
    for word in runs:
        r = bisect_right(ys, word.y) - 1
        c = bisect_right(xs, word.x) - 1
        if placed.get((r, c - first)) != word.text or rows[r][c] != word.text:
            return None
        if literal_number(word.text) is None:
            continue
        rect = Rect(word.bounds) * transform
        if not _contrast(pix, rect):
            return None
        boxes[r, c] = [round(x, 3) for x in rect]
    if len(boxes) < max(6, len(rows) * (len(xs) - 2 - first) * _MIN_NONEMPTY_PANEL_SLOT_RATIO):
        return None
    return rows, boxes, units, ys, notes, obscured


def _agrees(
    rows: list[list[str]],
    boxes: dict,
    words: list[_PositionedWord],
    xs: list[float],
    ys: list[float],
    first: int,
    notes: dict,
    obscured: list,
    em: float,
) -> bool:
    witnessed = set()
    for w in words:
        if any(abs(w.x - x) < em * _OBSCURED_VALUE_POSITION_TOLERANCE_EM and abs(w.y - y) < em * _OBSCURED_VALUE_POSITION_TOLERANCE_EM and w.text == v for x, y, v in obscured):
            continue
        r = bisect_right(ys, w.y) - 1
        c = bisect_right(xs, w.x) - 1
        if not (first <= c < len(xs) - 2 and 0 <= r < len(rows)):
            continue
        if (r, c) not in boxes:
            return False
        note = notes.get((r, c), "")
        if note and not w.text.endswith(note):
            return False
        if (r, c) in witnessed or literal_number(w.text.removesuffix(note)) != literal_number(rows[r][c]):
            return False
        witnessed.add((r, c))
    return len(witnessed) == len(boxes)


def _build(
    native: pymupdf.Page, panel: Panel, lines: list[list[Ink]], matrix: Matrix, em: float, second: list[_PositionedWord]
) -> tuple | None:
    head, body = _window(panel, lines, em)
    heading = _headings(panel, head, em)
    if not heading:
        return None
    heads, paths, spans = heading
    transform = ~matrix * native.rotation_matrix
    if max(panel.box.width, panel.box.height) > _MAX_PANEL_RECOVERY_DIMENSION_POINTS or len(paths) != len(panel.cuts) - 1:
        return None
    pix = _visible(native, panel.box, transform)
    first = (
        0
        if re.search(r"\bage\s+groups?\b|فئات السن", " ".join(paths[-1]), re.I)
        and not (re.search(r"\bage\s+groups?\b", " ".join(paths[0]), re.I))
        else 1
    )
    grid = _rows(panel, body, em, first, transform, pix)
    if not grid:
        return None
    rows, boxes, units, ys, notes, obscured = grid
    if not _agrees(rows, boxes, second, [r.at for r in panel.cuts], ys, first, notes, obscured, em):
        return None
    return heads, paths, spans, rows, boxes, units, first, notes, obscured


def _trim_margin(table: Table) -> Table:
    """Discard a vacant leading gutter only for a complete, labelled annual axis."""
    paths = table.column_header_paths
    if (
        len(paths) < _MIN_PANEL_DRAWING_PATHS
        or any(paths[0])
        or not paths[1]
        or not paths[-1]
        or not all(len(path) == 1 and year(path[0]) for path in paths[2:-1])
        or any(len(row) != len(paths) or row[0].strip() for row in table.cells)
        or any(c == 0 and w != 1 for _, c, _, w in table.cell_spans)
        or table.requires_review
        or table.cell_styles
        or table.number_notes
        or table.value_boxes
    ):
        return table
    rows = [row[1:] for row in table.cells]
    spans = [[r, c - 1, h, w] for r, c, h, w in table.cell_spans if c]
    return replace(
        table,
        cells=rows,
        cell_spans=spans,
        column_header_paths=paths[1:],
        original_text=table.original_text or table.text,
        text="\n".join(" | ".join(row) for row in rows),
    )


def _damaged(table: Table, status: str) -> bool:
    if status == "collapsed_columns" or (not table.cells and table.requires_review):
        return True
    if table.requires_review or not table.cells:
        return False
    row = table.cells[0]
    if len(row) < _MIN_DAMAGED_PANEL_ROW_COLUMNS:
        return False
    if (
        row[0].strip().endswith(("%", "٪"))
        and row.count("%") + row.count("٪") >= 1
        and sum(year(v) is not None for v in row) >= _MIN_PANEL_ROW_YEAR_VALUES
    ):
        return True
    if re.search(r"\bweights?\b", row[-1], re.I) and any(
        f and re.match(r"^\s*\d+\.\d+\s+\D", f[-1]) for f in table.cells[1:]
    ):
        return True
    if any(_NOTE.search(part) for r in table.cells[1:] for s in r[1:-1] if " " in s for part in s.split()):
        return True
    if len(table.cells) <= max(1, table.header_row_count):
        return any(sum(literal_number(v) is not None for v in s.split()) >= _MIN_COLLAPSED_ROW_NUMBERS for s in row) or (
            sum(year(v) is not None for v in row) >= _MIN_PANEL_ROW_YEAR_VALUES and any(not v for v in row)
        )
    return any(re.search(r"\bage groups?\b", s, re.I) for s in row) and not row[0].lower().startswith("age")


def _chart_rows_preserved(page: Page, table: Table, cells: list[list[str]]) -> bool:
    """Permit an anchor cited by a local chart only with unchanged source coordinates."""
    seen = False
    for image in page.images:
        if table.locator not in image.source_tables:
            continue
        found = False
        for series in image.chart_data.get("series", []):
            for ref in series.get("sources", []):
                if ref.get("locator") != table.locator:
                    continue
                n = ref.get("row")
                if not isinstance(n, int) or not 1 <= n <= min(len(cells), len(table.cells)):
                    return False
                for i in (0, n - 1):
                    old, new = table.cells[i], cells[i]
                    if len(old) < _MIN_PRESERVED_CHART_ROWS or len(new) < len(old) or old[:-1] != new[: len(old) - 1]:
                        return False
                found = True
        if not found:
            return False
        seen = True
    return seen


def _trailing_notes(table: Table) -> list[str]:
    notes = []
    for row in reversed(table.cells):
        if not row or any(row[1:]) or not re.match(r"^\d+\.\s+[A-Za-z]", row[0]):
            break
        notes.append(row[0])
    return notes[::-1]


def _recover(native: pymupdf.Page, page: Page, images: bool, cited: frozenset[str]) -> Page:
    checks = page.processing.get("table_completeness", {}).copy()
    blocks = page.blocks.copy()
    weak = set()
    for i, table in enumerate(blocks):
        if not isinstance(table, Table) or table.value_boxes or table.number_notes:
            continue
        if table.locator not in cited:
            blocks[i] = _trim_margin(table)
        if _damaged(table, checks.get(table.locator, {}).get("status", "")):
            weak.add(table.locator)
    removed = set()
    if weak:
        matrix, lines, _ = physical_lines(native)
        if not lines:
            return page
        em = median(g.size for line in lines for g in line)
        second = None
        frames = _frames(native, matrix, em) if em > 0 else []
        for panel in frames:
            if any(
                (panel.box & other.box).get_area() > _MAX_PANEL_INTERSECTION_RATIO * panel.box.get_area()
                for other in frames
                if panel is not other
            ):
                continue
            bounds = panel.box * ~matrix * native.rotation_matrix & native.rect
            entries = []
            for i, t in enumerate(blocks):
                if not isinstance(t, Table) or not t.bbox:
                    continue
                old = Rect(t.bbox)
                overlap = (old & bounds).get_area() / max(old.get_area(), 1)
                if overlap < _MIN_TABLE_REPLACEMENT_OVERLAP:
                    continue
                status = checks.get(t.locator, {}).get("status")
                if (
                    overlap < _MAX_UNCONDITIONAL_TABLE_REPLACEMENT_OVERLAP
                    or (overlap < _MAX_TABLE_REPLACEMENT_OVERLAP_WITHOUT_NOTES and not _trailing_notes(t))
                    or (entries and t.locator in cited)
                    or t.value_boxes
                    or t.number_notes
                    or (t.requires_review and t.cells and status != "collapsed_columns")
                    or status in {"conflict", "ruling_gap", "missing_band"}
                ):
                    break
                entries.append(i)
            else:
                if not any(blocks[i].locator in weak for i in entries):
                    continue
                if second is None:
                    second = _cross_read(native, matrix)
                if not second:
                    break
                candidate = _build(native, panel, lines, matrix, em, second)
                if not candidate:
                    continue
                heads, paths, spans, rows, boxes, units, first, notes, obscured = candidate
                if page.processing.get("route") == "damaged_text" and (
                    len(boxes) < _MIN_PANEL_TEXT_BOXES
                    or any("\ufffd" in s for row in heads + rows for s in row)
                    or any(not any(c.isalpha() for c in row[0]) for row in rows)
                ):
                    continue
                originals = [blocks[i] for i in entries]
                old_numbers = Counter(
                    literal_number(s)
                    for t in originals
                    for row in t.cells[t.header_row_count :]
                    for s in row[first:-1]
                    if literal_number(s) is not None
                )
                numbers = Counter(literal_number(rows[r][c]) for r, c in boxes)
                if old_numbers - numbers or len(boxes) <= old_numbers.total():
                    continue
                pairs = annual_percentages(paths)
                if pairs and any(
                    not 0 <= value <= PERCENT
                    for row in rows
                    for j in pairs
                    if (value := literal_number(row[j])) is not None
                ):
                    continue
                header = len(heads)
                cells = list(heads)
                if units:
                    unit = [""] * len(paths)
                    unit[first] = " ".join(units)
                    cells.append(unit)
                    spans.append([header, first, 1, len(paths) - first - 1])
                coords = {f"{len(cells) + r}:{c}": box for (r, c), box in boxes.items()}
                note_map = {f"{len(cells) + r}:{c}": note for (r, c), note in notes.items()}
                cells.extend(rows)
                anchor = originals[0]
                if anchor.locator in cited and not _chart_rows_preserved(page, anchor, cells):
                    continue
                blocks[entries[0]] = replace(
                    anchor,
                    cells=cells,
                    header_row_count=header,
                    column_header_paths=paths,
                    cell_spans=spans,
                    cell_styles={},
                    value_boxes=coords,
                    number_notes=note_map,
                    bbox=tuple(bounds),
                    original_text="\n\n".join(t.original_text or t.text for t in originals),
                    text="\n".join(" | ".join(row) for row in cells),
                    requires_review=False,
                    preview=_crop(native, bounds).tobytes("png") if images else b"",
                )
                for idx in entries[1:]:
                    fragment = blocks[idx]
                    if tail := _trailing_notes(fragment):
                        blocks[idx] = Block(
                            fragment.page_number, fragment.locator, fragment.bbox, "\n".join(tail), role="footnote"
                        )
                    else:
                        removed.add(idx)
                for t in originals:
                    checks.pop(t.locator, None)
                checks[anchor.locator] = {
                    "status": "recovered",
                    "method": "panel_consensus",
                    "label_column": len(paths) - 1,
                    "first_value_column": first,
                    "verified_values": len(coords),
                    "obscured_tokens": obscured,
                    "source_fragments": [t.locator for t in originals],
                }
    from .row_recovery import _candidates, repair_rows

    pending = {
        i: ids
        for i, t in enumerate(blocks)
        if isinstance(t, Table) and i not in removed and t.locator not in cited and (ids := _candidates(t))
    }
    if (
        pending
        and page.processing.get("route") != "damaged_text"
        and native.rotation == 0
        and max(native.rect.width, native.rect.height) <= _MAX_PANEL_RECOVERY_DIMENSION_POINTS
    ):
        matrix, lines, _ = physical_lines(native)
        if lines and matrix == Matrix(1, 1):
            em = median(g.size for line in lines for g in line)
            frames = _frames(native, matrix, em)
            other = _cross_read(native, matrix, flow=True)
            pix = _visible(native, native.rect, matrix)
            for i, ids in pending.items():
                anchor = blocks[i]
                updated, repairs = repair_rows(native, anchor, ids, lines, frames, em, other, pix)
                if repairs:
                    blocks[i] = updated
                    checks[anchor.locator] = {**checks.get(anchor.locator, {}), "verified_repairs": repairs}
    if all(a is b for a, b in zip(blocks, page.blocks, strict=True)):
        return page
    blocks = [b for i, b in enumerate(blocks) if i not in removed]
    return replace(
        page,
        blocks=blocks,
        text="\n\n".join(b.text for b in blocks if b.text),
        processing={**page.processing, "table_completeness": checks},
    )


def recover_panels(native: pymupdf.Page, page: Page, images: bool, *, cited: frozenset[str] = frozenset()) -> Page:
    """Leave the input and its review flags intact on insufficient source evidence."""
    if page.status == "ocr_extracted" or page.processing.get("route") in {"forced_ocr", "overlay"}:
        return page
    try:
        return _recover(native, page, images, cited)
    except (ValueError, RuntimeError, OverflowError, OSError, ImportError):
        return page
