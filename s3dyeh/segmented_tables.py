"""Recover tables whose outer borders are drawn as pairs of per-row strokes."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from io import BytesIO
from itertools import pairwise
from statistics import median

import pymupdf

from .cell_assignment import assign_cells
from .panel_recovery import _contrast
from .pdf import Page, Table
from .statistical_checks import literal_number
from .tables import _PositionedWord

# Extraction tolerances and evidence requirements.
_MIN_SIDE_SEGMENTS = 3
_TWO_COLUMN_GRID_BOUNDARIES = 3
_MIN_UNRULED_VALUE_GROUP_SIZE = 2
_MIN_SEGMENTED_TABLE_COLUMNS = 2
_TWO_LEVEL_HEADER_ROWS = 2
_MIN_SECTION_CONFIRMATION_HITS = 2
_MIN_SECTION_TOTALS = 2
_MIN_SECTION_AMOUNT_COUNT = 2
_MIN_SECONDARY_LABEL_COLUMNS = 3
_MIN_SECONDARY_LABEL_BODY_ROWS = 2
_SECONDARY_LABEL_FIRST_VALUE_COLUMN = 2
_SINGLE_CELL_CUT_BOUNDARY_COUNT = 2
_MIN_PACKED_VALUE_TOKENS = 2
_MIN_POSITIONED_BODY_ROWS = 2
_MAX_SEGMENTED_RECOVERY_HEADER_ROWS = 2
_MIN_FLAT_HEADING_RUN = 3
_MIN_SEGMENTED_BODY_ROWS = 5

_MAX_LEFT_SEGMENTS = 500
_MAX_SEGMENTED_TABLE_COLUMNS = 48
_MAX_SEGMENTED_TEXT_CHARACTERS = 40000
_MAX_SEGMENTED_PAGE_DIMENSION_POINTS = 3000
_MAX_SEGMENTED_DRAWING_STROKES = 8000
_GLYPH_LINE_BASELINE_TOLERANCE_EM = 0.44
_GLYPH_WORD_GAP_EM = 0.18
_SEGMENT_RULE_X_TOLERANCE_POINTS = 1.65
_SEGMENT_RULE_Y_MARGIN_POINTS = 1.5
_SEGMENT_BOUNDARY_TOLERANCE_POINTS = 1.6
_TRAILING_NOTE_MARGIN_POINTS = 14
_SEGMENT_FLANK_AGREEMENT_POINTS = 0.8
_MAX_SEGMENT_RULE_OVERLAP_POINTS = 0.6
_MAX_SEGMENT_RULE_GAP_POINTS = 1.8
_SEGMENT_DIVIDER_ENDPOINT_TOLERANCE = 0.9
_MIN_SEGMENT_LABEL_GAP_EM = 0.5
_WORD_X_TOLERANCE_POINTS = 1.5
_WORD_Y_TOLERANCE_POINTS = 2
_HEADING_INDENT_MIN_EM = 0.7
_HEADING_CHILD_INDENT_EM = 0.55
_FLAT_HEADING_ALIGNMENT_EM = 0.55
_HEADING_MIN_CHILD_INDENT_EM = 0.4
_HEADING_SIBLING_ALIGNMENT_EM = 0.37
_BOLD_PEER_INDENT_EM = 0.65
_BOLD_SIBLING_INDENT_EM = 0.3
_BASELINE_HEIGHT_TO_EM_RATIO = 3.3
_MIN_BOLD_STUB_FRACTION = 0.5
_MAX_PRINTED_RULE_THICKNESS_POINTS = 1.5
_MIN_PRINTED_RULE_HEIGHT_POINTS = 3


Rect = pymupdf.Rect
Word = _PositionedWord
_MARK = re.compile(r"[-_.–—]+")
_BAD = re.compile(r"[+-]?\d+(?:\.\d+){2,}")
_METHOD = "paired_border_segments"


@dataclass(frozen=True)
class Glyph:
    x: float
    y: float
    left: float
    right: float
    baseline: float
    text: str
    bold: bool


def _glyphs(native: pymupdf.Page) -> list[Glyph]:
    result = []
    for block in native.get_text("rawdict", flags=0)["blocks"]:
        for line in block["lines"]:
            if tuple(line["dir"]) != (1, 0):
                continue
            for s in line["spans"]:
                for g in s["chars"]:
                    if not g["c"].strip():
                        continue
                    a, b, c, d = g["bbox"]
                    result.append(Glyph((a + c) / 2, (b + d) / 2, a, c, g["origin"][1], g["c"], bool(s["flags"] & 16)))
    return result


def _read(chars: list[Glyph], em: float) -> str:
    lines: list[list[Glyph]] = []
    for g in sorted(chars, key=lambda g: g.baseline):
        if not lines or g.baseline - lines[-1][0].baseline > em * _GLYPH_LINE_BASELINE_TOLERANCE_EM:
            lines.append([])
        lines[-1].append(g)
    parts = []
    for line in lines:
        last = None
        for g in sorted(line, key=lambda g: g.x):
            if last is None or g.left - last > em * _GLYPH_WORD_GAP_EM:
                parts.append("")
            parts[-1] += g.text
            last = g.right
    return " ".join(parts)


def _geometry(
    box: Rect, rules: list[Rect], trailing_note: bool = False
) -> tuple[list[float], list[list[float]]] | None:
    """Require the same consecutive cuts on both sides, including the bottom."""

    def edge(x: float) -> list[tuple[float, float]]:
        return sorted(
            {(r.y0, r.y1) for r in rules if abs(r.x0 - x) < _SEGMENT_RULE_X_TOLERANCE_POINTS and box.y0 - _SEGMENT_RULE_Y_MARGIN_POINTS <= r.y0 and r.y1 <= box.y1 + _SEGMENT_RULE_Y_MARGIN_POINTS}
        )

    left, right = edge(box.x0), edge(box.x1)
    if not _MIN_SIDE_SEGMENTS <= len(left) <= _MAX_LEFT_SEGMENTS or len(left) != len(right):
        return None
    if abs(left[0][0] - box.y0) > _SEGMENT_BOUNDARY_TOLERANCE_POINTS or abs(left[-1][1] - box.y1) > (_TRAILING_NOTE_MARGIN_POINTS if trailing_note else _SEGMENT_BOUNDARY_TOLERANCE_POINTS):
        return None
    if any(max(abs(a - c), abs(b - d)) > _SEGMENT_FLANK_AGREEMENT_POINTS for (a, b), (c, d) in zip(left, right, strict=True)):
        return None
    if any(not -_MAX_SEGMENT_RULE_OVERLAP_POINTS <= c - b <= _MAX_SEGMENT_RULE_GAP_POINTS for (_, b), (c, _) in pairwise(left)):
        return None
    ys = [left[0][0], *((a[1] + b[0]) / 2 for a, b in pairwise(left)), left[-1][1]]
    dividers = []
    for a, b in left:
        cuts = sorted(
            {r.x0 for r in rules if abs(r.y0 - a) < _SEGMENT_DIVIDER_ENDPOINT_TOLERANCE and abs(r.y1 - b) < _SEGMENT_DIVIDER_ENDPOINT_TOLERANCE and box.x0 + 2 < r.x0 < box.x1 - 2}
        )
        dividers.append([box.x0, *cuts, box.x1])
    return ys, dividers


def _split_unruled(rows: list[list[Glyph]], xs: list[float], em: float) -> list[float]:
    """Split an unruled measurement lane only with repeated aligned runs and matching headers."""
    if len(xs) != _TWO_COLUMN_GRID_BOUNDARIES or len(rows) < _MIN_SEGMENTED_BODY_ROWS:
        return xs
    groups = []
    for row in rows:
        runs: list[list[Glyph]] = []
        for g in sorted((v for v in row if v.x >= xs[1]), key=lambda g: g.x):
            if not runs or g.left - runs[-1][-1].right > em:
                runs.append([])
            runs[-1].append(g)
        groups.append(runs)
    k = len(groups[0])
    if k < _MIN_UNRULED_VALUE_GROUP_SIZE or any(len(r) != k for r in groups):
        return xs
    if not all(re.search("[A-Za-z]", _read(g, em)) for g in groups[0]):
        return xs
    cuts = []
    for j in range(1, k):
        end = max(r[j - 1][-1].right for r in groups)
        start = min(r[j][0].left for r in groups)
        if start - end < em * _MIN_SEGMENT_LABEL_GAP_EM:
            return xs
        cuts.append((end + start) / 2)
    return [*xs[:2], *cuts, xs[-1]]


def _head(rows: list[list[Glyph]], cuts: list[list[float]], em: float) -> tuple | None:
    h = 1
    # A parent tier can be refined, never crossed, by a child divider.
    while h < min(4, len(rows) - 2) and len(cuts[h]) > len(cuts[h - 1]):
        if not all(any(abs(x - u) < _SEGMENT_DIVIDER_ENDPOINT_TOLERANCE for u in cuts[h]) for x in cuts[h - 1]):
            break
        h += 1
    xs = cuts[h - 1]
    if h == 1:
        xs = _split_unruled(rows, xs, em)
        cuts[0] = xs
    width = len(xs) - 1
    if not _MIN_SEGMENTED_TABLE_COLUMNS <= width <= _MAX_SEGMENTED_TABLE_COLUMNS or any(b - a < em for a, b in pairwise(xs)):
        return None
    bands = defaultdict(list)
    for i in range(h):
        active = [min(range(width + 1), key=lambda j: abs(xs[j] - x)) for x in cuts[i]]
        for a, b in pairwise(active):
            bands[a, b].append(i)
    heads = [[""] * width for _ in range(h)]
    paths = [[] for _ in range(width)]
    spans = []
    for (a, b), levels in bands.items():
        chars = [g for i in levels for g in rows[i] if xs[a] <= g.x < xs[b]]
        label = _read(chars, em)
        heads[levels[0]][a] = label
        if len(levels) > 1 or b - a > 1:
            spans.append([levels[0], a, len(levels), b - a])
        if label:
            for c in range(a, b):
                paths[c].append(label)
    if not all(paths[1:]) or len({tuple(v) for v in paths[1:]}) != width - 1:
        return None
    # A common time caption above a row of period columns describes the
    # measures only, even when its upper stroke spans the label column too.
    if (
        h == _TWO_LEVEL_HEADER_ROWS
        and [0, 0, 1, width] in spans
        and re.fullmatch(r"years?|periods?", heads[0][0], re.I)
        and all(re.fullmatch(r"\d{4}(?:/\d{2,4})?", v) for v in heads[1][1:])
    ):
        heads[0][1], heads[0][0] = heads[0][0], ""
        spans.remove([0, 0, 1, width])
        spans.append([0, 1, 1, width - 1])
        paths[0] = paths[0][1:]
    return heads, paths, spans, xs


def _normal(s: str) -> str:
    raw = s.replace(" ", "").strip("*").replace("−", "-")
    if raw.endswith("-") and len(raw) > 1:
        raw = "-" + raw[:-1]
    if raw.startswith("%"):
        raw = raw[1:] + "%"
    return raw


def _words(native: pymupdf.Page) -> list[Word]:
    """Read independent word runs without using any proposed row or column boundaries."""
    import pdfplumber

    with pymupdf.open() as sub:
        sub.insert_pdf(native.parent, from_page=native.number, to_page=native.number)
        stream = BytesIO(sub.tobytes())
    words = []
    with pdfplumber.open(stream) as pdf:
        page = pdf.pages[0]
        if len(page.chars) > _MAX_SEGMENTED_TEXT_CHARACTERS:
            return []
        for w in page.extract_words(x_tolerance=_WORD_X_TOLERANCE_POINTS, y_tolerance=_WORD_Y_TOLERANCE_POINTS):
            value = _normal(w["text"])
            if literal_number(value) is None and not _BAD.fullmatch(value):
                continue
            a, b, c, d = w["x0"], w["top"], w["x1"], w["bottom"]
            words.append(Word((a + c) / 2, (b + d) / 2, value, (a, b, c, d)))
    return words


def _sections(cells: list[list[str]], h: int, label: int, first: int, styles: dict, em: float) -> dict[str, list[int]]:
    """Build source-backed spans for heading rows, nested indents and printed subtotals."""
    end = len(cells)
    names = {i: cells[i][label].strip() for i in styles}
    x = {i: styles[i][0] for i in styles}
    bold = {i for i in styles if styles[i][1]}
    headings = {i for i in styles if not any(cells[i][first:])}
    parents: dict[int, list[int]] = defaultdict(list)

    def add(a: int, b: int) -> None:
        for r in range(a + 1, b):
            if a not in parents[r]:
                parents[r].append(a)

    def stops(i: int) -> bool:
        return i in headings or bool(re.fullmatch(r"(?:Grand )?Total", names[i], re.I))

    def confirms(i: int, b: int) -> bool:
        # Never synthesize a missing cell from a sum. Require two independent
        # nonzero checks for a subtotal lacking its own structural divider.
        hits = 0
        for c in range(first, len(cells[i])):
            total = literal_number(cells[i][c])
            values = [literal_number(cells[j][c]) for j in range(i + 1, b)]
            if total is None or not total or None in values:
                continue
            if sum(v for v in values if v is not None) != total:
                return False
            hits += 1
        return hits >= _MIN_SECTION_CONFIRMATION_HITS

    # An unvalued heading governs its following block, including its Total.
    for a in sorted(headings):
        b = min((j for j in headings if j > a), default=end)
        if a + 1 < b and x[a + 1] - x[a] > em * _HEADING_INDENT_MIN_EM:
            b = next((j for j in range(a + 2, b) if x[j] < x[a + 1] - em * _HEADING_CHILD_INDENT_EM and j in bold and not stops(j)), b)
        add(a, b)
    # Parallel bold labels delimit repeated groups of ordinary rows. A single
    # grand total at the top of an otherwise flat list is not a section.
    splits = []
    for a in sorted(bold - headings):
        if parents[a] or stops(a) or a + 1 == end or a + 1 in bold:
            continue
        b = min((j for j in bold | headings if j > a), default=end)
        if b - a >= _MIN_FLAT_HEADING_RUN and max(abs(x[i] - x[a]) for i in range(a + 1, b)) < _FLAT_HEADING_ALIGNMENT_EM * em:
            splits.append((a, b))
    for a, b in splits:
        if (
            len(splits) > 1
            or names[a].endswith(":")
            or confirms(a, b)
            or all(names[a].casefold() in names[i].casefold() for i in range(a + 1, b))
        ):
            add(a, b)
    # Top-level totals can themselves precede bold investment subgroups.
    totals = [a for a in styles if re.match(r"(?i)^total\s+", names[a]) and a in bold]
    if len(totals) >= _MIN_SECTION_TOTALS and any(re.match(r"(?i)^of which\b", v) for v in names.values()):
        for a, b in pairwise(totals + [end]):
            if b - a >= _MIN_FLAT_HEADING_RUN:
                add(a, b)
    # Explicit "of which" runs belong to the immediately preceding item.
    for a in range(h + 1, end):
        if not re.match(r"(?i)^of which\b", names[a]):
            continue
        b = a - 1
        while b >= h and re.match(r"(?i)^of which\b", names[b]):
            b -= 1
        if b >= h:
            add(b, a + 1)
    # A combined group may explicitly list its children as (a+b+...).
    if label > 0:
        for i in bold:
            if match := re.search(r"\((\d+(?:\s*\+\s*\d+)+)\)", names[i]):
                codes = re.split(r"\s*\+\s*", match[1])
                if [row[0] for row in cells[i + 1 : i + 1 + len(codes)]] == codes:
                    add(i, i + 1 + len(codes))
    # Indentation is measured in glyph heights, allowing small differences
    # between regular and bold faces on the same level.
    for a in range(h, end - 1):
        if a in headings or parents[a] and any(j in headings for j in parents[a]):
            continue
        if a not in bold and a + 1 in bold:
            continue
        if x[a + 1] - x[a] < em * _HEADING_MIN_CHILD_INDENT_EM or a + 1 in headings:
            continue
        b = next(
            (
                j
                for j in range(a + 2, end)
                if x[j] - x[a] < em * _HEADING_SIBLING_ALIGNMENT_EM or j in headings or (j in bold and x[j] < x[a + 1] - em * _BOLD_PEER_INDENT_EM)
            ),
            end,
        )
        if b - a >= _MIN_FLAT_HEADING_RUN or re.match(r"(?i)^of which\b", names[a + 1]):
            add(a, b)
    # An internal subtotal can precede two or more component rows without
    # indentation. Do not bridge a title, a repeated value or a competing cut.
    for a in range(h + 1, end - 2):
        if parents[a] or parents[a + 1] or a in headings or stops(a):
            continue
        candidates = []
        for j in range(a + 1, min(a + 9, end)):
            if j in headings or parents[j]:
                break
            if j > a + 1 and confirms(a, j + 1):
                candidates.append(j + 1)
        if len(candidates) == 1:
            add(a, candidates[0])
    # A composite account can wrap across a change of indent. Require its
    # two named child accounts to balance in every period before restoring it.
    for i in sorted(bold):
        match = re.fullmatch(r"(.+?) and (.+?) (accounts?)\s*\(net\)\**", names[i], re.I)
        if not match or i + 1 not in bold:
            continue
        starts = [(term + " " + match[3]).casefold() for term in match.groups()[:2]]
        if not names[i + 1].casefold().startswith(starts[0]):
            continue
        peers = [j for j in bold if j > i + 1 and names[j].casefold().startswith(starts[1])]
        if len(peers) != 1:
            continue
        peer = peers[0]
        amounts = [[literal_number(cells[k][c]) for k in (i, i + 1, peer)] for c in range(first, len(cells[i]))]
        if len(amounts) < _MIN_SECTION_AMOUNT_COUNT or not all(
            a is not None and b is not None and c is not None and a == b + c for a, b, c in amounts
        ):
            continue
        boundary = next(
            (j for j in range(peer + 1, end) if j in bold and x[j] < x[peer] + em * _BOLD_SIBLING_INDENT_EM or j in headings), end
        )
        add(i, boundary)
        add(i + 1, peer)
    return {str(r): sorted(set(path)) for r, path in parents.items() if path}


def _recover(table: Table, geo: tuple, chars: list[Glyph], words: list[Word], pix: pymupdf.Pixmap) -> tuple | None:
    ys, cuts = geo
    box = Rect(table.bbox)
    rows = [[] for _ in cuts]
    for g in chars:
        i = bisect_right(ys, g.y) - 1
        if 0 <= i < len(rows) and box.x0 <= g.x < box.x1:
            rows[i].append(g)
    if not all(rows) or any(g.text == "\ufffd" for row in rows for g in row):
        return None
    em = median(max(2, g.baseline - g.y) for line in rows for g in line) * _BASELINE_HEIGHT_TO_EM_RATIO
    head = _head(rows, cuts, em)
    if not head:
        return None
    cells, paths, spans, xs = head
    h = len(cells)
    width = len(paths)
    if not any(re.search("[a-zA-Z]", g.text) for row in rows[h:] for g in row if g.x < xs[1]):
        # A numerical stub must be explicitly labelled (e.g. year or age range).
        if not paths[0] or not re.search(r"year|age|schooling|density|code|number", paths[0][0], re.I):
            return None
    if any(re.search("[ء-ي]", g.text) for row in rows for g in row):
        return None
    first = 1
    if width >= _MIN_SECONDARY_LABEL_COLUMNS and (
        re.fullmatch(r"(?:year|date|update|period)", paths[1][-1], re.I)
        or re.search(r"\b(?:code|number|no\.?)$", " ".join(paths[0]), re.I)
        and sum(any(g.text.isalpha() and xs[1] <= g.x < xs[2] for g in row) for row in rows[h:]) >= _MIN_SECONDARY_LABEL_BODY_ROWS
    ):
        first = 2
    label = 1 if first == _SECONDARY_LABEL_FIRST_VALUE_COLUMN and not re.fullmatch(r"(?:year|date|update|period)", paths[1][-1], re.I) else 0
    boxes = {}
    notes = {}
    styles = {}
    observed = {}
    printed = {}
    for i in range(h, len(rows)):
        row = rows[i]
        chunks = [[] for _ in paths]
        for g in row:
            chunks[bisect_right(xs, g.x) - 1].append(g)
        if len(cuts[i]) == _SINGLE_CELL_CUT_BOUNDARY_COUNT and _read(row, em).isprintable() and not any(g.text.isdigit() for g in row):
            chunks = [row] + [[] for _ in paths[1:]]
        values = [_read(chunk, em) for chunk in chunks]
        if not values[label]:
            return None
        stub = chunks[label]
        styles[i] = (min(g.left for g in stub), sum(g.bold for g in stub) > len(stub) * _MIN_BOLD_STUB_FRACTION)
        for c in range(first, width):
            raw = values[c]
            if not raw or _MARK.fullmatch(raw):
                continue
            v = _normal(raw)
            if _BAD.fullmatch(v):
                observed[i - h, c - first] = v
                continue
            if literal_number(v) is None or re.search(r"\d\s+\d", raw):
                return None
            observed[i - h, c - first] = v
            values[c] = v
            if v != raw:
                printed[f"{i}:{c}"] = raw
                if "*" in raw:
                    notes[f"{i}:{c}"] = "*" * raw.count("*")
        cells.append(values)
    # Exact binary assignment with capacity one per cell. Reject a conflict or
    # an ambiguous runner-up, including when two cells carry identical values.
    tokens = [w for w in words if xs[first] <= w.x < xs[-1] and ys[h] <= w.y < ys[-1]]
    if len(tokens) < _MIN_PACKED_VALUE_TOKENS or len(tokens) != len(observed):
        return None
    placed = assign_cells(tokens, xs[first:], ys[h:])
    if placed != observed:
        return None
    for w in tokens:
        r = bisect_right(ys, w.y) - 1
        c = bisect_right(xs, w.x) - 1
        key = f"{r}:{c}"
        if key in boxes or _normal(cells[r][c]) != w.text or not _contrast(pix, Rect(w.bounds)):
            return None
        if literal_number(w.text) is not None:
            boxes[key] = [round(v, 3) for v in w.bounds]
    if not boxes or len({k.split(":")[0] for k in boxes}) < _MIN_POSITIONED_BODY_ROWS:
        return None
    # A verified row must retain each old standalone measurement, even if
    # the old table contained other packed cells in the same column.
    previous = table.cells[table.header_row_count :]
    if previous and [s.strip() for s in previous[0][first:]] == [path[-1] for path in paths[first:]]:
        previous = previous[1:]
    old = Counter(literal_number(v) for row in previous for v in row[first:] if literal_number(v) is not None)
    # A displaced stub in a grid with spurious spacer columns can contain
    # numeric years. Require the same literal year in the rebuilt stub.
    if paths[0] and paths[0][-1].lower() == "year" and any(len(r) > width for r in previous):
        for row in cells[h:]:
            if (period := literal_number(row[0])) is not None and old[period]:
                old[period] -= 1
    new = Counter(literal_number(v) for row in cells[h:] for v in row[first:] if literal_number(v) is not None)
    if old - new:
        return None
    sections = _sections(cells, h, label, first, styles, em)
    if box.y1 - ys[-1] > _SEGMENT_BOUNDARY_TOLERANCE_POINTS:
        spans.append([len(cells), 0, 1, width])
        cells.append([" ".join(table.cells[-1]).strip()] + [""] * (width - 1))
    result = replace(
        table,
        cells=cells,
        column_header_paths=paths,
        header_row_count=h,
        cell_spans=spans,
        cell_styles={},
        text="\n".join(" | ".join(row) for row in cells),
        original_text=table.original_text or table.text,
        requires_review=False,
        value_boxes=boxes,
        number_notes=notes,
    )
    return result, dict(
        status="recovered",
        method=_METHOD,
        label_column=label,
        first_value_column=first,
        source_literals=printed,
        verified_values=len(boxes),
        row_edges=ys,
        column_edges=xs,
        sections=sections,
    )


def recover_segmented(native: pymupdf.Page, page: Page, cited: frozenset[str]) -> Page:
    if (
        native.rotation
        or page.status == "ocr_extracted"
        or max(native.rect.width, native.rect.height) > _MAX_SEGMENTED_PAGE_DIMENSION_POINTS
        or page.processing.get("route") in {"overlay", "forced_ocr", "damaged_text"}
    ):
        return page
    checks = page.processing.get("table_completeness", {}).copy()
    blocks = page.blocks.copy()
    changed = False
    rules = None
    cache = None
    for i, t in enumerate(blocks):
        if (
            not isinstance(t, Table)
            or not t.bbox
            or t.locator in cited
            or t.value_boxes
            or t.number_notes
            or not t.cells
        ):
            continue
        status = checks.get(t.locator, {}).get("status")
        if status not in ("collapsed_rows", "collapsed_columns", "numeric_coverage", "inconclusive"):
            continue
        if t.requires_review and status not in ("collapsed_rows", "collapsed_columns"):
            continue
        body = t.cells[t.header_row_count :]
        if not body or not (
            t.requires_review
            or any(not r or not r[0].strip() or any("\n" in v for v in r) for r in body)
            or any(not path for path in t.column_header_paths)
            or t.header_row_count > _MAX_SEGMENTED_RECOVERY_HEADER_ROWS
        ):
            continue
        try:
            if rules is None:
                strokes = native.get_cdrawings()
                if len(strokes) > _MAX_SEGMENTED_DRAWING_STROKES:
                    break
                rules = [r for s in strokes if (r := Rect(s["rect"])).width <= _MAX_PRINTED_RULE_THICKNESS_POINTS and r.height >= _MIN_PRINTED_RULE_HEIGHT_POINTS]
            tail = [v for v in t.cells[-1] if v.strip()]
            trailing_note = len(tail) == 1 and bool(re.match(r"^\*+\s*[a-zA-Z]", tail[0]))
            geo = _geometry(Rect(t.bbox), rules, trailing_note)
            if not geo:
                continue
            if (
                not t.requires_review
                and len(geo[0]) - 1 <= len(t.cells)
                and not any(not path for path in t.column_header_paths)
                and not any(not r[0].strip() for r in body if r)
            ):
                continue
            if cache is None:
                chars = _glyphs(native)
                if not 1 <= len(chars) <= _MAX_SEGMENTED_TEXT_CHARACTERS:
                    break
                words = _words(native)
                pix = native.get_pixmap(matrix=pymupdf.Matrix(2, 2), colorspace=pymupdf.csGRAY)
                cache = chars, words, pix
            chars, words, pix = cache
            recovered = _recover(t, geo, chars, words, pix)
            if recovered:
                blocks[i], checks[t.locator] = recovered
                changed = True
        except (RuntimeError, ValueError, OSError, OverflowError, ImportError):
            continue
    if not changed:
        return page
    return replace(
        page,
        blocks=blocks,
        text="\n\n".join(b.text for b in blocks if b.text),
        processing={**page.processing, "table_completeness": checks},
    )
