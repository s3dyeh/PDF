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
        if not lines or g.baseline - lines[-1][0].baseline > em * 0.44:
            lines.append([])
        lines[-1].append(g)
    parts = []
    for line in lines:
        last = None
        for g in sorted(line, key=lambda g: g.x):
            if last is None or g.left - last > em * 0.18:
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
            {(r.y0, r.y1) for r in rules if abs(r.x0 - x) < 1.65 and box.y0 - 1.5 <= r.y0 and r.y1 <= box.y1 + 1.5}
        )

    left, right = edge(box.x0), edge(box.x1)
    if not 3 <= len(left) <= 500 or len(left) != len(right):
        return None
    if abs(left[0][0] - box.y0) > 1.6 or abs(left[-1][1] - box.y1) > (14 if trailing_note else 1.6):
        return None
    if any(max(abs(a - c), abs(b - d)) > 0.8 for (a, b), (c, d) in zip(left, right, strict=True)):
        return None
    if any(not -0.6 <= c - b <= 1.8 for (_, b), (c, _) in pairwise(left)):
        return None
    ys = [left[0][0], *((a[1] + b[0]) / 2 for a, b in pairwise(left)), left[-1][1]]
    dividers = []
    for a, b in left:
        cuts = sorted(
            {r.x0 for r in rules if abs(r.y0 - a) < 0.9 and abs(r.y1 - b) < 0.9 and box.x0 + 2 < r.x0 < box.x1 - 2}
        )
        dividers.append([box.x0, *cuts, box.x1])
    return ys, dividers


def _split_unruled(rows: list[list[Glyph]], xs: list[float], em: float) -> list[float]:
    """Split an unruled measurement lane only with repeated aligned runs and matching headers."""
    if len(xs) != 3 or len(rows) < 5:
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
    if k < 2 or any(len(r) != k for r in groups):
        return xs
    if not all(re.search("[A-Za-z]", _read(g, em)) for g in groups[0]):
        return xs
    cuts = []
    for j in range(1, k):
        end = max(r[j - 1][-1].right for r in groups)
        start = min(r[j][0].left for r in groups)
        if start - end < em * 0.5:
            return xs
        cuts.append((end + start) / 2)
    return [*xs[:2], *cuts, xs[-1]]


def _head(rows: list[list[Glyph]], cuts: list[list[float]], em: float) -> tuple | None:
    h = 1
    # A parent tier can be refined, never crossed, by a child divider.
    while h < min(4, len(rows) - 2) and len(cuts[h]) > len(cuts[h - 1]):
        if not all(any(abs(x - u) < 0.9 for u in cuts[h]) for x in cuts[h - 1]):
            break
        h += 1
    xs = cuts[h - 1]
    if h == 1:
        xs = _split_unruled(rows, xs, em)
        cuts[0] = xs
    width = len(xs) - 1
    if not 2 <= width <= 48 or any(b - a < em for a, b in pairwise(xs)):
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
        h == 2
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
        if len(page.chars) > 40000:
            return []
        for w in page.extract_words(x_tolerance=1.5, y_tolerance=2):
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
        return hits >= 2

    # An unvalued heading governs its following block, including its Total.
    for a in sorted(headings):
        b = min((j for j in headings if j > a), default=end)
        if a + 1 < b and x[a + 1] - x[a] > em * 0.7:
            b = next((j for j in range(a + 2, b) if x[j] < x[a + 1] - em * 0.55 and j in bold and not stops(j)), b)
        add(a, b)
    # Parallel bold labels delimit repeated groups of ordinary rows. A single
    # grand total at the top of an otherwise flat list is not a section.
    splits = []
    for a in sorted(bold - headings):
        if parents[a] or stops(a) or a + 1 == end or a + 1 in bold:
            continue
        b = min((j for j in bold | headings if j > a), default=end)
        if b - a >= 3 and max(abs(x[i] - x[a]) for i in range(a + 1, b)) < 0.55 * em:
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
    if len(totals) >= 2 and any(re.match(r"(?i)^of which\b", v) for v in names.values()):
        for a, b in pairwise(totals + [end]):
            if b - a >= 3:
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
        if x[a + 1] - x[a] < em * 0.4 or a + 1 in headings:
            continue
        b = next(
            (
                j
                for j in range(a + 2, end)
                if x[j] - x[a] < em * 0.37 or j in headings or (j in bold and x[j] < x[a + 1] - em * 0.65)
            ),
            end,
        )
        if b - a >= 3 or re.match(r"(?i)^of which\b", names[a + 1]):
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
        if len(amounts) < 2 or not all(
            a is not None and b is not None and c is not None and a == b + c for a, b, c in amounts
        ):
            continue
        boundary = next(
            (j for j in range(peer + 1, end) if j in bold and x[j] < x[peer] + em * 0.3 or j in headings), end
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
    em = median(max(2, g.baseline - g.y) for line in rows for g in line) * 3.3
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
    if width >= 3 and (
        re.fullmatch(r"(?:year|date|update|period)", paths[1][-1], re.I)
        or re.search(r"\b(?:code|number|no\.?)$", " ".join(paths[0]), re.I)
        and sum(any(g.text.isalpha() and xs[1] <= g.x < xs[2] for g in row) for row in rows[h:]) >= 2
    ):
        first = 2
    label = 1 if first == 2 and not re.fullmatch(r"(?:year|date|update|period)", paths[1][-1], re.I) else 0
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
        if len(cuts[i]) == 2 and _read(row, em).isprintable() and not any(g.text.isdigit() for g in row):
            chunks = [row] + [[] for _ in paths[1:]]
        values = [_read(chunk, em) for chunk in chunks]
        if not values[label]:
            return None
        stub = chunks[label]
        styles[i] = (min(g.left for g in stub), sum(g.bold for g in stub) > len(stub) * 0.5)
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
    if len(tokens) < 2 or len(tokens) != len(observed):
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
    if not boxes or len({k.split(":")[0] for k in boxes}) < 2:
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
    if box.y1 - ys[-1] > 1.6:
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
        or max(native.rect.width, native.rect.height) > 3000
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
            or t.header_row_count > 2
        ):
            continue
        try:
            if rules is None:
                strokes = native.get_cdrawings()
                if len(strokes) > 8000:
                    break
                rules = [r for s in strokes if (r := Rect(s["rect"])).width <= 1.5 and r.height >= 3]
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
                if not 1 <= len(chars) <= 40000:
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
