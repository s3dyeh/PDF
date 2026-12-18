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
from .pdf import Page, Table, _crop
from .printed_text import Ink, physical_lines
from .ruled_tables import Rule, _cells, _field, _header
from .statistical_checks import annual_percentages, literal_number, year
from .tables import _PositionedWord

Rect = pymupdf.Rect
Matrix = pymupdf.Matrix
_MARK = re.compile(r"[-–—ـ_]+")
_LIMIT = 64


@dataclass
class Panel:
    box: Rect
    bottom: float  # bottom of the header
    cuts: list[Rule]


def _frames(page: pymupdf.Page, matrix: Matrix, em: float) -> list[Panel]:
    """A header has vertical rules ending at its foot. The body supplies outer stub boundaries."""
    strokes = page.get_cdrawings()
    if not 3 <= len(strokes) <= 6000:
        return []
    bands = defaultdict(list)
    dividers = []
    for d in strokes:
        r = Rect(d["rect"]) * matrix
        if r.width < em * .3 and r.height >= em * .55:
            dividers.append(r)
        elif (r.width > em * 1.6 and r.height >= em * .65 and d.get("fill")
              and min(d["fill"]) < .96 and d.get("fill_opacity", 1) > .9):
            bands[round(r.y0), round(r.y1)].append(r)
    stripes = []
    for (top, end), row in sorted(bands.items()):
        row.sort(key=lambda r: r.x0)
        if row[-1].x1 - row[0].x0 < em * 15 or any(abs(a.x1 - b.x0) > .65 * em for a, b in pairwise(row)):
            continue
        stripe = Rect(row[0].x0, top, row[-1].x1, end)
        borders = [Rule((a.x1+b.x0)/2, top, end) for a, b in pairwise(row)]
        rules = [Rule((r.x0+r.x1)/2, r.y0, r.y1) for r in dividers
                 if abs(r.y1 - end) < em * .35 and top - em * .4 <= r.y0
                 and stripe.x0 + em < r.x0 < stripe.x1 - em]
        stripes.append((stripe, borders, rules))
    result = []
    for i, (head, borders, rules) in enumerate(stripes):
        if len(rules) < 2 or head.height > em * 15:
            continue
        end = head.y1
        axes = list(borders)
        for band, side, separators in stripes[i+1:]:
            if band.y0 - end > em * 3 or band.y0 < end - 1:
                break
            if max(abs(band.x0 - head.x0), abs(band.x1 - head.x1)) > em:
                break
            if len(separators) >= 3 and any(
                all(abs(r.at - v.at) > em * .6 for v in side) for r in separators
            ):
                break
            if side and not axes:
                axes = [Rule(v.at, head.y0, head.y1) for v in side]
            elif len(axes) < 2 and len(side) >= 2:
                axes = [Rule(v.at, head.y0, head.y1) for v in side]
            end = band.y1
        if end - head.y1 < em * 3 or not axes:
            continue
        cuts = [Rule(head.x0, head.y0, head.y1)]
        for rule in sorted(axes + rules, key=lambda r: (r.at, r.start)):
            if rule.at - cuts[-1].at < em * .55:
                if rule.start < cuts[-1].start:
                    cuts[-1] = rule
            else:
                cuts.append(rule)
        cuts.append(Rule(head.x1, head.y0, head.y1))
        if 5 <= len(cuts) <= _LIMIT and all(b.at - a.at > em for a, b in pairwise(cuts)):
            result.append(Panel(Rect(head.x0, head.y0, head.x1, end), head.y1, cuts))
    return result


def _window(panel: Panel, lines: list[list[Ink]], em: float) -> tuple[list[list[Ink]], list[list[Ink]]]:
    head, body = [], []
    for line in lines:
        glyphs = [g for g in line if panel.box.x0 - em * .15 <= g.x <= panel.box.x1 + em * .15]
        if not glyphs:
            continue
        y = median(g.y - g.size * .3 for g in glyphs)
        if panel.box.y0 <= y <= panel.bottom:
            head.append(glyphs)
        elif panel.bottom < y <= panel.box.y1:
            body.append(glyphs)
    return head, body


def _headings(panel: Panel, head: list[list[Ink]], em: float) -> tuple | None:
    if not head:
        return None
    if len(head) <= 2:
        labels = ["".join(c) for c in zip(*(_cells(line, [r.at for r in panel.cuts]) for line in head), strict=True)]
        labels = [re.sub(r"^(?:\((\d)\))?(\d{4})(?:\((\d)\))?$",
                         lambda m: m[2] + ("⁽" + (m[1] or m[3]).translate(str.maketrans("0123456789","⁰¹²³⁴⁵⁶⁷⁸⁹")) + "⁾"
                                           if m[1] or m[3] else ""), v) for v in labels]
        if annual_percentages([[v] for v in labels]):
            return [labels], [[v] for v in labels], []
    return _header(head, panel.cuts, em)


def _cross_read(page: pymupdf.Page, matrix: Matrix) -> list[_PositionedWord]:
    """Use a second PDF engine, on this page only. Keep its own token boundaries."""
    from io import BytesIO

    import pdfplumber

    transform = page.derotation_matrix * matrix
    with pymupdf.open() as subset:
        subset.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
        stream = BytesIO(subset.tobytes())
    with pdfplumber.open(stream) as document:
        other = document.pages[0]
        if len(other.chars) > 40000:
            return []
        words = []
        for token in other.extract_words(x_tolerance=1, y_tolerance=2):
            value = token["text"].strip()
            if literal_number(value) is None:
                continue
            rect = Rect(token["x0"], token["top"], token["x1"], token["bottom"]) * transform
            words.append(_PositionedWord((rect.x0+rect.x1)/2, (rect.y0+rect.y1)/2, value, tuple(rect)))
        return words


def _visible(page: pymupdf.Page, box: Rect, transform: Matrix) -> pymupdf.Pixmap:
    return page.get_pixmap(matrix=Matrix(2, 2), clip=box * transform, colorspace=pymupdf.csGRAY)


def _contrast(pix: pymupdf.Pixmap, rect: Rect) -> bool:
    """Reject hidden text in a uniform rendered cell, including covered zeros."""
    clip = (rect * Matrix(2, 2)).irect & pix.irect
    if clip.is_empty:
        return False
    data = pix.samples_mv
    for y in range(clip.y0, clip.y1):
        offset = (y - pix.y) * pix.stride + clip.x0 - pix.x
        scan = data[offset:offset + clip.width]
        if max(scan) - min(scan) >= 55:
            return True
    return False


def _rows(panel: Panel, body: list[list[Ink]], em: float, first: int, transform: Matrix,
          pix: pymupdf.Pixmap) -> tuple | None:
    """Find the lowest-cost segmentation of wrapped labels, then assign the printed runs."""
    from .cell_assignment import row_groups

    xs = [cut.at for cut in panel.cuts]
    records = []
    units = []
    for line in body:
        fields = _cells(line, xs)
        y = median(g.y - .3*g.size for g in line)
        values = fields[first:-1]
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
                r = Rect(visible[0].left, y - .5*em, visible[-1].right, y + .35*em)
                if not _contrast(pix, r * transform):
                    continue
        records.append((y, fields, line))
    if not 3 <= len(records) <= 1000:
        return None
    if first:
        groups = row_groups([(y, f) for y, f, _ in records], em, [0]*len(records))
        if not groups:
            return None
    else:
        groups = [(i, i + 1) for i in range(len(records))]
    anchors, rows, runs = [], [], []
    for start, end in groups:
        group = records[start:end]
        row = [" ".join(s for s in parts if s) for parts in zip(*(f for _, f, _ in group), strict=True)]
        if not row[-1] or (first and not row[0]):
            return None
        centers = []
        for y, fields, line in group:
            for j in range(first, len(row) - 1):
                if not fields[j]:
                    continue
                chars = [g for g in line if xs[j] <= g.x < xs[j+1] and g.text.strip()]
                if not chars:
                    return None
                a, b = min(g.left for g in chars), max(g.right for g in chars)
                centers.append(y)
                rect = (a, y - em*.62, b, y + em*.49)
                runs.append(_PositionedWord((a+b)/2, y, fields[j], rect))
        anchors.append(median(centers) if centers else median(y for y, _, _ in group))
        rows.append(row)
    if any(b-a < em*.45 for a,b in pairwise(anchors)):
        return None
    ys = [panel.bottom, *((a+b)/2 for a,b in pairwise(anchors)), panel.box.y1]
    # The assignment has binary token/slot variables. Each token must occur
    # exactly once, with capacity one per slot. Ties are not releasable.
    placed = assign_cells(runs, xs[first:-1], ys)
    if not placed:
        return None
    boxes = {}
    for word in runs:
        r = bisect_right(ys, word.y)-1
        c = bisect_right(xs, word.x)-1
        if placed.get((r, c-first)) != word.text or rows[r][c] != word.text:
            return None
        if literal_number(word.text) is None:
            continue
        rect = Rect(word.bounds) * transform
        if not _contrast(pix, rect):
            return None
        boxes[r, c] = [round(x, 3) for x in rect]
    if len(boxes) < max(6, len(rows)*(len(xs)-2-first)*.52):
        return None
    return rows, boxes, units, ys


def _agrees(rows: list[list[str]], boxes: dict, words: list[_PositionedWord], xs: list[float],
            ys: list[float], first: int) -> bool:
    witnessed = set()
    for w in words:
        r = bisect_right(ys, w.y) - 1
        c = bisect_right(xs, w.x) - 1
        if not (first <= c < len(xs)-2 and 0 <= r < len(rows)):
            continue
        if (r, c) not in boxes:
            # A number in an unassigned internal cell is a conflict, except
            # for a detached unit strip above the first measured row.
            if r == 0 and not any(rows[r][first:-1]):
                continue
            return False
        if (r,c) in witnessed or literal_number(w.text) != literal_number(rows[r][c]):
            return False
        witnessed.add((r,c))
    return len(witnessed) == len(boxes)


def _build(native: pymupdf.Page, panel: Panel, lines: list[list[Ink]], matrix: Matrix,
           em: float, second: list[_PositionedWord]) -> tuple | None:
    head, body = _window(panel, lines, em)
    heading = _headings(panel, head, em)
    if not heading:
        return None
    heads, paths, spans = heading
    transform = ~matrix * native.rotation_matrix
    pix = _visible(native, panel.box, transform)
    first = 0 if re.search(r"\bage\s+groups?\b|فئات السن", " ".join(paths[-1]), re.I) and not (
        re.search(r"\bage\s+groups?\b", " ".join(paths[0]), re.I)
    ) else 1
    grid = _rows(panel, body, em, first, transform, pix)
    if not grid:
        return None
    rows, boxes, units, ys = grid
    if not _agrees(rows, boxes, second, [r.at for r in panel.cuts], ys, first):
        return None
    return heads, paths, spans, rows, boxes, units, first
