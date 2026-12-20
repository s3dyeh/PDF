"""Conservative checks that need both native PDF geometry and parsed evidence."""

from __future__ import annotations

import re
from dataclasses import replace
from itertools import pairwise

import pymupdf

from .book import search_key
from .ligatures import numeric_words
from .pdf import Image, Page, Table, _figure
from .resources import VOCABULARY, YEAR_PATTERN
from .statistical_checks import literal_number

# Extraction tolerances and evidence requirements.
_MAX_LEGEND_LABEL_TABLE_ROWS = 2
_SHARED_AXIS_SECOND_PANEL_COLUMNS = 3
_PACKED_BILINGUAL_HEADER_COLUMNS = 4
_MIN_PACKED_LABEL_LINES = 2
_MAX_PACKED_VALUE_BASELINE_SPREAD_POINTS = 2
_MAX_PACKED_LABEL_BASELINE_DELTA_POINTS = 2
_MIN_YEAR_RESTORE_ROW_MATCHES = 3
_MAX_YEAR_RESTORE_BASELINE_DELTA_POINTS = 2
_PIE_FRAME_ROWS = 2
_PIE_FRAME_COLUMNS = 2
_MAX_VISUAL_MARK_BASELINE_SPREAD_POINTS = 2
_MAX_VISUAL_MARK_BASELINE_DELTA_POINTS = 2
_MAX_VISUAL_VALUE_BASELINE_DELTA_POINTS = 3
_MIN_TABLES_IN_FIGURE = 3
_MIN_PAGE_FIGURES = 3
_MIN_PRINTED_VISUAL_VALUES = 3
_MIN_PAIRED_TABLE_ROWS = 4
_MIN_EXPECTED_TOTAL_ROWS = 4
_MIN_FIRST_VISUAL_TABLE_ROWS = 5
_MIN_SECOND_VISUAL_TABLE_ROWS = 4
_MIN_VISUAL_REPAIR_ROWS = 4
_MIN_VISUAL_REPAIR_COLUMNS = 5
_MIN_ADJACENT_VISUAL_GAP_POINTS = 4
_MIN_PAGE_VISUAL_TABLES = 4

_MIN_VISUAL_TABLE_COLUMNS = 6
_MAX_VISUAL_CENTER_DELTA_POINTS = 9
_MIN_VISUAL_GRID_DIMENSION = 6
_SHARED_AXIS_HEADER_PITCH_TOLERANCE = 0.55


_MIN_CONTAINMENT = 0.96
_MIN_DOMINANT_INK = 0.45
_MIN_INK_CHANNEL_SPREAD = 40
_INK_SAMPLE_HALF_WIDTH = 15
_MAX_PANEL_GAP = 20
_HEADER_BAND_HEIGHT = 18
_MIN_COLUMN_GAP = 12
_COLUMN_CENTER_TOLERANCE = 10
_YEAR_STEP_TOLERANCE = 0.15
_YEAR_COLUMN_TOLERANCE = 0.35

Rect = pymupdf.Rect


def _inside(box: Rect, other: Rect) -> bool:
    return other.get_area() > 0 and (box & other).get_area() >= _MIN_CONTAINMENT * other.get_area()


def _ink(native: pymupdf.Page, bounds: Rect) -> tuple | None:
    # Ignore cell borders and white text. Sample the interior background.
    inner = Rect(bounds.x0 + 1, bounds.y0 + 1, bounds.x1 - 1, bounds.y1 - 1)
    if inner.is_empty:
        return None
    pix = native.get_pixmap(clip=inner, colorspace=pymupdf.csRGB, alpha=False)
    if pix.width * pix.height == 0:
        return None
    fraction, rgb = pix.color_topusage()
    return tuple(rgb) if fraction >= _MIN_DOMINANT_INK and max(rgb) - min(rgb) > _MIN_INK_CHANNEL_SPREAD else None


def _legend_map(native: pymupdf.Page, page: Page, previous: Page, table: Table) -> Image | None:
    """Bind bilingual color callouts to a matching source table and its printed totals."""
    legends = [
        t
        for t in page.tables
        if len(t.cells) >= _MIN_PAIRED_TABLE_ROWS and len(t.cells) % 2 == 0
        and all(len(row) == 1 for row in t.cells)
        and all(row[0].strip() and literal_number(row[0]) is None for row in t.cells)
        and t.bbox
    ]
    if len(legends) != 1 or previous.page_idx + 1 != page.page_idx or table.requires_review:
        return None
    legend = legends[0]
    if not table.column_header_paths:
        return None
    count = len(legend.cells) // 2
    source_titles = [b.text for b in previous.blocks if b.kind == "text"]
    # Require an independently named common subject and a matching printed period.
    header_terms = set(re.findall(r"\w{3,}", search_key(" ".join(v for p in table.column_header_paths for v in p))))
    caption_terms = set(re.findall(r"\w{3,}", search_key(" ".join(source_titles))))
    subject = header_terms & caption_terms
    title_scores = [(len(subject.intersection(re.findall(r"\w{3,}", search_key(b.text)))), b.text)
                    for b in page.blocks if b.kind == "text"]
    best = max((score for score, _ in title_scores), default=0)
    titles = [text for score, text in title_scores if score == best and score]
    years = [b.text.strip() for b in page.blocks if b.kind == "text" and re.fullmatch(YEAR_PATTERN, b.text.strip())]
    if (
        len(titles) != 1
        or len(years) != 1
        or not any(years[0] in text.splitlines() for text in source_titles)
    ):
        return None
    key = {}
    x, y, right, bottom = legend.bbox
    for i in range(count):
        arabic, sector = (row[0] for row in legend.cells[2 * i : 2 * i + 2])
        box = Rect(x, y + i * (bottom - y) / count, right, y + (i + 1) * (bottom - y) / count)
        color = _ink(native, box)
        columns = [
            j
            for j, path in enumerate(table.column_header_paths)
            if 0 < j < len(table.column_header_paths) - 1
            and any(search_key(label) in search_key(part) for label in (arabic, sector) for part in path)
        ]
        if color is None or color in key or not columns:
            return None
        key[color] = {"label": sector, "arabic": arabic, "columns": columns, "bbox": list(box)}
    expected = table.cells[table.header_row_count :]
    if (not expected or search_key(expected[-1][0]) not in VOCABULARY["totals"] or len(expected) < _MIN_EXPECTED_TOTAL_ROWS
        or not table.column_header_paths[0] or not table.column_header_paths[-1]):
        return None
    labels = [t for t in page.tables if len(t.cells) == count and all(len(row) in (2, 3) for row in t.cells)]
    if (
        len(labels) != len(expected) - 1
        or any(len(row) < len(table.column_header_paths) for row in expected)
        or any(
            t not in labels
            and t != legend
            and not (len(t.cells) <= _MAX_LEGEND_LABEL_TABLE_ROWS and all(len(r) == 1 and not any(ch.isdecimal() for ch in r[0]) for r in t.cells))
            for t in page.tables
        )
        or any(im.role == "chart" for im in page.images)
    ):
        return None
    points = [
        (pymupdf.Point((x + xx) / 2, (y + yy) / 2) * native.rotation_matrix, v)
        for x, y, xx, yy, v, *_ in numeric_words(native)
        if literal_number(v) is not None
    ]
    records = []
    rows = [
        [
            table.column_header_paths[0][-1],
            *(v["arabic"] + " / " + v["label"] for v in key.values()),
            table.column_header_paths[-1][-1],
        ]
    ]
    matched = set()
    for t in labels:
        if not t.bbox:
            return None
        ar, en = t.cells[0][-1], t.cells[-1][-1]
        hits = [
            j
            for j, r in enumerate(expected[:-1])
            if search_key(r[0]) == search_key(en) and search_key(r[-1]) == search_key(ar)
        ]
        if len(hits) != 1 or hits[0] in matched:
            return None
        j = hits[0]
        matched.add(j)
        x, y, right, bottom = t.bbox
        observed = {}
        for i, row in enumerate(t.cells):
            band = Rect(x, y + i * (bottom - y) / count, right, y + (i + 1) * (bottom - y) / count)
            nums = [(pt, v) for pt, v in points if pt in band]
            if len(nums) != 1 or nums[0][1] != row[-2]:
                return None
            pt, value = nums[0]
            color = _ink(native, Rect(pt.x - _INK_SAMPLE_HALF_WIDTH, band.y0, pt.x + _INK_SAMPLE_HALF_WIDTH, band.y1))
            if color not in key or color in observed:
                return None
            candidates = key[color]["columns"]
            key[color]["columns"] = [c for c in candidates if expected[j][c] == value]
            if not key[color]["columns"]:
                return None
            observed[color] = value
            records.append(
                dict(
                    locator=t.locator,
                    bbox=list(band),
                    color=list(color),
                    value=value,
                    source_row=j + table.header_row_count,
                    region=en,
                    sector=key[color]["label"],
                )
            )
        rows.append([en, *(observed[c] for c in key), ar])
    for i, meta in enumerate(key.values(), 1):
        total = sum(literal_number(row[i]) for row in rows[1:])
        candidates = [c for c in meta.pop("columns") if literal_number(expected[-1][c]) == total]
        if len(candidates) != 1:
            return None
        meta["column"] = candidates[0]
    if len({v["column"] for v in key.values()}) != count:
        return None
    for record in records:
        record["source_column"] = key[tuple(record["color"])]["column"]
    bounds = Rect()
    for obj in [*page.tables, *page.images]:
        if obj.bbox:
            bounds |= Rect(obj.bbox)
    image = _figure(native, (bounds + (-3, -3, 3, 3)) & native.rect, 1)
    return replace(
        image,
        role="map",
        text=titles[0] + "\n" + years[0],
        source_tables=[table.locator],
        visual_rows=rows,
        chart_data=dict(
            kind="map",
            year=int(years[0]),
            method="legend_and_table",
            observations=records,
            legend=[dict(**v, color=list(c)) for c, v in key.items()],
            fragments=[dict(locator=t.locator, bbox=t.bbox, cells=t.cells) for t in page.tables],
        ),
    )


def _shared_axis_panels(native: pymupdf.Page, first: Table, second: Table) -> tuple[Table, Table] | None:
    """Recover adjacent panels that share a printed period and numeric column axis."""
    if (
        not first.bbox
        or not second.bbox
        or len(first.cells) < _MIN_FIRST_VISUAL_TABLE_ROWS
        or len(second.cells) < _MIN_SECOND_VISUAL_TABLE_ROWS
        or not all(len(row) == len(first.cells[0]) for row in first.cells)
        or len(first.cells[0]) < _MIN_VISUAL_TABLE_COLUMNS
        or not all(len(row) == _SHARED_AXIS_SECOND_PANEL_COLUMNS for row in second.cells)
        or not first.cells[1][0] or not second.cells[0][0]
        or not 0 <= second.bbox[1] - first.bbox[3] <= _MAX_PANEL_GAP
        or first.requires_review
        or second.requires_review
    ):
        return None
    years = [cell.split()[0] if cell else "" for cell in first.cells[0][1:-1]]
    if not all(re.fullmatch(YEAR_PATTERN, v) for v in years) or len(set(years)) != len(years):
        return None
    words = [(Rect(w[:4]) * native.rotation_matrix, w[4]) for w in numeric_words(native)]
    final_header = first.cells[0][-1]
    head = [
        (b, v)
        for b, v in words
        if first.bbox[1] <= b.y0 < first.bbox[1] + _HEADER_BAND_HEIGHT and v in years
    ]
    head.sort(key=lambda x: x[0].x0)
    if [v for _, v in head] != years:
        return None
    extra = [(b, v) for b, v in words if b.x0 > head[-1][0].x1
             and first.bbox[1] <= b.y0 < first.bbox[1] + _HEADER_BAND_HEIGHT and v.isalpha()
             and re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)\s+\S", final_header)]
    if not extra:
        return None
    # A multilingual header may expose several words from the same physical
    # column. Use the final printed component before the right-hand label,
    # provided all alternatives occupy one column on the shared axis.
    positions = [(b.x0 + b.x1) / 2 for b, _ in extra]
    pitch = min(b[0].x0 - a[0].x0 for a, b in pairwise(head))
    if max(positions) - min(positions) > pitch * _SHARED_AXIS_HEADER_PITCH_TOLERANCE:
        return None
    def header_end(value: str) -> int:
        matches = re.finditer(r"(?<!\w)" + re.escape(value) + r"(?!\w)\s+\S", final_header)
        return max(match.start() + len(value) for match in matches)

    selected = max(extra, key=lambda item: header_end(item[1]))
    head.append(selected)
    _, heading = selected
    centers = [(b.x0 + b.x1) / 2 for b, _ in head]
    if min(b - a for a, b in pairwise(centers)) < _MIN_COLUMN_GAP:
        return None
    headings = [
        first.cells[0][0],
        *years,
        heading,
        final_header[header_end(heading):].strip(),
    ]
    if not headings[-1]:
        return None
    results = []
    for t, start in ((first, 2), (second, 1)):
        title = t.cells[start - 1]
        if any(title[1:-1]):
            return None
        rows = [headings.copy(), [title[0], *([""] * len(centers)), title[-1]]]
        columns = [sorted((b.y0, v) for b, v in words if t.bbox[1] < b.y0 < t.bbox[3]
                   and abs((b.x0 + b.x1) / 2 - cx) < _MAX_VISUAL_CENTER_DELTA_POINTS and literal_number(v) is not None) for cx in centers]
        bands = []
        for y, value in columns[0]:
            matches = [[v for other_y, v in column if abs(other_y - y) <= _MAX_VISUAL_VALUE_BASELINE_DELTA_POINTS] for column in columns[1:]]
            if all(len(m) == 1 for m in matches):
                bands.append([value, *(m[0] for m in matches)])
        if len(bands) != len(t.cells) - start:
            return None
        for row, values in zip(t.cells[start:], bands, strict=True):
            raw = " ".join(row[1:]).split()
            if raw[: len(values)] != values or not raw[len(values) :]:
                return None
            rows.append([row[0], *values, " ".join(raw[len(values) :])])
        results.append(
            replace(
                t,
                cells=rows,
                header_row_count=1,
                column_header_paths=[[s] for s in headings],
                cell_spans=[],
                text="\n".join(" | ".join(row) for row in rows),
            )
        )
    return results[0], results[1]


def _packed_bilingual_panel(native: pymupdf.Page, t: Table) -> Table | None:
    """Expand collapsed bilingual headings and a displaced numeric row using aligned glyphs."""
    if not t.bbox or len(t.cells) < _MIN_VISUAL_GRID_DIMENSION or len(t.cells[0]) < _MIN_VISUAL_GRID_DIMENSION or t.requires_review:
        return None
    width = len(t.cells[0])
    if any(len(r) != width for r in t.cells) or any(t.cells[0][2:-1]):
        return None
    rows = [r.copy() for r in t.cells]
    header = rows[0][1].splitlines()
    if (
        len(header) != _PACKED_BILINGUAL_HEADER_COLUMNS
        or not rows[1][1]
    ):
        return None
    names = header[-1].split()
    arabic = list(reversed(header[1].split()))
    if (
        len(names) != width - 2
        or len(arabic) != len(names) - 1
        or names[0] not in rows[1][1].splitlines()
    ):
        return None
    words = [
        (Rect(w[:4]) * native.rotation_matrix, w[4])
        for w in numeric_words(native)
        if _inside(Rect(t.bbox), Rect(w[:4]) * native.rotation_matrix)
    ]
    marks = sorted(((box.x0 + box.x1) / 2, box.y0, v) for box, v in words if v in names)
    if [s for _, _, s in marks] != names or max(y for _, y, _ in marks) - min(y for _, y, _ in marks) > _MAX_VISUAL_MARK_BASELINE_SPREAD_POINTS:
        return None
    displaced = [i for i in range(2, len(rows) - 1) if rows[i][1]
                 and len(rows[i][1].split()) == len(marks) and not any(rows[i][2:-1])
                 and len(rows[i][-1].splitlines()) >= _MIN_PACKED_LABEL_LINES and rows[i + 1][0] and not any(rows[i + 1][1:])]
    if len(displaced) != 1:
        return None
    source = displaced[0]
    target = source + 1
    rows[0][1] = header[0]
    rows[1][1:-1] = [rows[1][1], *(a + "\n" + b for a, b in zip(arabic, names[1:], strict=True))]
    rows[source][-1], rows[target][-1] = rows[source][-1].rsplit("\n", 1)
    rows[target][1], rows[source][1] = rows[source][1], ""
    # Check every column independently. A missing or displaced value rejects the repair.
    numeric = [r for r in rows[target:] if r[1]]
    if not numeric or any(any(r[2:-1]) or len(r[1].split()) != len(marks) for r in numeric):
        return None
    cols = [
        sorted(
            (b.y0, v)
            for b, v in words
            if abs((b.x0 + b.x1) / 2 - x) < _COLUMN_CENTER_TOLERANCE and literal_number(v) is not None
        )
        for x, _, _ in marks
    ]
    if any(len(col) != len(numeric) for col in cols):
        return None
    for row, band in zip(numeric, zip(*cols, strict=True), strict=True):
        vals = [s for _, s in band]
        if vals != row[1].split() or max(y for y, _ in band) - min(y for y, _ in band) > _MAX_PACKED_VALUE_BASELINE_SPREAD_POINTS:
            return None
        row[1:-1] = vals
    first_y = cols[0][0][0]
    if not all(any(search_key(v) == search_key(label) and abs(b.y0 - first_y) < _MAX_PACKED_LABEL_BASELINE_DELTA_POINTS
                   for b, v in words) for label in (rows[target][0], rows[target][-1])):
        return None
    paths = [[v for v in (rows[0][0], rows[1][0]) if v], *[[header[0], name] for name in rows[1][1:-1]], [rows[0][-1]]]
    return replace(
        t,
        cells=rows,
        header_row_count=2,
        column_header_paths=paths,
        cell_spans=[[0, 1, 1, len(names)]],
        text="\n".join(" | ".join(r) for r in rows),
    )


def _restore_year(native: pymupdf.Page, table: Table) -> Table | None:
    """Recover a year swallowed by the item heading only from aligned PDF words."""
    if (
        not table.bbox
        or table.header_row_count != 1
        or table.cell_spans
        or table.requires_review
        or len(table.cells) < _MIN_VISUAL_REPAIR_ROWS
        or len(table.cells[0]) < _MIN_VISUAL_REPAIR_COLUMNS
        or native.rotation
    ):
        return None
    header, *body = table.cells
    match = re.fullmatch(r"(\S+)\s+(" + YEAR_PATTERN + r")", header[0].strip())
    if not match or any(len(row) != len(header) for row in body):
        return None
    name, year = match.groups()
    if not any(all(v.strip() == str(int(year) + direction * i) for i, v in enumerate(header[1:-1], 1)) for direction in (-1, 1)):
        return None
    words = [((x + x1) / 2, (y + y1) / 2, v) for x, y, x1, y1, v, *_ in numeric_words(native, clip=Rect(table.bbox))]
    marks = [[(x, y) for x, y, v in words if v == h] for h in (name, year, header[1], header[2])]
    if any(len(m) != 1 for m in marks):
        return None
    (left, base), (x, y), (ref, y2), (third, y3) = (m[0] for m in marks)
    step = ref - x
    if (
        not left < x < ref < third
        or abs(third - ref - step) > step * _YEAR_STEP_TOLERANCE
        or max(abs(y - v) for v in (base, y2, y3)) > _MAX_VISUAL_MARK_BASELINE_DELTA_POINTS
    ):
        return None

    def column(center: float) -> list[tuple[float, str]]:
        return sorted(
            (b, v)
            for a, b, v in words
            if abs(a - center) < step * _YEAR_COLUMN_TOLERANCE
            and b > y + 2
            and re.fullmatch(r"(?:[-–]|[\d,.]+(?:\(\d+\))?)", v)
        )

    target, adjacent = column(x), column(ref)
    indices = [i for i, row in enumerate(body) if row[1].strip()]
    if not (_MIN_YEAR_RESTORE_ROW_MATCHES <= len(indices) == len(target) == len(adjacent)):
        return None
    if any(b - a <= _MIN_ADJACENT_VISUAL_GAP_POINTS for (a, _), (b, _) in pairwise(adjacent)):
        return None
    rows = [[name, year, *header[1:]], *[[row[0], "", *row[1:]] for row in body]]
    for i, (a, value), (b, expected) in zip(indices, target, adjacent, strict=True):
        if abs(a - b) > _MAX_YEAR_RESTORE_BASELINE_DELTA_POINTS or body[i][1].strip() != expected:
            return None
        rows[i + 1][1] = value
    return replace(
        table,
        cells=rows,
        column_header_paths=[[v] for v in rows[0]],
        cell_styles={},
        text="\n".join(" | ".join(row) for row in rows),
    )


def verify_panels(native: pymupdf.Page, page: Page, previous: Page | None) -> None:
    for t in page.tables:
        if fixed := _restore_year(native, t) or _packed_bilingual_panel(native, t):
            page.blocks[page.blocks.index(t)] = fixed
    for first, second in pairwise(page.tables):
        if panels := _shared_axis_panels(native, first, second):
            fixed = {t.locator: t for t in panels}
            page.blocks[:] = [fixed.get(b.locator, b) for b in page.blocks]
    # Layout may group the map into one image. Require the callouts to overlap
    # that image before trying the same legend, source-cell and total checks.
    images = page.images
    combined = (
        len(images) == 1
        and images[0].bbox
        and sum(bool(t.bbox and _inside(Rect(images[0].bbox), Rect(t.bbox))) for t in page.tables) >= _MIN_TABLES_IN_FIGURE
    )
    if (
        previous
        and len(page.tables) >= _MIN_PAGE_VISUAL_TABLES
        and (len(images) >= _MIN_PAGE_FIGURES or combined)
    ):
        maps = [mapped for table in previous.tables if (mapped := _legend_map(native, page, previous, table))]
        if len(maps) != 1:
            return
        mapped = maps[0]
        box = Rect(mapped.bbox)
        keep = []
        for b in page.blocks:
            if isinstance(b, (Image, Table)):
                if mapped not in keep:
                    keep.append(mapped)
            elif not b.bbox or not _inside(box, Rect(b.bbox)):
                keep.append(b)
        page.blocks[:] = keep


def reconcile_pie_frames(page: Page) -> None:
    """Suppress a duplicate chart frame only if all its percentages belong to one verified pie."""
    for t in page.tables:
        if not t.bbox or len(t.cells) != _PIE_FRAME_ROWS or not all(len(row) == _PIE_FRAME_COLUMNS for row in t.cells):
            continue
        printed = set(re.findall(r"\d+(?:\.\d+)?(?=%)", t.text))
        if len(printed) < _MIN_PRINTED_VISUAL_VALUES:
            continue
        matches = [
            im
            for im in page.images
            if im.bbox
            and im.chart_data.get("kind") == "pie"
            and not im.requires_review
            and _inside(Rect(t.bbox), Rect(im.bbox))
            and set(row[1] for row in im.visual_rows[1:]) == printed
        ]
        if len(matches) != 1:
            continue
        chart = matches[0]
        title = t.cells[0][-1].splitlines()
        if not title or "%" in title[0]:
            continue
        caption = "\n".join(title[:3])
        chart.chart_data["frame"] = {"locator": t.locator, "bbox": t.bbox, "cells": t.cells}
        page.blocks[page.blocks.index(chart)] = replace(chart, text=chart.text or caption)
        page.blocks.remove(t)
