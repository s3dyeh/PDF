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


def _sector_map(native: pymupdf.Page, page: Page, previous: Page) -> Image | None:
    """Join printed two-color hospital callouts to the preceding governorate table."""
    legends = [
        t
        for t in page.tables
        if len(t.cells) == 4
        and all(len(row) == 1 for row in t.cells)
        and {search_key(t.cells[j][0]) for j in (1, 3)} == frozenset(VOCABULARY["sector_labels"])
    ]
    if len(legends) != 1 or len(previous.tables) != 1 or previous.page_idx + 1 != page.page_idx:
        return None
    legend = legends[0]
    table = previous.tables[0]
    if not legend.bbox or table.requires_review:
        return None
    titles = [
        b.text
        for b in page.blocks
        if b.kind == "text"
        and VOCABULARY["hospitals"] in b.text.casefold()
        and VOCABULARY["governorate"] in b.text.casefold()
    ]
    years = [b.text.strip() for b in page.blocks if b.kind == "text" and re.fullmatch(YEAR_PATTERN, b.text.strip())]
    if (
        len(titles) != 1
        or len(years) != 1
        or not any(
            years[0] in b.text.splitlines() and VOCABULARY["hospitals"] in b.text.casefold() for b in previous.blocks
        )
    ):
        return None
    key = {}
    x, y, right, bottom = legend.bbox
    for i in range(2):
        sector = legend.cells[i * 2 + 1][0]
        box = Rect(x, y + i * (bottom - y) / 2, right, y + (i + 1) * (bottom - y) / 2)
        color = _ink(native, box)
        columns = [
            j
            for j, path in enumerate(table.column_header_paths)
            if len(path) >= 3
            and VOCABULARY["hospitals"] in path[1].casefold()
            and VOCABULARY["units"] in path[-1].casefold()
            and search_key(legend.cells[2 * i][0]) in search_key(path[0])
        ]
        if color is None or color in key or len(columns) != 1:
            return None
        key[color] = {"label": sector, "arabic": legend.cells[i * 2][0], "column": columns[0], "bbox": list(box)}
    expected = table.cells[table.header_row_count :]
    if not expected or search_key(expected[-1][0]) != "total" or len(expected) < 4:
        return None
    labels = [t for t in page.tables if len(t.cells) == 2 and all(len(row) in (2, 3) for row in t.cells)]
    if (
        len(labels) != len(expected) - 1
        or any(len(row) < len(table.column_header_paths) for row in expected)
        or any(
            t not in labels
            and t != legend
            and not (len(t.cells) <= 2 and all(len(r) == 1 and not any(ch.isdecimal() for ch in r[0]) for r in t.cells))
            for t in page.tables
        )
        or any(im.role == "chart" for im in page.images)
    ):
        return None
    points = [
        (pymupdf.Point((x + xx) / 2, (y + yy) / 2) * native.rotation_matrix, v)
        for x, y, xx, yy, v, *_ in numeric_words(native)
        if v.isdecimal()
    ]
    records = []
    rows = [
        [
            VOCABULARY["region_heading_en"],
            *(v["arabic"] + " / " + v["label"] for v in key.values()),
            VOCABULARY["region_heading_ar"],
        ]
    ]
    matched = set()
    for t in labels:
        if not t.bbox:
            return None
        ar, en = t.cells[0][-1], t.cells[1][-1]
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
            band = Rect(x, y + i * (bottom - y) / 2, right, y + (i + 1) * (bottom - y) / 2)
            nums = [(pt, v) for pt, v in points if pt in band]
            if len(nums) != 1 or nums[0][1] != row[-2]:
                return None
            pt, value = nums[0]
            color = _ink(native, Rect(pt.x - _INK_SAMPLE_HALF_WIDTH, band.y0, pt.x + _INK_SAMPLE_HALF_WIDTH, band.y1))
            if (
                color not in key
                or color in observed
                or key[color]["column"] >= len(expected[j])
                or expected[j][key[color]["column"]] != value
            ):
                return None
            observed[color] = value
            records.append(
                dict(
                    locator=t.locator,
                    bbox=list(band),
                    color=list(color),
                    value=value,
                    source_row=j + table.header_row_count,
                    source_column=key[color]["column"],
                    region=en,
                    sector=key[color]["label"],
                )
            )
        rows.append([en, *(observed[c] for c in key), ar])
    for i, meta in enumerate(key.values(), 1):
        if str(sum(int(row[i]) for row in rows[1:])) != expected[-1][meta["column"]]:
            return None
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


def _price_panels(native: pymupdf.Page, first: Table, second: Table) -> tuple[Table, Table] | None:
    """Verify a shared year/weights axis against every printed number of both panels."""
    if (
        not first.bbox
        or not second.bbox
        or len(first.cells) < 5
        or len(second.cells) < 4
        or not all(len(row) == len(first.cells[0]) for row in first.cells)
        or len(first.cells[0]) < 6
        or not all(len(row) == 3 for row in second.cells)
        or VOCABULARY["weights"] not in first.cells[0][-1].casefold()
        or not all(VOCABULARY["price_index"] in title.casefold() for title in (first.cells[1][0], second.cells[0][0]))
        or not 0 <= second.bbox[1] - first.bbox[3] <= _MAX_PANEL_GAP
        or first.requires_review
        or second.requires_review
    ):
        return None
    years = [cell.split()[0] if cell else "" for cell in first.cells[0][1:-1]]
    if not all(re.fullmatch(YEAR_PATTERN, v) for v in years) or any(
        int(a) - int(b) != 1 for a, b in pairwise(years)
    ):
        return None
    words = [(Rect(w[:4]) * native.rotation_matrix, w[4]) for w in numeric_words(native)]
    head = [
        (b, v)
        for b, v in words
        if first.bbox[1] <= b.y0 < first.bbox[1] + _HEADER_BAND_HEIGHT and v in [*years, VOCABULARY["weights_heading"]]
    ]
    head.sort(key=lambda x: x[0].x0)
    if [v for _, v in head] != [*years, VOCABULARY["weights_heading"]]:
        return None
    centers = [(b.x0 + b.x1) / 2 for b, _ in head]
    if min(b - a for a, b in pairwise(centers)) < _MIN_COLUMN_GAP:
        return None
    headings = [
        first.cells[0][0],
        *years,
        VOCABULARY["weights_heading"],
        first.cells[0][-1].split(VOCABULARY["weights_heading"])[-1].strip(),
    ]
    if not headings[-1]:
        return None
    results = []
    for t, start in ((first, 2), (second, 1)):
        title = t.cells[start - 1]
        if any(title[1:-1]):
            return None
        rows = [headings.copy(), [title[0], *([""] * len(centers)), title[-1]]]
        slots = []
        for cx in centers:
            column = sorted(
                (b.y0, v)
                for b, v in words
                if t.bbox[1] < b.y0 < t.bbox[3] and abs((b.x0 + b.x1) / 2 - cx) < 9 and re.fullmatch(r"-?\d+\.\d+", v)
            )
            if len(column) != len(t.cells) - start:
                return None
            slots.append(column)
        for row, points in zip(t.cells[start:], zip(*slots, strict=True), strict=True):
            if max(y for y, _ in points) - min(y for y, _ in points) > 3:
                return None
            values = [v for _, v in points]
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


def _airport_panel(native: pymupdf.Page, t: Table) -> Table | None:
    """Confirm the detached first arrivals line and the full airport axis."""
    if not t.bbox or len(t.cells) < 6 or len(t.cells[0]) < 6 or t.requires_review:
        return None
    width = len(t.cells[0])
    if any(len(r) != width for r in t.cells) or VOCABULARY["domestic_flights"] not in t.cells[0][1].casefold():
        return None
    rows = [r.copy() for r in t.cells]
    header = rows[0][1].splitlines()
    if (
        len(header) != 4
        or not header[-1].startswith(VOCABULARY["total_prefix"])
        or rows[4][0].lower() != VOCABULARY["arrivals"]
        or any(rows[4][1:])
    ):
        return None
    names = header[-1].split()
    arabic = list(reversed(header[1].split()))
    if (
        len(names) != width - 2
        or len(arabic) != len(names) - 1
        or not rows[3][-1].endswith(VOCABULARY["arrivals_suffix_ar"])
    ):
        return None
    words = [
        (Rect(w[:4]) * native.rotation_matrix, w[4])
        for w in numeric_words(native)
        if _inside(Rect(t.bbox), Rect(w[:4]) * native.rotation_matrix)
    ]
    marks = sorted(((box.x0 + box.x1) / 2, box.y0, v) for box, v in words if v in names)
    if [s for _, _, s in marks] != names or max(y for _, y, _ in marks) - min(y for _, y, _ in marks) > 2:
        return None
    rows[0][1] = header[0]
    rows[1][1:-1] = [rows[1][1], *(a + "\n" + b for a, b in zip(arabic, names[1:], strict=True))]
    rows[3][-1], rows[4][-1] = rows[3][-1].rsplit("\n", 1)
    rows[4][1], rows[3][1] = rows[3][1], ""
    # Check every column independently. A missing or displaced value rejects the repair.
    numeric = [r for r in rows[4:] if r[1]]
    if not numeric or any(any(r[2:-1]) or len(r[1].split()) != len(marks) for r in numeric):
        return None
    cols = [
        sorted(
            (b.y0, v)
            for b, v in words
            if abs((b.x0 + b.x1) / 2 - x) < _COLUMN_CENTER_TOLERANCE and re.fullmatch(r"[\d,]+", v)
        )
        for x, _, _ in marks
    ]
    if any(len(col) != len(numeric) for col in cols):
        return None
    for row, band in zip(numeric, zip(*cols, strict=True), strict=True):
        vals = [s for _, s in band]
        if vals != row[1].split() or max(y for y, _ in band) - min(y for y, _ in band) > 2:
            return None
        row[1:-1] = vals
    if not any(v == VOCABULARY["arrivals_heading"] and abs(b.y0 - cols[0][0][0]) < 2 for b, v in words):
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
        or len(table.cells) < 4
        or len(table.cells[0]) < 5
        or native.rotation
    ):
        return None
    header, *body = table.cells
    match = re.fullmatch(VOCABULARY["item_year_pattern"], header[0].strip(), re.I)
    if not match or any(len(row) != len(header) for row in body):
        return None
    name, year = match.groups()
    if any(v.strip() != str(int(year) - i) for i, v in enumerate(header[1:-1], 1)):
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
        or max(abs(y - v) for v in (base, y2, y3)) > 2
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
    if not (3 <= len(indices) == len(target) == len(adjacent)):
        return None
    if any(b - a <= 4 for (a, _), (b, _) in pairwise(adjacent)):
        return None
    rows = [[name, year, *header[1:]], *[[row[0], "", *row[1:]] for row in body]]
    for i, (a, value), (b, expected) in zip(indices, target, adjacent, strict=True):
        if abs(a - b) > 2 or body[i][1].strip() != expected:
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
        if fixed := _restore_year(native, t) or _airport_panel(native, t):
            page.blocks[page.blocks.index(t)] = fixed
    if len(page.tables) == 2 and (panels := _price_panels(native, *page.tables)):
        fixed = {t.locator: t for t in panels}
        page.blocks[:] = [fixed.get(b.locator, b) for b in page.blocks]
    # Layout may group the map into one image. Require the callouts to overlap
    # that image before trying the same legend, source-cell and total checks.
    images = page.images
    combined = (
        len(images) == 1
        and images[0].bbox
        and sum(bool(t.bbox and _inside(Rect(images[0].bbox), Rect(t.bbox))) for t in page.tables) >= 3
    )
    if (
        previous
        and len(page.tables) >= 4
        and (len(images) >= 3 or combined)
        and (mapped := _sector_map(native, page, previous))
    ):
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
        if not t.bbox or len(t.cells) != 2 or not all(len(row) == 2 for row in t.cells):
            continue
        printed = set(re.findall(r"\d+(?:\.\d+)?(?=%)", t.text))
        if len(printed) < 3:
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
