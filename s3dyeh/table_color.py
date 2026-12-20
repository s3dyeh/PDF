"""Inspect source fill contrasts in the physical coordinates of a table."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re

import pymupdf

from .statistical_checks import literal_number


@dataclass(frozen=True)
class TableColorEvidence:
    body: pymupdf.Rect
    header_top: float | None
    left_stub: bool
    right_stub: bool


def page_fills(page):
    """Collect PDF vector fill rectangles, keeping each source RGB value."""
    fills = []
    for drawing in page.get_drawings():
        color = drawing.get("fill")
        if color is None or len(color) != 3:
            continue
        box = drawing["rect"] * page.rotation_matrix
        if box.width >= 4 and box.height >= 3:
            fills.append((box, tuple(color)))
    return fills


def different(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True)) >= 0.045


def merged_length(intervals):
    merged = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1] + 2:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return sum(hi - lo for lo, hi in merged)


def range_labels(words):
    lines = []
    for word in sorted(words, key=lambda w: w[3]):
        if not lines or word[3] - lines[-1][0][3] > 2.5:
            lines.append([])
        lines[-1].append(word)
    numbered = [line for line in lines if any(ch.isdecimal() for w in line for ch in w[1])]
    ranges = sum(
        bool(
            re.fullmatch(
                r"\s*(?:\d+\s*[-–—−]\s*\d+|\d+\s*\+)\s*", " ".join(w[1] for w in sorted(line, key=lambda w: w[2]))
            )
        )
        for line in numbered
    )
    return ranges >= 2 and ranges >= 0.5 * len(numbered)


def inspect_colors(fills, words, bounds):
    """Find the repeatedly numeric fill regions and contrasting header/stubs.

    The palette is discovered separately for each table. Colors qualify by
    their geometric occupancy and source numeric/text content, regardless of
    their hue or which one is lighter. A flat or ambiguous palette provides
    no evidence and leaves the usual structural extraction in control.
    """
    region = pymupdf.Rect(bounds)
    if region.is_empty:
        return None
    entries = []
    palette = defaultdict(list)
    for box, color in fills:
        clipped = box & region
        if clipped.get_area() < 0.8 * box.get_area():
            continue
        within = [w for w in words if clipped.x0 <= w[2] < clipped.x1 and clipped.y0 <= w[3] < clipped.y1]
        numbers = [w for w in within if literal_number(w[1]) is not None]
        letters = sum(any(c.isalpha() for c in w[1]) for w in within)
        if range_labels(within):
            letters = max(letters, len(numbers) + 1)
        entry = (clipped, color, numbers, letters)
        entries.append(entry)
        if numbers and len(numbers) >= 3 * letters:
            palette[tuple(round(c, 2) for c in color)].append(entry)
    supported = []
    for group in palette.values():
        nums = [w for _, _, numbers, _ in group for w in numbers]
        if len(nums) >= 4 and max(w[3] for w in nums) - min(w[3] for w in nums) >= max(10, 0.12 * region.height):
            baselines = []
            for y in sorted(w[3] for w in nums):
                if not baselines or y - baselines[-1] > 2.5:
                    baselines.append(y)
            supported.append((group, len(nums), len(baselines)))
    if not supported:
        return None
    most_numbers = max(n for _, n, _ in supported)
    most_rows = max(n for _, _, n in supported)
    data = [
        entry for group, n, rows in supported if n >= 0.12 * most_numbers or rows >= 0.25 * most_rows for entry in group
    ]
    # A separate, much narrower strip of printed numeric identifiers (such as
    # classification codes) is not the same physical region as the measures.
    # Do not merge across a wide label-only gap between color bands.
    x_groups = []
    for entry in sorted(data, key=lambda e: e[0].x0):
        box = entry[0]
        if x_groups and box.x0 <= max(e[0].x1 for e in x_groups[-1]) + max(3, 0.012 * region.width):
            x_groups[-1].append(entry)
        else:
            x_groups.append([entry])
    if len(x_groups) > 1:
        support = lambda group: sum(len(e[2]) for e in group)
        primary = max(x_groups, key=support)
        if support(primary) < 0.70 * support(data):
            return None
        data = primary
    body = pymupdf.Rect()
    for box, _, _, _ in data:
        body |= box
    colors = {color for _, color, _, _ in data}
    # Blank data strips (section labels) may have the same fill as subsequent
    # values. Include contiguous blank strips, but never an unrelated color.
    for box, color, numbers, letters in entries:
        if numbers or letters or not any(not different(color, c) for c in colors):
            continue
        if min(body.x1, box.x1) - max(body.x0, box.x0) < 0.7 * body.width:
            continue
        if box.y0 <= body.y1 + 3 and box.y1 >= body.y0 - 3:
            data.append((box, color, numbers, letters))
            body = pymupdf.Rect(body.x0, min(body.y0, box.y0), body.x1, max(body.y1, box.y1))
    # A separately colored subtotal can be the first true data row. Extend
    # only when independently printed numbers occupy the established data
    # strip and are not a sequence of year headings.
    for box, color, _, _ in entries:
        if abs(box.y1 - body.y0) > 2.5 or min(body.x1, box.x1) - max(body.x0, box.x0) < 0.7 * body.width:
            continue
        values = [
            v
            for w in words
            if body.x0 < w[2] < body.x1 and box.y0 < w[3] < box.y1 and (v := literal_number(w[1])) is not None
        ]
        if len(values) >= 2 and not all(v == int(v) and 1900 <= v <= 2100 for v in values):
            clipped = pymupdf.Rect(body.x0, box.y0, body.x1, box.y1)
            data.append((clipped, color, [], 0))
            body = pymupdf.Rect(body.x0, box.y0, body.x1, body.y1)
            break
    if body.width < max(25, 0.12 * region.width) or body.height < 0.4 * region.height:
        return None
    if merged_length((b.y0, b.y1) for b, _, _, _ in data) < 0.82 * body.height:
        return None
    numbers = [w for _, _, ns, _ in data for w in ns]
    # A single wide legend or decorative numeric strip is not a data grid.
    if max(w[2] for w in numbers) - min(w[2] for w in numbers) < max(10, 0.2 * body.width):
        return None
    colors = {color for _, color, _, _ in data}
    contrasting = [(b, c, n, a) for b, c, n, a in entries if all(different(c, d) for d in colors)]
    header = [
        b
        for b, c, n, a in contrasting
        if b.y1 <= body.y0 + 1.5
        and body.y0 - b.y1 <= max(30, 0.12 * region.height)
        and b.y0 >= region.y0 - 1
        and (b & pymupdf.Rect(body.x0, b.y0, body.x1, b.y1)).width > 0
    ]
    header_top = None
    if header and merged_length((max(b.x0, body.x0), min(b.x1, body.x1)) for b in header) >= 0.7 * body.width:
        header_top = min(b.y0 for b in header)
    left = (
        merged_length(
            (max(b.y0, body.y0), min(b.y1, body.y1))
            for b, c, n, a in contrasting
            if b.x1 <= body.x0 + 2 and b.y0 < body.y1 and b.y1 > body.y0 and a > len(n)
        )
        >= 0.25 * body.height
    )
    right = (
        merged_length(
            (max(b.y0, body.y0), min(b.y1, body.y1))
            for b, c, n, a in contrasting
            if b.x0 >= body.x1 - 2 and b.y0 < body.y1 and b.y1 > body.y0 and a > len(n)
        )
        >= 0.25 * body.height
    )
    if header_top is None and not (left or right):
        return None
    return TableColorEvidence(body, header_top, left, right)
