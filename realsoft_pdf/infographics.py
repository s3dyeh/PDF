"""Recover exact printed counts from paired bars with a visible two-year legend."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import pairwise

import pymupdf

from .digits import numeric_literal
from .ligatures import restore_arabic_blocks
from .resources import YEAR_PATTERN
from .tables import matches_reported_change

_COUNT = re.compile(r"(?:\d{1,3}(?:,\d{3}){1,4}|\d{1,15})")
_RATE = re.compile(r"\d{1,3}(?:\.\d{1,4})?")
_TEXT_FLAGS = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE


@dataclass(frozen=True)
class TextSpan:
    box: pymupdf.Rect
    text: str
    color: int


@dataclass(frozen=True)
class PrintedComparison:
    box: pymupdf.Rect
    label: str
    years: tuple[str, str]
    values: tuple[str, str]
    change: str


def _rgb(components: tuple[float, float, float]) -> int:
    red, green, blue = (round(value * 255) for value in components)
    return red << 16 | green << 8 | blue


def _middle(box: pymupdf.Rect) -> float:
    return (box.y0 + box.y1) / 2


def _same_color(first: int, second: int) -> bool:
    return all(abs((first >> shift & 255) - (second >> shift & 255)) <= 2 for shift in (0, 8, 16))


def _legend(spans: list[TextSpan], fills: list[tuple[pymupdf.Rect, int]], height: float) -> dict[int, TextSpan]:
    labels = [
        span for span in spans if span.box.y1 < height / 3 and re.fullmatch(YEAR_PATTERN, span.text)
        and any(
            _same_color(color, span.color) and 4 <= box.width <= 16 and 4 <= box.height <= 16
            and abs(_middle(box) - _middle(span.box)) <= 5
            and min(abs(box.x0 - span.box.x1), abs(span.box.x0 - box.x1)) <= 12
            for box, color in fills
        )
    ]
    if len(labels) != 2:
        return {}
    first, second = labels
    if _same_color(first.color, second.color) or abs(int(first.text) - int(second.text)) != 1:
        return {}
    if abs(_middle(first.box) - _middle(second.box)) > 4:
        return {}
    return {span.color: span for span in labels}


def _label(page: pymupdf.Page, span: TextSpan) -> str:
    text = " ".join(span.text.replace("ـ", "").split())
    if not re.search(r"[\u0621-\u064a]", text):
        return text
    # A nearby value may share the PDF text block with this label. Correct
    # ligatures in the label's own box so that digits never enter the name.
    local = page.get_textpage(clip=span.box + (-0.5, -0.5, 0.5, 0.5), flags=_TEXT_FLAGS)
    repaired = restore_arabic_blocks(page, local, local.extractBLOCKS())
    options = [" ".join(line.replace("ـ", "").split()) for lines in repaired.values() for line in lines]
    matching = [line for line in options if sorted(line) == sorted(text)]
    return matching[0] if len(matching) == 1 else text


def _bar_pairs(
    bars: list[tuple[pymupdf.Rect, str, str]],
) -> list[tuple[tuple[pymupdf.Rect, str, str], tuple[pymupdf.Rect, str, str]]]:
    """Pair bars vertically within a column even when several columns share a row."""
    ordered = sorted(bars, key=lambda item: (item[0].y0, item[0].x0))
    result = []
    for i, first in enumerate(ordered):
        top, year, _ = first
        candidates = []
        for second in ordered[i + 1 :]:
            bottom, second_year, _ = second
            gap = bottom.y0 - top.y1
            if gap > 5:
                break
            if year == second_year or gap < -2 or abs(top.height - bottom.height) > 5:
                continue
            if min(abs(top.x0 - bottom.x0), abs(top.x1 - bottom.x1)) <= 2:
                candidates.append(second)
        if len(candidates) == 1:
            result.append((first, candidates[0]))
    return result


def printed_comparisons(page: pymupdf.Page) -> list[PrintedComparison]:
    if page.rotation:
        return []
    text_page = page.get_textpage(flags=_TEXT_FLAGS)
    blocks = [block for block in text_page.extractDICT()["blocks"] if "lines" in block]
    spans = [
        TextSpan(pymupdf.Rect(span["bbox"]), span["text"].strip(), span["color"])
        for block in blocks for line in block["lines"] for span in line["spans"] if span["text"].strip()
    ]
    if sum(bool(re.fullmatch(YEAR_PATTERN, span.text)) for span in spans) < 2:
        return []
    fills = [
        (pymupdf.Rect(draw["rect"]), _rgb(color))
        for draw in page.get_cdrawings()
        if (color := draw.get("fill")) and len(color) == 3 and draw.get("fill_opacity") == 1
    ]
    legend = _legend(spans, fills, page.rect.height)
    if not legend:
        return []
    start = max(span.box.y1 for span in legend.values())
    bars = []
    for box, color in fills:
        if box.y0 <= start or not 12 <= box.height <= 40 or box.width < 1.6 * box.height:
            continue
        years = [span.text for shade, span in legend.items() if _same_color(shade, color)]
        if len(years) != 1:
            continue
        numbers = [
            span for span in spans if _COUNT.fullmatch(numeric_literal(span.text))
            and box.x0 <= span.box.x0 and span.box.x1 <= box.x1 and box.y0 < _middle(span.box) < box.y1
        ]
        if len(numbers) == 1:
            bars.append((box, years[0], numbers[0].text))
    if len(bars) < 2:
        return []
    labels = [span for span in spans if all(char.isalpha() or char.isspace() for char in span.text)]
    result = []
    pairs = _bar_pairs(bars)
    for first, second in pairs:
        top, year_a, value_a = first
        bottom, year_b, value_b = second
        (later, value_later), (earlier, value_earlier) = sorted(
            [(year_a, value_a), (year_b, value_b)], key=lambda pair: int(pair[0]), reverse=True,
        )
        if abs(top.x1 - bottom.x1) <= 2:
            edge, direction = max(top.x1, bottom.x1), 1
        elif abs(top.x0 - bottom.x0) <= 2:
            edge, direction = min(top.x0, bottom.x0), -1
        else:
            continue
        rates = [
            (span, value.strip("%")) for span in spans
            if (value := numeric_literal("".join(span.text.split()))) and _RATE.fullmatch(value.strip("%"))
            and abs(_middle(span.box) - (top.y1 + bottom.y0) / 2) <= 12
            and -28 <= direction * ((span.box.x0 if direction > 0 else span.box.x1) - edge) <= 85
            and matches_reported_change(value_later, value_earlier, value.strip("%"))
            and (
                value.count("%") == 1 or "%" not in value and any(
                    numeric_literal(s.text) == "%" and s.color == span.color
                    and abs(_middle(s.box) - _middle(span.box)) <= 5
                    and min(abs(s.box.x0 - span.box.x1), abs(span.box.x0 - s.box.x1)) <= 8
                    for s in spans
                )
            )
        ]
        if len(rates) != 1:
            continue
        rate, amount = rates[0]
        names = sorted((
            label for label in labels if top.y0 <= _middle(label.box) <= bottom.y1 + 36
            and 4 <= direction * (label.box.x0 - rate.box.x1 if direction > 0 else label.box.x1 - rate.box.x0) <= 94
        ), key=lambda label: label.box.y0)
        band = top | bottom
        peers = [a | b for (a, *_), (b, *_) in pairs if abs(_middle(a | b) - _middle(band)) <= 8]
        if len(peers) > 1:
            # A label between two bars can be on the far side of the next
            # flag. Use a one-to-one assignment across the complete band.
            peers.sort(key=lambda b: b.x0)
            captions = sorted((s for s in labels if band.y0 < _middle(s.box) < band.y1), key=lambda s: s.box.x0)
            if len(captions) == len(peers):
                aligned = list(zip(peers, captions, strict=True))
                if (all(4 <= b.x0 - s.box.x1 <= 115 for b, s in aligned)
                        or all(4 <= s.box.x0 - b.x1 <= 115 for b, s in aligned)):
                    names = [captions[peers.index(band)]]
        if not names:
            # A flag and its text label can sit on the end opposite the
            # change badge. Pair only a label that intersects the bar band.
            names = [label for label in labels if band.y0 < _middle(label.box) < band.y1 and (
                4 <= band.x0 - label.box.x1 <= 115 if direction > 0 else 4 <= label.box.x0 - band.x1 <= 115
            )]
        if not 1 <= len(names) <= 3 or any(
            abs(a.box.x1 - b.box.x1) > 22 or b.box.y0 - a.box.y1 > 8 for a, b in pairwise(names)
        ):
            continue
        bounds = top | bottom | rate.box
        for name in names:
            bounds |= name.box
        label = " ".join(_label(page, name) for name in names)
        result.append(PrintedComparison(bounds, label, (later, earlier), (value_later, value_earlier), f"{amount}%"))
    return result
