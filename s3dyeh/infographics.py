"""Recover exact printed counts from paired bars with a visible two-year legend."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import pairwise

import pymupdf

from .defaults import BYTE_MAX, RGB_CHANNEL_COUNT
from .digits import numeric_literal
from .ligatures import restore_arabic_blocks
from .resources import YEAR_PATTERN
from .tables import matches_reported_change

# Extraction tolerances and evidence requirements.
_COMPARISON_YEAR_COUNT = 2
_MAX_LEGEND_COLOR_CHANNEL_DELTA = 2
_MAX_BAR_EDGE_ALIGNMENT_DELTA_POINTS = 2
_MAX_WRAPPED_COMPARISON_LABEL_LINES = 3
_MAX_PERCENT_SYMBOL_BASELINE_DELTA_POINTS = 5
_MIN_LABEL_RATE_GAP_POINTS = 4
_MIN_LABEL_BAR_GAP_POINTS = 4

_MIN_LEGEND_SWATCH_SIZE_POINTS = 4
_MAX_LEGEND_SWATCH_SIZE_POINTS = 16
_MAX_LEGEND_SWATCH_BASELINE_DELTA_POINTS = 5
_MAX_LEGEND_SWATCH_LABEL_GAP_POINTS = 12
_MAX_LEGEND_YEAR_BASELINE_DELTA_POINTS = 4
_MAX_BAR_PAIR_GAP_POINTS = 5
_MAX_BAR_VERTICAL_OVERLAP_POINTS = 2
_MAX_BAR_HEIGHT_DIFFERENCE_POINTS = 5
_MAX_RATE_BASELINE_DELTA_POINTS = 12
_MAX_RATE_INSIDE_BAR_OFFSET_POINTS = 28
_MAX_RATE_OUTSIDE_BAR_OFFSET_POINTS = 85
_MAX_PERCENT_SYMBOL_GAP_POINTS = 8
_MAX_LABEL_BELOW_BARS_POINTS = 36
_MAX_LABEL_RATE_GAP_POINTS = 94
_MAX_PEER_BAR_BASELINE_DELTA_POINTS = 8
_MAX_LABEL_BAR_GAP_POINTS = 115
_MAX_WRAPPED_LABEL_ALIGNMENT_DELTA_POINTS = 22
_MAX_WRAPPED_LABEL_LINE_GAP_POINTS = 8
_SPAN_TEXT_CLIP_MARGIN_POINTS = 0.5
_MIN_SUMMARY_HEADER_HEIGHT_POINTS = 12
_MAX_SUMMARY_HEADER_HEIGHT_POINTS = 40
_MIN_SUMMARY_HEADER_ASPECT_RATIO = 1.6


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
    red, green, blue = (round(value * BYTE_MAX) for value in components)
    return red << 16 | green << 8 | blue


def _middle(box: pymupdf.Rect) -> float:
    return (box.y0 + box.y1) / 2


def _same_color(first: int, second: int) -> bool:
    return all(abs((first >> shift & BYTE_MAX) - (second >> shift & BYTE_MAX)) <= _MAX_LEGEND_COLOR_CHANNEL_DELTA for shift in (0, 8, 16))


def _legend(spans: list[TextSpan], fills: list[tuple[pymupdf.Rect, int]], height: float) -> dict[int, TextSpan]:
    labels = [
        span for span in spans if span.box.y1 < height / 3 and re.fullmatch(YEAR_PATTERN, span.text)
        and any(
            _same_color(color, span.color) and _MIN_LEGEND_SWATCH_SIZE_POINTS <= box.width <= _MAX_LEGEND_SWATCH_SIZE_POINTS and _MIN_LEGEND_SWATCH_SIZE_POINTS <= box.height <= _MAX_LEGEND_SWATCH_SIZE_POINTS
            and abs(_middle(box) - _middle(span.box)) <= _MAX_LEGEND_SWATCH_BASELINE_DELTA_POINTS
            and min(abs(box.x0 - span.box.x1), abs(span.box.x0 - box.x1)) <= _MAX_LEGEND_SWATCH_LABEL_GAP_POINTS
            for box, color in fills
        )
    ]
    if len(labels) != _COMPARISON_YEAR_COUNT:
        return {}
    first, second = labels
    if _same_color(first.color, second.color) or abs(int(first.text) - int(second.text)) != 1:
        return {}
    if abs(_middle(first.box) - _middle(second.box)) > _MAX_LEGEND_YEAR_BASELINE_DELTA_POINTS:
        return {}
    return {span.color: span for span in labels}


def _label(page: pymupdf.Page, span: TextSpan) -> str:
    text = " ".join(span.text.replace("ـ", "").split())
    if not re.search(r"[\u0621-\u064a]", text):
        return text
    # A nearby value may share the PDF text block with this label. Correct
    # ligatures in the label's own box so that digits never enter the name.
    local = page.get_textpage(clip=span.box + (-_SPAN_TEXT_CLIP_MARGIN_POINTS, -_SPAN_TEXT_CLIP_MARGIN_POINTS, _SPAN_TEXT_CLIP_MARGIN_POINTS, _SPAN_TEXT_CLIP_MARGIN_POINTS), flags=_TEXT_FLAGS)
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
            if gap > _MAX_BAR_PAIR_GAP_POINTS:
                break
            if year == second_year or gap < -_MAX_BAR_VERTICAL_OVERLAP_POINTS or abs(top.height - bottom.height) > _MAX_BAR_HEIGHT_DIFFERENCE_POINTS:
                continue
            if min(abs(top.x0 - bottom.x0), abs(top.x1 - bottom.x1)) <= _MAX_BAR_EDGE_ALIGNMENT_DELTA_POINTS:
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
    if sum(bool(re.fullmatch(YEAR_PATTERN, span.text)) for span in spans) < _COMPARISON_YEAR_COUNT:
        return []
    fills = [
        (pymupdf.Rect(draw["rect"]), _rgb(color))
        for draw in page.get_cdrawings()
        if (color := draw.get("fill")) and len(color) == RGB_CHANNEL_COUNT and draw.get("fill_opacity") == 1
    ]
    legend = _legend(spans, fills, page.rect.height)
    if not legend:
        return []
    start = max(span.box.y1 for span in legend.values())
    bars = []
    for box, color in fills:
        if box.y0 <= start or not _MIN_SUMMARY_HEADER_HEIGHT_POINTS <= box.height <= _MAX_SUMMARY_HEADER_HEIGHT_POINTS or box.width < _MIN_SUMMARY_HEADER_ASPECT_RATIO * box.height:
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
    if len(bars) < _COMPARISON_YEAR_COUNT:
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
        if abs(top.x1 - bottom.x1) <= _MAX_BAR_EDGE_ALIGNMENT_DELTA_POINTS:
            edge, direction = max(top.x1, bottom.x1), 1
        elif abs(top.x0 - bottom.x0) <= _MAX_BAR_EDGE_ALIGNMENT_DELTA_POINTS:
            edge, direction = min(top.x0, bottom.x0), -1
        else:
            continue
        rates = [
            (span, value.strip("%")) for span in spans
            if (value := numeric_literal("".join(span.text.split()))) and _RATE.fullmatch(value.strip("%"))
            and abs(_middle(span.box) - (top.y1 + bottom.y0) / 2) <= _MAX_RATE_BASELINE_DELTA_POINTS
            and -_MAX_RATE_INSIDE_BAR_OFFSET_POINTS <= direction * ((span.box.x0 if direction > 0 else span.box.x1) - edge) <= _MAX_RATE_OUTSIDE_BAR_OFFSET_POINTS
            and matches_reported_change(value_later, value_earlier, value.strip("%"))
            and (
                value.count("%") == 1 or "%" not in value and any(
                    numeric_literal(s.text) == "%" and s.color == span.color
                    and abs(_middle(s.box) - _middle(span.box)) <= _MAX_PERCENT_SYMBOL_BASELINE_DELTA_POINTS
                    and min(abs(s.box.x0 - span.box.x1), abs(span.box.x0 - s.box.x1)) <= _MAX_PERCENT_SYMBOL_GAP_POINTS
                    for s in spans
                )
            )
        ]
        if len(rates) != 1:
            continue
        rate, amount = rates[0]
        names = sorted((
            label for label in labels if top.y0 <= _middle(label.box) <= bottom.y1 + _MAX_LABEL_BELOW_BARS_POINTS
            and _MIN_LABEL_RATE_GAP_POINTS <= direction * (label.box.x0 - rate.box.x1 if direction > 0 else label.box.x1 - rate.box.x0) <= _MAX_LABEL_RATE_GAP_POINTS
        ), key=lambda label: label.box.y0)
        band = top | bottom
        peers = [a | b for (a, *_), (b, *_) in pairs if abs(_middle(a | b) - _middle(band)) <= _MAX_PEER_BAR_BASELINE_DELTA_POINTS]
        if len(peers) > 1:
            # A label between two bars can be on the far side of the next
            # flag. Use a one-to-one assignment across the complete band.
            peers.sort(key=lambda b: b.x0)
            captions = sorted((s for s in labels if band.y0 < _middle(s.box) < band.y1), key=lambda s: s.box.x0)
            if len(captions) == len(peers):
                aligned = list(zip(peers, captions, strict=True))
                if (all(_MIN_LABEL_BAR_GAP_POINTS <= b.x0 - s.box.x1 <= _MAX_LABEL_BAR_GAP_POINTS for b, s in aligned)
                        or all(_MIN_LABEL_BAR_GAP_POINTS <= s.box.x0 - b.x1 <= _MAX_LABEL_BAR_GAP_POINTS for b, s in aligned)):
                    names = [captions[peers.index(band)]]
        if not names:
            # A flag and its text label can sit on the end opposite the
            # change badge. Pair only a label that intersects the bar band.
            names = [label for label in labels if band.y0 < _middle(label.box) < band.y1 and (
                _MIN_LABEL_BAR_GAP_POINTS <= band.x0 - label.box.x1 <= _MAX_LABEL_BAR_GAP_POINTS if direction > 0 else _MIN_LABEL_BAR_GAP_POINTS <= label.box.x0 - band.x1 <= _MAX_LABEL_BAR_GAP_POINTS
            )]
        if not 1 <= len(names) <= _MAX_WRAPPED_COMPARISON_LABEL_LINES or any(
            abs(a.box.x1 - b.box.x1) > _MAX_WRAPPED_LABEL_ALIGNMENT_DELTA_POINTS or b.box.y0 - a.box.y1 > _MAX_WRAPPED_LABEL_LINE_GAP_POINTS for a, b in pairwise(names)
        ):
            continue
        bounds = top | bottom | rate.box
        for name in names:
            bounds |= name.box
        label = " ".join(_label(page, name) for name in names)
        result.append(PrintedComparison(bounds, label, (later, earlier), (value_later, value_earlier), f"{amount}%"))
    return result
