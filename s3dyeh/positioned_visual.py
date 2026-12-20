"""Read printed chart values and statistics cards from positioned PDF evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from functools import cached_property
from itertools import pairwise
from statistics import median

import pymupdf

from .defaults import PERCENT, RGB_CHANNEL_COUNT
from .digits import numeric_literal
from .infographics import TextSpan, _legend, _rgb, _same_color
from .resources import UNIT_RULES, VOCABULARY, catalog
from .semantic_facts import _unit
from .statistical_checks import literal_number
from .tables import matches_reported_change

# Extraction tolerances and evidence requirements.
_SCALED_SUMMARY_UNIT_COUNT = 2
_SCALED_SUMMARY_SERIES_COUNT = 2
_MAX_SHORT_VISUAL_NOTE_CHARACTERS = 2
_COMPARISON_CARD_PERIOD_COUNT = 2
_MIN_KPI_LABELS = 2
_MIN_KPI_LOWER_LABELS = 2
_MAX_VISUAL_TITLE_LINES = 3
_MIN_HEADING_ALPHABETIC_CHARACTERS = 5
_MIN_PERCENTAGE_SERIES_VALUES = 4
_MIN_NUMERIC_SERIES_VALUES = 4
_MIN_LABEL_SUFFIX_LENGTH = 4

_MAX_LEGEND_SWATCH_SIZE_POINTS = 16
_MIN_VISUAL_LABEL_ALPHABETIC_CHARACTERS = 7
_SAME_BAND_HEIGHT_RATIO = 0.65
_MIN_AXIS_PITCH_POINTS = 6
_MIN_AXIS_PITCH_RATIO = 0.65
_MAX_AXIS_PITCH_RATIO = 1.35
_PERCENT_MARK_BASELINE_TOLERANCE_EM = 0.6
_PERCENT_MARK_EDGE_GAP_EM = 0.5
_CLOSE_PERIOD_TICK_PITCH_RATIO = 0.65
_MIN_SEPARATED_TICK_PITCH_RATIO = 0.75
_QUARTER_SUBLABEL_SEARCH_EM = 2.2
_MIN_QUARTER_SUBLABEL_COVERAGE = 0.75
_YEAR_GROUP_PITCH_MARGIN = 0.6
_MIN_BAR_PITCH_WIDTH_RATIO = 0.36
_MAX_BAR_PITCH_WIDTH_RATIO = 0.92
_BAR_CENTER_PITCH_TOLERANCE = 0.36
_MAX_CHART_TITLE_SEARCH_POINTS = 42
_CHART_TITLE_SEARCH_HEIGHT_RATIO = 0.20
_MIN_CHART_TITLE_WIDTH_RATIO = 0.22
_CARD_NEIGHBOR_WIDTH_TOLERANCE = 0.18
_CARD_NEIGHBOR_TOP_TOLERANCE = 0.08
_CARD_NEIGHBOR_HEIGHT_TOLERANCE = 0.12
_MAX_SHORT_CARD_HEIGHT_RATIO = 0.66
_MIN_CARD_TEXT_CONTAINMENT = 0.70
_SCALED_VALUE_VERTICAL_REACH_EM = 1.8
_RATE_COLUMN_CENTER_TOLERANCE_EM = 1.9
_RATE_LABEL_BASELINE_TOLERANCE_EM = 0.53
_RATE_LABEL_COLUMN_SPREAD_RATIO = 0.12
_RATE_HEADING_CONTINUATION_REACH_EM = 1.6
_CARD_TITLE_HEIGHT_RATIO = 0.22
_CARD_TITLE_MAX_LINE_GAP_EM = 2.1
_CARD_YEAR_BASELINE_TOLERANCE_EM = 0.55
_MIN_CARD_VALUE_YEAR_FONT_RATIO = 1.1
_CARD_YEAR_VALUE_WIDTH_REACH = 0.53
_TALL_CARD_VALUE_TOP_RATIO = 0.76
_CHANGE_MARK_BASELINE_TOLERANCE_EM = 0.5
_CHANGE_MARK_EDGE_TOLERANCE_EM = 0.7
_TALL_CHANGE_MARK_CENTER_TOLERANCE_EM = 0.55
_TALL_CHANGE_MARK_VERTICAL_REACH_EM = 1.7
_MIN_KPI_VALUE_LABEL_FONT_RATIO = 1.8


Rect = pymupdf.Rect
_MONTHS = tuple(VOCABULARY["months"])
_MONTH_ALIASES = {alias: i for i, aliases in enumerate(zip(_MONTHS, VOCABULARY["months_short"], strict=True)) for alias in aliases}
_QUARTERS = {"الأول": 1, "الاول": 1, "أول": 1, "الثاني": 2, "الثالث": 3, "الرابع": 4, **{str(n): n for n in range(1, 5)}}
_YEAR = re.compile(r"(?:19|20)[0-9]{2}")
_YEAR_IN_TEXT = re.compile(r"(?<!\d)(?:19|20)[0-9]{2}(?!\d)")
_PERIOD_WORDS = re.compile(r"(?:\b(?:in|for|year)\b|في العام|في عام|عام|مرتفعاً?|منخفضاً?)", re.IGNORECASE)
_MIN_AXIS_LABELS = 3
_MAX_AXIS_LABELS = 50
_AXIS_GAP_FRACTION = 0.40
_MIN_CARD_WIDTH = 70
_MIN_CARD_HEIGHT = 66
_MAX_CARD_FRACTION = 0.36
_MAX_CARD_CANDIDATES = 32
_MAX_SPANS = 4000


@dataclass(frozen=True, slots=True)
class Span:
    text: str
    box: Rect
    size: float
    color: int = 0

    @property
    def x(self) -> float:
        return (self.box.x0 + self.box.x1) / 2

    @property
    def y(self) -> float:
        return (self.box.y0 + self.box.y1) / 2

    @property
    def number(self) -> Decimal | None:
        return literal_number(self.text)


@dataclass(frozen=True, slots=True)
class AxisLabel:
    text: str
    anchor: Span
    period: Span


def _same_band(spans: list[Span]) -> bool:
    return bool(spans) and max(s.y for s in spans) - min(s.y for s in spans) < median(s.size for s in spans) * _SAME_BAND_HEIGHT_RATIO


def _pitch(spans: list[Span]) -> float:
    return median(b.x - a.x for a, b in pairwise(spans))


def _regular(spans: list[Span]) -> bool:
    if not _MIN_AXIS_LABELS <= len(spans) <= _MAX_AXIS_LABELS or not _same_band(spans):
        return False
    pitch = _pitch(spans)
    return pitch > _MIN_AXIS_PITCH_POINTS and all(pitch * _MIN_AXIS_PITCH_RATIO < b.x - a.x < pitch * _MAX_AXIS_PITCH_RATIO for a, b in pairwise(spans))


def _percentage_spans(spans: list[Span]) -> list[Span]:
    marks = [span for span in spans if span.text == "%"]
    return [span for span in spans if re.fullmatch(r"\d{1,3}(?:\.\d{1,4})?%?", span.text)
            and (span.text.endswith("%") or any(
                _same_color(span.color, mark.color) and abs(mark.y - span.y) < _PERCENT_MARK_BASELINE_TOLERANCE_EM * span.size
                and min(abs(mark.box.x0 - span.box.x1), abs(span.box.x0 - mark.box.x1)) < _PERCENT_MARK_EDGE_GAP_EM * span.size for mark in marks
            ))]


def _month_labels(spans: list[Span]) -> list[AxisLabel]:
    ticks = sorted((s for s in spans if s.text.casefold().rstrip(".") in _MONTH_ALIASES), key=lambda s: s.x)
    if not _regular(ticks):
        return []
    months = [_MONTH_ALIASES[t.text.casefold().rstrip(".")] for t in ticks]
    if not all((b - a) % 12 == 1 for a, b in pairwise(months)):
        return []
    pitch = _pitch(ticks)
    labels = []
    for tick, month in zip(ticks, months, strict=True):
        years = [s for s in spans if _YEAR.fullmatch(s.text) and 0 < s.y - tick.y < tick.size * 4
                 and abs(s.x - tick.x) < pitch * _AXIS_GAP_FRACTION]
        if len(years) != 1:
            return []
        labels.append(AxisLabel(f"{years[0].text}-{month + 1:02d}", tick, years[0]))
    return labels


def _quarter_labels(spans: list[Span]) -> list[AxisLabel]:
    ticks = sorted((s for s in spans if s.text == "الربع"), key=lambda s: s.x)
    if len(ticks) < _MIN_AXIS_LABELS:
        return []
    pitch = _pitch(ticks)
    # Ignore a duplicate inserted between two otherwise regular ticks.
    ticks = [tick for i, tick in enumerate(ticks) if not (
        0 < i < len(ticks) - 1
        and tick.x - ticks[i - 1].x < _CLOSE_PERIOD_TICK_PITCH_RATIO * pitch
        and ticks[i + 1].x - tick.x < _CLOSE_PERIOD_TICK_PITCH_RATIO * pitch
        and ticks[i + 1].x - ticks[i - 1].x > _MIN_SEPARATED_TICK_PITCH_RATIO * pitch
    )]
    if not _regular(ticks):
        return []
    sublabels = []
    for tick in ticks:
        nearby = [s for s in spans if s.text in _QUARTERS and 0 < s.y - tick.y < _QUARTER_SUBLABEL_SEARCH_EM * tick.size
                  and abs(s.x - tick.x) < _AXIS_GAP_FRACTION * pitch]
        if len(nearby) > 1:
            return []
        sublabels.append(_QUARTERS[nearby[0].text] if nearby else None)
    # One malformed label may be recovered from a repeated quarter sequence.
    phases = {(quarter - i - 1) % 4 for i, quarter in enumerate(sublabels) if quarter is not None}
    if len(phases) != 1 or sum(q is not None for q in sublabels) < _MIN_QUARTER_SUBLABEL_COVERAGE * len(ticks):
        return []
    phase = phases.pop()
    baseline = median(t.y for t in ticks)
    years = sorted((s for s in spans if _YEAR.fullmatch(s.text) and s.y > baseline + s.size * 2), key=lambda s: s.x)
    if len(years) != (phase + len(ticks) - 1) // 4 + 1 or not _same_band(years):
        return []
    if any(int(b.text) != int(a.text) + 1 for a, b in pairwise(years)):
        return []
    for index, year in enumerate(years):
        group = [tick.x for i, tick in enumerate(ticks, phase) if i // 4 == index]
        if not min(group) - pitch * _YEAR_GROUP_PITCH_MARGIN <= year.x <= max(group) + pitch * _YEAR_GROUP_PITCH_MARGIN:
            return []
    labels = []
    for i, tick in enumerate(ticks, phase):
        period = years[i // 4]
        labels.append(AxisLabel(f"{period.text}-Q{i % 4 + 1}", tick, period))
    return labels


def _filled_bar(rectangles: list[Rect], tick: Span, pitch: float) -> Rect | None:
    matches = [r for r in rectangles if r.height > 1 and _MIN_BAR_PITCH_WIDTH_RATIO * pitch < r.width < _MAX_BAR_PITCH_WIDTH_RATIO * pitch
               and abs((r.x0 + r.x1) / 2 - tick.x) < _BAR_CENTER_PITCH_TOLERANCE * pitch
               and (0 < r.y0 - tick.y < 3 * tick.size or 0 < tick.y - r.y1)]
    return matches[0] if len(matches) == 1 else None


def _printed_value(label: AxisLabel, numbers: list[Span], pitch: float, bar: Rect | None, percent: bool) -> Span | None:
    tick = label.anchor
    matches = [n for n in numbers if abs(n.x - tick.x) < pitch * _AXIS_GAP_FRACTION
               and ("%" in n.text) == percent]
    if bar is not None:
        negative = bar.y0 > tick.y
        matches = [n for n in matches if n.number is not None and (n.number < 0) == negative]
        # A label printed beyond the bar's endpoint is preferable to a
        # duplicate text object covered by the filled bar.
        outside = [n for n in matches if (n.y >= bar.y1 if negative else n.y <= bar.y0)
                   and abs(n.y - (bar.y1 if negative else bar.y0)) <= 4 * n.size]
        if outside:
            matches = outside
        else:
            matches = [n for n in matches if bar.y0 < n.y < bar.y1]
    else:
        matches = [n for n in matches if n.y < tick.y - 2 * tick.size and "." in n.text]
    return matches[0] if len(matches) == 1 else None


class PositionedVisual:
    """Reuse vector rectangles and laid-out text for one physical page."""

    def __init__(self, page: pymupdf.Page) -> None:
        self.page = page
        self.bounds = page.rect
        self.fills: list[Rect] = []
        self.frames: list[Rect] = []
        self.swatches: list[tuple[Rect, int]] = []
        if page.rotation:
            return  # The existing vector reader handles rotated pages.
        for draw in page.get_cdrawings():
            for item in draw["items"]:
                if item[0] != "re":
                    continue
                box = Rect(item[1]).normalize()
                if box.is_empty or not self.bounds.contains(box):
                    continue
                if draw["type"] in ("f", "fs"):
                    self.fills.append(box)
                    color = draw.get("fill")
                    if color and len(color) == RGB_CHANNEL_COUNT and draw.get("fill_opacity") == 1 and box.width <= _MAX_LEGEND_SWATCH_SIZE_POINTS and box.height <= _MAX_LEGEND_SWATCH_SIZE_POINTS:
                        self.swatches.append((box, _rgb(color)))
                if draw["type"] in ("s", "fs") and len(draw["items"]) == 1:
                    self.frames.append(box)

    @cached_property
    def spans(self) -> list[Span]:
        if not self.fills and not self.frames:
            return []
        flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES & ~pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE
        spans = []
        for block in self.page.get_text("dict", flags=flags)["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    if text := numeric_literal(span["text"]).strip():
                        spans.append(Span(text, Rect(span["bbox"]), span["size"], span["color"]))
                        if len(spans) > _MAX_SPANS:
                            return []
        return spans

    def chart(self, box: Rect, title: str = "") -> tuple[list[list[str]], dict]:
        spans = [s for s in self.spans if box.contains(pymupdf.Point(s.x, s.y))]
        months = _month_labels(spans)
        labels = months or _quarter_labels(spans)
        if not labels:
            return [], {}
        pitch = _pitch([label.anchor for label in labels])
        fills = [r for r in self.fills if box.contains(r)]
        bars = [_filled_bar(fills, label.anchor, pitch) for label in labels]
        is_bar = all(bar is not None for bar in bars)
        if (months and not is_bar) or (not is_bar and any(bars)):
            return [], {}
        numbers = [s for s in spans if s.number is not None]
        percent = is_bar and sum("%" in n.text for n in numbers) >= len(labels)
        pairs = []
        for label, bar in zip(labels, bars, strict=True):
            match = _printed_value(label, numbers, pitch, bar, percent)
            if match is None:
                return [], {}
            pairs.append((label, match))
        if len({tuple(n.box) for _, n in pairs}) != len(pairs):
            return [], {}
        kind = "bar" if is_bar else "line"
        top_value = min(n.y for _, n in pairs)
        titles = [s for s in self.spans if box.y0 - min(_MAX_CHART_TITLE_SEARCH_POINTS, box.height * _CHART_TITLE_SEARCH_HEIGHT_RATIO) < s.y < top_value
                  and box.x0 < s.x < box.x1 and s.box.width > box.width * _MIN_CHART_TITLE_WIDTH_RATIO
                  and any(c.isalpha() for c in s.text) and "\ufffd" not in s.text]
        heading = title.strip().split("\n", 1)[0]
        title_box = None
        if sum(c.isalpha() for c in heading) < _MIN_HEADING_ALPHABETIC_CHARACTERS or "\ufffd" in heading:
            if titles:
                candidate = min(titles, key=lambda s: (abs(s.y - box.y0), -s.box.width))
                heading, title_box = candidate.text, list(candidate.box)
            else:
                heading = catalog("ar")["evidence.bars" if is_bar else "evidence.line"]
        if percent and "%" not in heading and "٪" not in heading:
            heading += " (%)"
        categories = [label.text for label, _ in pairs]
        values = [str(span.number) for _, span in pairs]
        rows = [[catalog("ar")["evidence.category_bilingual"], heading], *[[k, v] for k, v in zip(categories, values, strict=True)]]
        observations = [
            {"category": label.text, "value": str(span.number), "printed": span.text, "bbox": list(span.box),
             "category_bbox": list(label.anchor.box), "period_bbox": list(label.period.box)}
            for label, span in pairs
        ]
        return rows, {"kind": kind, "categories": categories, "title": heading,
                      **({"title_bbox": title_box} if title_box else {}), "series": [
            {"kind": kind, "label": heading, "method": "printed_labels", "values": values,
             "observations": observations, **({"unit": "%"} if percent else {})},
        ]}

    def cards(self) -> list[tuple[Rect, list[dict]]]:
        candidates = [r for r in self.frames if r.width >= _MIN_CARD_WIDTH and r.height >= _MIN_CARD_HEIGHT
                      and r.get_area() < _MAX_CARD_FRACTION * self.bounds.get_area()]
        if len(candidates) > _MAX_CARD_CANDIDATES:
            return []
        cards = []
        legend: dict[int, TextSpan] | None = None
        for frame in candidates:
            neighbors = [r for r in candidates if not (r & frame).get_area()
                         and abs(r.width - frame.width) < frame.width * _CARD_NEIGHBOR_WIDTH_TOLERANCE
                         and abs(r.y0 - frame.y0) < min(r.height, frame.height) * _CARD_NEIGHBOR_TOP_TOLERANCE]
            aligned = any(abs(r.height - frame.height) < frame.height * _CARD_NEIGHBOR_HEIGHT_TOLERANCE for r in neighbors)
            tall = any(r.x1 < frame.x0 and r.height < frame.height * _MAX_SHORT_CARD_HEIGHT_RATIO for r in neighbors) and any(
                r.x0 > frame.x1 and r.height < frame.height * _MAX_SHORT_CARD_HEIGHT_RATIO for r in neighbors
            )
            if not aligned and not tall:
                continue
            members = [s for s in self.spans if frame.contains(pymupdf.Point(s.x, s.y))
                       and (s.box & frame).get_area() >= _MIN_CARD_TEXT_CONTAINMENT * s.box.get_area()]
            if tall and legend is None:
                years = [TextSpan(s.box, s.text, s.color) for s in self.spans if _YEAR.fullmatch(s.text)]
                legend = _legend(years, self.swatches, self.bounds.height)
            facts = _card_comparison(frame, members, tall=tall, legend=legend or {}) or (_card_kpi(members) if aligned else [])
            if facts and not any(frame.intersects(other) for other, _ in cards):
                cards.append((frame, facts))
        if summary := self._scaled_summary():
            cards.append(summary)
        if rates := self._percentage_list():
            cards.append(rates)
        return sorted(cards, key=lambda item: (round(item[0].y0, 1), -item[0].x0))

    def _scaled_summary(self) -> tuple[Rect, list[dict]] | None:
        """Read two rounded totals with explicit units linked to a shared color legend."""
        spans = [s for s in self.spans if s.y < self.bounds.height / 3]
        units = [(span, unit) for span in spans if (unit := _unit(span.text)) and unit.scale > 1
                 and unit.code in UNIT_RULES["aliases"]]
        if len(units) != _SCALED_SUMMARY_UNIT_COUNT or units[0][1].code != units[1][1].code or not _same_band([span for span, _ in units]):
            return None
        legend = _legend([TextSpan(s.box, s.text, s.color) for s in spans], self.swatches, self.bounds.height)
        if len(legend) != _SCALED_SUMMARY_SERIES_COUNT:
            return None
        years = {year.text for year in legend.values()}
        title = [s for s in spans if max(year.box.y1 for year in legend.values()) < s.y < min(u.y for u, _ in units)
                 and s.box.x0 < self.bounds.width / 2 < s.box.x1 and set(_YEAR_IN_TEXT.findall(s.text)) == years
                 and re.search(UNIT_RULES["aliases"][units[0][1].code], s.text.casefold())]
        if len(title) != 1:
            return None
        facts, amounts, numbers = [], [], []
        box = Rect()
        for unit, measure in units:
            scale = measure.scale
            periods = [year for shade, year in legend.items() if _same_color(unit.color, shade)]
            counts = [s for s in spans if s.number is not None and _same_color(s.color, unit.color)
                      and 0 < unit.y - s.y < _SCALED_VALUE_VERTICAL_REACH_EM * s.size and unit.box.x0 < s.x < unit.box.x1]
            if len(periods) != 1 or len(counts) != 1:
                return None
            year, number = periods[0], counts[0]
            amount = number.number
            if amount is None:
                return None
            numbers.append(number)
            facts.append({**_fact(title[0], number, year.text, year.box), "unit": unit.text, "scale": scale,
                          "unit_bbox": list(unit.box), "method": "positioned_legend"})
            amounts.append((year.text, amount * scale, Decimal(5).scaleb(amount.as_tuple().exponent - 1) * scale))
            box |= unit.box | number.box
        if {fact["period"] for fact in facts} != years or not _same_band(numbers):
            return None
        (earlier, prior, prior_margin), (later, current, current_margin) = sorted(amounts)
        if prior <= prior_margin:
            return None
        low = ((current - current_margin) / (prior + prior_margin) - 1) * PERCENT
        high = ((current + current_margin) / (prior - prior_margin) - 1) * PERCENT
        if low < 0 < high or low == high == 0:
            return None
        signs = 1 if low >= 0 else -1
        rate_min, rate_max = sorted((abs(low), abs(high)))
        left, right = sorted(unit.x for unit, _ in units)
        rates = [s for s in _percentage_spans(spans) if left < s.x < right and box.y0 < s.y < box.y1]
        if len(rates) != 1:
            return None
        rate = rates[0]
        printed = Decimal(rate.text.strip("%"))
        margin = Decimal(5).scaleb(printed.as_tuple().exponent - 1)
        if printed + margin < rate_min or printed - margin > rate_max:
            return None
        facts.append({**_fact(title[0], rate, f"{later}/{earlier}"), "value": str(printed * signs), "unit": "%",
                      "printed": f"{printed}%", "kind": "reported_change", "method": "verified_printed_change",
                      "comparison_bboxes": [next(f["bbox"] for f in facts if f["period"] == year) for year in (later, earlier)]})
        return box | rate.box, facts

    def _percentage_list(self) -> tuple[Rect, list[dict]] | None:
        headers = [s for s in self.spans if s.y < self.bounds.height / 3]
        headings = [s for s in headers if re.search(r"\b(?:rate|share|percentage)s?\b|نسبة|معدل", s.text, re.I)
                    and any(ch.isalpha() for ch in s.text)]
        years = [s for s in headers if _YEAR.fullmatch(s.text)]
        if len(headings) != 1 or len(years) != 1:
            return None
        heading, year = headings[0], years[0]
        percentages = [s for s in _percentage_spans(self.spans) if s.y > heading.y]
        if len(percentages) < _MIN_PERCENTAGE_SERIES_VALUES:
            return None
        column = median(s.x for s in percentages)
        numbers = sorted([s for s in percentages if abs(s.x - column) < _RATE_COLUMN_CENTER_TOLERANCE_EM * s.size], key=lambda s: s.y)
        if len(numbers) < _MIN_NUMERIC_SERIES_VALUES:
            return None
        # Each printed value must have a uniquely aligned text label on the same side.
        options = []
        for side in (-1, 1):
            matches = []
            for number in numbers:
                candidates = [s for s in self.spans if (s.x - number.x) * side > number.size
                              and abs(s.y - number.y) < _RATE_LABEL_BASELINE_TOLERANCE_EM * max(s.size, number.size)
                              and any(ch.isalpha() for ch in s.text) and s.number is None
                              and not s.text.startswith("*") and s is not heading and s is not year]
                if len(candidates) != 1:
                    break
                matches.append(candidates[0])
            if len(matches) == len(numbers) and len({s.text for s in matches}) == len(matches):
                center = median(s.x for s in matches)
                if max(abs(s.x - center) for s in matches) <= self.bounds.width * _RATE_LABEL_COLUMN_SPREAD_RATIO:
                    options.append(matches)
        if len(options) != 1:
            return None
        labels = options[0]
        continuation = [s for s in headers if 0 < s.y - heading.y < _RATE_HEADING_CONTINUATION_REACH_EM * heading.size and year.text in s.text]
        if year.text not in heading.text and len(continuation) != 1:
            return None
        context = [heading.text, *(s.text for s in continuation)]
        evidence = heading.box | year.box
        for span in continuation:
            evidence |= span.box
        facts = []
        markers = [s for s in self.spans if s.text == "*"]
        for label in labels:
            matches = [s for s in numbers if abs(s.y - label.y) < _RATE_LABEL_BASELINE_TOLERANCE_EM * s.size and abs(s.x - column) < _RATE_COLUMN_CENTER_TOLERANCE_EM * s.size]
            if len(matches) != 1:
                return None
            number = matches[0]
            value = Decimal(number.text.rstrip("%"))
            if not 0 <= value <= PERCENT:
                return None
            marked = label.text.endswith("*") or any(
                abs(marker.y - label.y) < label.size and
                min(abs(marker.box.x1 - label.box.x0), abs(label.box.x1 - marker.box.x0)) < label.size for marker in markers
            )
            facts.append({**_fact(label, number, year.text, year.box), "value": str(value), "printed": f"{value}%",
                          "unit": "%", "context": context, **({"note_marker": "*"} if marked else {})})
            evidence |= label.box | number.box
        notes = [s for s in self.spans if s.y > labels[-1].y and s.text.startswith("*") and len(s.text) > _MAX_SHORT_VISUAL_NOTE_CHARACTERS]
        for note in notes:
            evidence |= note.box
            context.append(note.text)
        return (evidence, facts) if len({tuple(f["bbox"]) for f in facts}) == len(labels) else None


def _fact(label: Span, number: Span, period: str = "", period_box: Rect | None = None) -> dict:
    return {"label": label.text, "value": str(number.number), "printed": number.text, "period": period,
            "bbox": list(number.box), "label_bbox": list(label.box),
            **({"period_bbox": list(period_box)} if period_box is not None else {}), "method": "positioned_native"}


def _card_comparison(frame: Rect, spans: list[Span], *, tall: bool, legend: dict[int, TextSpan]) -> list[dict]:
    titles = sorted((s for s in spans if s.y - frame.y0 < frame.height * _CARD_TITLE_HEIGHT_RATIO
                     and sum(c.isalpha() for c in s.text) >= _MIN_VISUAL_LABEL_ALPHABETIC_CHARACTERS), key=lambda s: (s.y, s.x))
    years = [s for s in spans if _YEAR.fullmatch(s.text)]
    if not 1 <= len(titles) <= _MAX_VISUAL_TITLE_LINES:
        return []
    if any(b.y - a.y > _CARD_TITLE_MAX_LINE_GAP_EM * max(a.size, b.size) for a, b in pairwise(titles)):
        return []
    title = Span(" ".join(s.text for s in titles), Rect(titles[0].box), titles[0].size)
    for span in titles[1:]:
        title.box.include_rect(span.box)
    facts = []
    numbers = [s for s in spans if s.number is not None and not _YEAR.fullmatch(s.text) and "%" not in s.text]
    if len(years) == _COMPARISON_CARD_PERIOD_COUNT and years[0].text != years[1].text:
        for year in sorted(years, key=lambda s: s.y):
            values = [s for s in numbers if abs(s.y - year.y) < _CARD_YEAR_BASELINE_TOLERANCE_EM * year.size and s.size > _MIN_CARD_VALUE_YEAR_FONT_RATIO * year.size
                      and year.size < abs(year.x - s.x) < frame.width * _CARD_YEAR_VALUE_WIDTH_REACH]
            if len(values) != 1:
                return []
            facts.append(_fact(title, values[0], year.text, year.box))
    elif tall and not years and len(legend) == _COMPARISON_CARD_PERIOD_COUNT:
        for color, year in legend.items():
            values = [s for s in numbers if s.y > frame.y0 + _TALL_CARD_VALUE_TOP_RATIO * frame.height and _same_color(s.color, color)]
            if len(values) != 1:
                return []
            facts.append({**_fact(title, values[0], year.text, year.box), "method": "positioned_legend"})
    if len(facts) != _COMPARISON_CARD_PERIOD_COUNT or facts[0]["bbox"] == facts[1]["bbox"]:
        return []
    later, earlier = sorted(facts, key=lambda fact: fact["period"], reverse=True)
    change = _card_change(spans, later, earlier, title, tall=tall)
    if change:
        facts.append(change)
    return facts if change or not tall else []


def _card_change(spans: list[Span], later: dict, earlier: dict, label: Span, *, tall: bool) -> dict | None:
    top, bottom = sorted((Rect(later["bbox"]), Rect(earlier["bbox"])), key=lambda r: r.y0)
    rates = []
    for span in spans:
        text = span.text.strip().strip("%").strip()
        if not re.fullmatch(r"[+-]?\d{1,4}(?:\.\d{1,4})?", text):
            continue
        if not (top.y0 < span.y < bottom.y1 or tall and label.box.y1 < span.y < top.y0):
            continue
        linked = "%" in span.text or any(
            other.text == "%" and (
                abs(other.y - span.y) <= _CHANGE_MARK_BASELINE_TOLERANCE_EM * span.size
                and min(abs(other.box.x1 - span.box.x0), abs(span.box.x1 - other.box.x0)) <= span.size * _CHANGE_MARK_EDGE_TOLERANCE_EM
                or tall and abs(other.x - span.x) < span.size * _TALL_CHANGE_MARK_CENTER_TOLERANCE_EM and 0 < other.y - span.y < _TALL_CHANGE_MARK_VERTICAL_REACH_EM * span.size
            )
            for other in spans
        )
        if linked and matches_reported_change(later["value"], earlier["value"], text):
            rates.append((span, Decimal(text)))
    if len(rates) != 1:
        return None
    rate, printed = rates[0]
    negative = Decimal(later["value"]) < Decimal(earlier["value"])
    if rate.text.lstrip("% ").startswith(("-", "+")) and (printed < 0) != negative:
        return None
    amount = -abs(printed) if negative else abs(printed)
    return {**_fact(label, rate, f"{later['period']}/{earlier['period']}"), "value": str(amount), "unit": "%",
            "printed": f"{printed}%", "kind": "reported_change", "method": "verified_printed_change",
            "comparison_bboxes": [later["bbox"], earlier["bbox"]]}


def _card_kpi(spans: list[Span]) -> list[dict]:
    labels = [s for s in spans if sum(c.isalpha() for c in s.text) >= _MIN_VISUAL_LABEL_ALPHABETIC_CHARACTERS and "\ufffd" not in s.text]
    if len(labels) < _MIN_KPI_LABELS:
        return []
    values = [s for s in spans if s.number is not None and s.size >= _MIN_KPI_VALUE_LABEL_FONT_RATIO * median(t.size for t in labels)]
    if len(values) != 1:
        return []
    value = values[0]
    lower = sorted((s for s in labels if s.y > value.y), key=lambda s: s.y)
    if len(lower) < _MIN_KPI_LOWER_LABELS:
        return []
    # Stop at the period line so a separate comparison percentage doesn't
    # become part of the indicator's name.
    description = Rect()
    lines = []
    period = ""
    period_box = None
    for s in lower:
        description |= s.box
        years = set(_YEAR_IN_TEXT.findall(s.text))
        if not years:
            lines.append(s.text)
            continue
        if len(years) == 1:
            period = next(iter(years))
            period_box = s.box
            suffix = _PERIOD_WORDS.sub("", _YEAR_IN_TEXT.sub("", s.text)).strip(" ,،.م")
            if len(suffix) >= _MIN_LABEL_SUFFIX_LENGTH and all(c.isalpha() or c.isspace() for c in suffix):
                lines.append(suffix)
        break
    if not lines:
        return []
    label = Span(" ".join(lines), description, lower[0].size)
    return [_fact(label, value, period, period_box)]
