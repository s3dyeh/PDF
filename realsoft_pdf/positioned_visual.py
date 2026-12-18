"""Read printed chart values and statistics cards from positioned PDF evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from functools import cached_property
from itertools import pairwise
from statistics import median

import pymupdf

from .digits import numeric_literal
from .infographics import TextSpan, _legend, _rgb, _same_color
from .resources import VOCABULARY, catalog
from .statistical_checks import literal_number
from .tables import matches_reported_change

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
_VISITOR_UNITS = {"مليون زائر": 1_000_000, "ألف زائر": 1_000, "million visitors": 1_000_000, "thousand visitors": 1_000}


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
    return bool(spans) and max(s.y for s in spans) - min(s.y for s in spans) < median(s.size for s in spans) * 0.65


def _pitch(spans: list[Span]) -> float:
    return median(b.x - a.x for a, b in pairwise(spans))


def _regular(spans: list[Span]) -> bool:
    if not _MIN_AXIS_LABELS <= len(spans) <= _MAX_AXIS_LABELS or not _same_band(spans):
        return False
    pitch = _pitch(spans)
    return pitch > 6 and all(pitch * 0.65 < b.x - a.x < pitch * 1.35 for a, b in pairwise(spans))


def _percentage_spans(spans: list[Span]) -> list[Span]:
    marks = [span for span in spans if span.text == "%"]
    return [span for span in spans if re.fullmatch(r"\d{1,3}(?:\.\d{1,4})?%?", span.text)
            and (span.text.endswith("%") or any(
                _same_color(span.color, mark.color) and abs(mark.y - span.y) < 0.6 * span.size
                and min(abs(mark.box.x0 - span.box.x1), abs(span.box.x0 - mark.box.x1)) < 0.5 * span.size for mark in marks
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
        and tick.x - ticks[i - 1].x < 0.65 * pitch
        and ticks[i + 1].x - tick.x < 0.65 * pitch
        and ticks[i + 1].x - ticks[i - 1].x > 0.75 * pitch
    )]
    if not _regular(ticks):
        return []
    sublabels = []
    for tick in ticks:
        nearby = [s for s in spans if s.text in _QUARTERS and 0 < s.y - tick.y < 2.2 * tick.size
                  and abs(s.x - tick.x) < _AXIS_GAP_FRACTION * pitch]
        if len(nearby) > 1:
            return []
        sublabels.append(_QUARTERS[nearby[0].text] if nearby else None)
    # One malformed label may be recovered from a repeated quarter sequence.
    phases = {(quarter - i - 1) % 4 for i, quarter in enumerate(sublabels) if quarter is not None}
    if len(phases) != 1 or sum(q is not None for q in sublabels) < 0.75 * len(ticks):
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
        if not min(group) - pitch * 0.6 <= year.x <= max(group) + pitch * 0.6:
            return []
    labels = []
    for i, tick in enumerate(ticks, phase):
        period = years[i // 4]
        labels.append(AxisLabel(f"{period.text}-Q{i % 4 + 1}", tick, period))
    return labels


def _filled_bar(rectangles: list[Rect], tick: Span, pitch: float) -> Rect | None:
    matches = [r for r in rectangles if r.height > 1 and 0.36 * pitch < r.width < 0.92 * pitch
               and abs((r.x0 + r.x1) / 2 - tick.x) < 0.36 * pitch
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
                    if color and len(color) == 3 and draw.get("fill_opacity") == 1 and box.width <= 16 and box.height <= 16:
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
        titles = [s for s in self.spans if box.y0 - min(42, box.height * 0.20) < s.y < top_value
                  and box.x0 < s.x < box.x1 and s.box.width > box.width * 0.22
                  and any(c.isalpha() for c in s.text) and "\ufffd" not in s.text]
        heading = title.strip().split("\n", 1)[0]
        title_box = None
        if sum(c.isalpha() for c in heading) < 5 or "\ufffd" in heading:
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
                         and abs(r.width - frame.width) < frame.width * 0.18
                         and abs(r.y0 - frame.y0) < min(r.height, frame.height) * 0.08]
            aligned = any(abs(r.height - frame.height) < frame.height * 0.12 for r in neighbors)
            tall = any(r.x1 < frame.x0 and r.height < frame.height * 0.66 for r in neighbors) and any(
                r.x0 > frame.x1 and r.height < frame.height * 0.66 for r in neighbors
            )
            if not aligned and not tall:
                continue
            members = [s for s in self.spans if frame.contains(pymupdf.Point(s.x, s.y))
                       and (s.box & frame).get_area() >= 0.70 * s.box.get_area()]
            if tall and legend is None:
                years = [TextSpan(s.box, s.text, s.color) for s in self.spans if _YEAR.fullmatch(s.text)]
                legend = _legend(years, self.swatches, self.bounds.height)
            facts = _card_comparison(frame, members, tall=tall, legend=legend or {}) or (_card_kpi(members) if aligned else [])
            if facts and not any(frame.intersects(other) for other, _ in cards):
                cards.append((frame, facts))
        if summary := self._visitor_summary():
            cards.append(summary)
        if occupancy := self._hotel_occupancy():
            cards.append(occupancy)
        return sorted(cards, key=lambda item: (round(item[0].y0, 1), -item[0].x0))

    def _visitor_summary(self) -> tuple[Rect, list[dict]] | None:
        """Read the two rounded visitor totals linked to a shared color legend."""
        spans = [s for s in self.spans if s.y < self.bounds.height / 3]
        units = [(s, _VISITOR_UNITS[key]) for s in spans if (key := " ".join(s.text.casefold().split())) in _VISITOR_UNITS]
        if len(units) != 2 or not _same_band([unit for unit, _ in units]):
            return None
        legend = _legend([TextSpan(s.box, s.text, s.color) for s in spans], self.swatches, self.bounds.height)
        if len(legend) != 2:
            return None
        years = {year.text for year in legend.values()}
        title = [s for s in spans if max(year.box.y1 for year in legend.values()) < s.y < min(u.y for u, _ in units)
                 and s.box.x0 < self.bounds.width / 2 < s.box.x1 and set(_YEAR_IN_TEXT.findall(s.text)) == years
                 and any(word in s.text.casefold() for word in ("visitor", "الزوار"))]
        if len(title) != 1:
            return None
        facts, amounts, numbers = [], [], []
        box = Rect()
        for unit, scale in units:
            periods = [year for shade, year in legend.items() if _same_color(unit.color, shade)]
            counts = [s for s in spans if s.number is not None and _same_color(s.color, unit.color)
                      and 0 < unit.y - s.y < 1.8 * s.size and unit.box.x0 < s.x < unit.box.x1]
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
        low = ((current - current_margin) / (prior + prior_margin) - 1) * 100
        high = ((current + current_margin) / (prior - prior_margin) - 1) * 100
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

    def _hotel_occupancy(self) -> tuple[Rect, list[dict]] | None:
        headers = [s for s in self.spans if s.y < self.bounds.height / 3]
        headings = [s for s in headers if "occupancy rate" in s.text.casefold() or re.search(r"نسبة\s+إ[شس]غال", s.text)]
        years = [s for s in headers if _YEAR.fullmatch(s.text)]
        if len(headings) != 1 or len(years) != 1:
            return None
        heading, year = headings[0], years[0]
        labels = sorted((s for s in self.spans if s.y > heading.y and (
            s.text.startswith("محافظة ") or "governorate" in s.text.casefold()
        )), key=lambda s: s.y)
        if len(labels) < 8:
            return None
        center = median(s.x for s in labels)
        if max(abs(s.x - center) for s in labels) > self.bounds.width * 0.12:
            return None
        numbers = [s for s in _percentage_spans(self.spans) if labels[0].y - s.size < s.y < labels[-1].y + s.size]
        if len(numbers) < len(labels):
            return None
        column = median(s.x for s in numbers)
        continuation = [s for s in headers if 0 < s.y - heading.y < 1.6 * heading.size and year.text in s.text]
        if year.text not in heading.text and len(continuation) != 1:
            return None
        context = [heading.text, *(s.text for s in continuation)]
        evidence = heading.box | year.box
        for span in continuation:
            evidence |= span.box
        facts = []
        markers = [s for s in self.spans if s.text == "*"]
        for label in labels:
            matches = [s for s in numbers if abs(s.y - label.y) < 0.53 * s.size and abs(s.x - column) < 1.9 * s.size]
            if len(matches) != 1:
                return None
            number = matches[0]
            value = Decimal(number.text.rstrip("%"))
            if not 0 <= value <= 100:
                return None
            marked = label.text.endswith("*") or any(
                abs(marker.y - label.y) < label.size and
                min(abs(marker.box.x1 - label.box.x0), abs(label.box.x1 - marker.box.x0)) < label.size for marker in markers
            )
            facts.append({**_fact(label, number, year.text, year.box), "value": str(value), "printed": f"{value}%",
                          "unit": "%", "context": context, **({"note_marker": "*"} if marked else {})})
            evidence |= label.box | number.box
        notes = [s for s in self.spans if s.y > labels[-1].y and s.text.startswith("*") and len(s.text) > 2]
        for note in notes:
            evidence |= note.box
            context.append(note.text)
        return (evidence, facts) if len({tuple(f["bbox"]) for f in facts}) == len(labels) else None


def _fact(label: Span, number: Span, period: str = "", period_box: Rect | None = None) -> dict:
    return {"label": label.text, "value": str(number.number), "printed": number.text, "period": period,
            "bbox": list(number.box), "label_bbox": list(label.box),
            **({"period_bbox": list(period_box)} if period_box is not None else {}), "method": "positioned_native"}


def _card_comparison(frame: Rect, spans: list[Span], *, tall: bool, legend: dict[int, TextSpan]) -> list[dict]:
    titles = sorted((s for s in spans if s.y - frame.y0 < frame.height * 0.22
                     and sum(c.isalpha() for c in s.text) >= 7), key=lambda s: (s.y, s.x))
    years = [s for s in spans if _YEAR.fullmatch(s.text)]
    if not 1 <= len(titles) <= 3:
        return []
    if any(b.y - a.y > 2.1 * max(a.size, b.size) for a, b in pairwise(titles)):
        return []
    title = Span(" ".join(s.text for s in titles), Rect(titles[0].box), titles[0].size)
    for span in titles[1:]:
        title.box.include_rect(span.box)
    facts = []
    numbers = [s for s in spans if s.number is not None and not _YEAR.fullmatch(s.text) and "%" not in s.text]
    if len(years) == 2 and years[0].text != years[1].text:
        for year in sorted(years, key=lambda s: s.y):
            values = [s for s in numbers if abs(s.y - year.y) < 0.55 * year.size and s.size > 1.1 * year.size
                      and year.size < abs(year.x - s.x) < frame.width * 0.53]
            if len(values) != 1:
                return []
            facts.append(_fact(title, values[0], year.text, year.box))
    elif tall and not years and len(legend) == 2:
        for color, year in legend.items():
            values = [s for s in numbers if s.y > frame.y0 + 0.76 * frame.height and _same_color(s.color, color)]
            if len(values) != 1:
                return []
            facts.append({**_fact(title, values[0], year.text, year.box), "method": "positioned_legend"})
    if len(facts) != 2 or facts[0]["bbox"] == facts[1]["bbox"]:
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
                abs(other.y - span.y) <= 0.5 * span.size
                and min(abs(other.box.x1 - span.box.x0), abs(span.box.x1 - other.box.x0)) <= span.size * 0.7
                or tall and abs(other.x - span.x) < span.size * 0.55 and 0 < other.y - span.y < 1.7 * span.size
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
    labels = [s for s in spans if sum(c.isalpha() for c in s.text) >= 7 and "\ufffd" not in s.text]
    if len(labels) < 2:
        return []
    values = [s for s in spans if s.number is not None and s.size >= 1.8 * median(t.size for t in labels)]
    if len(values) != 1:
        return []
    value = values[0]
    lower = sorted((s for s in labels if s.y > value.y), key=lambda s: s.y)
    if len(lower) < 2:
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
            if len(suffix) >= 4 and all(c.isalpha() or c.isspace() for c in suffix):
                lines.append(suffix)
        break
    if not lines:
        return []
    label = Span(" ".join(lines), description, lower[0].size)
    return [_fact(label, value, period, period_box)]
