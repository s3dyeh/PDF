"""Validate two-period comparisons against the printed legend and value positions."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

import pymupdf

from .book import search_key
from .defaults import RGB_CHANNEL_COUNT, RGB_WHITE
from .infographics import TextSpan, _legend, _rgb, _same_color
from .positioned_visual import PositionedVisual, Span
from .statistical_checks import literal_number

# Extraction tolerances and evidence requirements.
_COMPARISON_PERIOD_COUNT = 2
_COMPARISON_COLOR_COUNT = 2
_PERCENT_MARK_SEARCH_WIDTH_EM = 2.5
_PERCENT_MARK_SEARCH_HEIGHT_EM = 1.2
_MIN_COMPARISON_STRIP_HEIGHT_EM = 3.5
_COMPARISON_NEIGHBOR_DISTANCE_RATIO = 0.70


Record = dict[str, Any]
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_RATE = re.compile(r"(?P<direction>انخفاض|ارتفاع|decrease|increase|[↓↑▼▲+\-])?\s*(?P<value>\d+(?:\.\d+)?)\s*[%٪]", re.I)
_CARD = (["المؤشر", "القيمة", "الوحدة", "الفترة", "المقارنة"], ["indicator", "value", "unit", "period", "comparison"])
_CHANGE = {"التغير", "التغيير", "نسبة التغير", "change", "change (%)", "% change", "الاتجاه", "direction"}


def _card_pairs(panel: Record) -> Record | None:
    """Pivot explicitly dated cards. Never infer the previous year or a missing total."""
    headers = [h.strip().casefold() for h in panel["headers"]]
    if headers not in _CARD:
        return None
    pairs: dict[tuple[str, str], dict[str, str]] = {}
    changes = {}
    for name, value, unit, period, comparison in panel["rows"]:
        years = _YEAR.findall(period)
        if len(years) != 1 or literal_number(value) is None or not _words(period) <= _words(panel["title"]):
            return None
        key = name, unit
        values = pairs.setdefault(key, {})
        if years[0] in values:
            return None
        values[years[0]] = value
        if not comparison:
            continue
        if key in changes:
            return None
        prior, sep, change = comparison.replace("؛", ";").rpartition(";")
        if sep:
            match = re.fullmatch(r"[^\d:]*((?:19|20)\d{2})\s*:\s*([\d,.]+)\s*(.*?)\s*", prior)
            if (not match or match[1] in values or literal_number(match[2]) is None
                    or not _words(prior.split(":")[0]) <= _words(panel["title"])):
                return None
            if match[3] and search_key(match[3]) != search_key(unit):
                return None
            values[match[1]] = match[2]
        if not _RATE.fullmatch(change.strip()):
            return None
        changes[key] = change.strip()
    periods = sorted({year for values in pairs.values() for year in values}, reverse=True)
    if len(periods) != _COMPARISON_PERIOD_COUNT or any(len(v) != _COMPARISON_PERIOD_COUNT for v in pairs.values()):
        return None
    labels = ["التغير"] if headers == _CARD[0] else ["Change"]
    rows = []
    for (name, unit), values in pairs.items():
        label = f"{name} ({unit})" if unit and name.casefold() != unit.casefold() else name
        rows.append([label, *[values[y] for y in periods], *([changes.get((name, unit), "")] if changes else [])])
    return {**panel, "headers": [panel["headers"][0], *periods, *(labels if changes else [])], "rows": rows}


def _words(text: str) -> set[str]:
    text = search_key(text).replace("ـ", "").translate(str.maketrans("أإآىة", "ااايه"))
    # Subset Arabic fonts can reverse the lam-alef ligature inside words.
    text = re.sub(r"(?<=[ء-ي])ال(?=[ء-ي])", "لا", text)
    return set(re.findall(r"[^\W\d_]+", text)) - {"of", "the", "on", "and"}


def _label_present(label: str, spans: list[Span]) -> bool:
    expected = _words(label)
    actual = _words(" ".join(s.text for s in spans))
    return bool(expected) and expected <= actual


def _rate(text: str, new: Decimal, old: Decimal, local: list[Span]) -> str | None:
    """Validate direction, printed magnitude and rounding intervals of both inputs."""
    match = _RATE.fullmatch(text.strip())
    if not match or old <= 0:
        return None
    magnitude = Decimal(match["value"])
    direction = (match["direction"] or "").casefold()
    down = direction in {"انخفاض", "decrease", "↓", "▼", "-"}
    if direction and (down != (new < old) or new == old and magnitude):
        return None
    if not any(s.number == magnitude and ("%" in s.text or any(
        m.text in {"%", "٪"} and abs(m.x - s.x) <= _PERCENT_MARK_SEARCH_WIDTH_EM * s.size and abs(m.y - s.y) <= _PERCENT_MARK_SEARCH_HEIGHT_EM * s.size
        for m in local
    )) for s in local):
        return None
    rounding = sum(Decimal("0.5").scaleb(x.as_tuple().exponent) for x in (new, old) if x.as_tuple().exponent < 0)
    if abs(abs(new - old) - old * magnitude / 100) > rounding + old * Decimal("0.005").scaleb(magnitude.as_tuple().exponent):
        return None
    return ("-" if down else "") + match["value"] + "%"


class ComparisonVerifier:
    """Resolve values by text colour or the coloured bar directly behind white digits."""

    def __init__(self, visual: PositionedVisual) -> None:
        self.spans = visual.spans
        legend = _legend([TextSpan(s.box, s.text, s.color) for s in self.spans], visual.swatches, visual.bounds.height)
        self.colors = {s.text: color for color, s in legend.items()}
        self.bars = []
        if self.colors:
            for draw in visual.page.get_cdrawings():
                fill = draw.get("fill")
                if fill and len(fill) == RGB_CHANNEL_COUNT and draw.get("fill_opacity") == 1:
                    self.bars.append((pymupdf.Rect(draw["rect"]), _rgb(fill)))

    def _year(self, span: Span) -> str | None:
        color = span.color
        if color == RGB_WHITE:
            point = pymupdf.Point(span.x, span.y)
            color = next((c for b, c in reversed(self.bars) if b.contains(point)), color)
        return next((y for y, c in self.colors.items() if _same_color(c, color)), None)

    def applies(self, panel: Record) -> bool:
        grid = _card_pairs(panel) or panel
        return (len(self.colors) == _COMPARISON_COLOR_COUNT and len(grid["headers"]) in (3, 4)
                and all(grid["headers"].count(y) == 1 for y in self.colors)
                and sum(h not in self.colors and h.strip().casefold() not in _CHANGE for h in grid["headers"]) == 1)

    def check(self, panel: Record, box: pymupdf.Rect) -> Record | None:
        if len(self.colors) != _COMPARISON_COLOR_COUNT:
            return None
        card = _card_pairs(panel)
        grid = card or panel
        headers = grid["headers"]
        periods = sorted(self.colors, reverse=True)
        if any(headers.count(y) != 1 for y in periods):
            return None
        years = [headers.index(y) for y in periods]
        labels = [i for i, h in enumerate(headers) if i not in years and h.strip().casefold() not in _CHANGE]
        if len(labels) != 1 or len(headers) not in (3, 4):
            return None
        category = labels[0]
        change = next((i for i in range(len(headers)) if i not in years and i != category), None)
        local = [s for s in self.spans if box.contains(pymupdf.Point(s.x, s.y))]
        anchors = []
        rows = [row.copy() for row in grid["rows"]]
        pending = []
        used = set()
        for i, row in enumerate(rows):
            pair = []
            for year, col in zip(periods, years, strict=True):
                value = literal_number(row[col])
                matches = [s for s in local if s.number == value and self._year(s) == year] if value is not None else []
                if len(matches) == 1 and tuple(matches[0].box) not in used:
                    pair.append(matches[0])
                    used.add(tuple(matches[0].box))
                else:
                    pending.append({"row": i + 1, "column": col, "value": row[col]})
                    row[col] = ""
            if not pair:
                return None
            if len(pair) == 1:
                # Only the confirmed year can anchor this label. Do not release a
                # percentage when either operand could not be verified.
                pair.append(pair[0])
                if change is not None and row[change]:
                    pending.append({"row": i + 1, "column": change, "value": row[change]})
                    row[change] = ""
            a, b = pair
            if abs(a.x - b.x) > max(a.size, b.size) * 2 and abs(a.y - b.y) > max(a.size, b.size):
                return None
            anchors.append(pair)
        notes = grid.get("notes", [])
        # A single explicit total change can occur in a note of a table with a total row.
        if not pending and change is None and len(rows) > 1 and len(notes) == 1 and re.match(r"^total\b[^:]*:", notes[0], re.I):
            match = _RATE.search(notes[0])
            if match and all(sum(pair[k].number for pair in anchors[1:]) == anchors[0][k].number for k in (0, 1)):
                change = len(headers)
                headers = [*headers, "Change"]
                for row in rows:
                    row.append("")
                rows[0][change] = match[0]
        for i, (row, (a, b)) in enumerate(zip(rows, anchors, strict=True)):
            x, y = (a.x + b.x) / 2, (a.y + b.y) / 2
            # Avoid assigning a label from the next column to an adjacent pair.
            others = [abs(x - (u.x + v.x) / 2) for j, (u, v) in enumerate(anchors)
                      if j != i and abs(y - (u.y + v.y) / 2) < 2 * a.size]
            height = a.size if abs(a.y - b.y) < a.size else max(_MIN_COMPARISON_STRIP_HEIGHT_EM * a.size, abs(a.y - b.y) / 2 + a.size)
            band = [s for s in local if abs(s.y - y) <= height
                    and (not others or abs(s.x - x) < min(others) * _COMPARISON_NEIGHBOR_DISTANCE_RATIO)]
            above = [s for s in local if abs(s.x - x) <= 3 * a.size and 0 < min(a.y, b.y) - s.y < 6 * a.size]
            nearby = local if card and len(rows) == 1 else band
            if not (_label_present(row[category], nearby)
                    or abs(a.x - b.x) < 2 * a.size and _label_present(row[category], above)):
                return None
            if change is None or not row[change]:
                continue
            text = row[change].strip()
            if text in {"↑", "↓", "▲", "▼"} and a.number != b.number and (text in {"↑", "▲"}) == (a.number > b.number):
                continue
            verified = _rate(text, a.number, b.number, local if i == 0 and change == len(grid["headers"]) else nearby)
            if not verified:
                pending.append({"row": i + 1, "column": change, "value": text})
            row[change] = verified or ""
        if change == len(grid["headers"]) and rows[0][change]:
            rows[0][category] = notes[0].split(":")[0].strip()
            notes = []
        return {**grid, "headers": headers, "rows": rows, "notes": notes, "pending_cells": pending}
