"""Recover printed labels and calibrated geometry of vector charts, including rotated pages."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP
from itertools import pairwise
from statistics import linear_regression, median
from typing import TYPE_CHECKING

import pymupdf

from . import defaults
from .book import search_key
from .digits import numeric_literal
from .layout import Region
from .ligatures import numeric_words
from .resources import YEAR_PATTERN, catalog
from .semantic_facts import monetary_unit, printed_currency, scale_divisors
from .statistical_checks import literal_number

# Extraction tolerances and evidence requirements.
_MIN_SCALED_POINT_MATCHES = 2
_DUAL_AXIS_SERIES_COUNT = 2
_MIN_CHART_CANDIDATE_COLUMNS = 2
_AXIS_EDGE_TOLERANCE_POINTS = 2
_MIN_LINEAR_POLYGON_SEGMENTS = 4
_MIN_BAR_SWATCH_SIZE_POINTS = 2
_PAIRED_BAR_SERIES_COUNT = 2
_MAX_BAR_KEY_BASELINE_DELTA_POINTS = 2
_MIN_PIE_SECTOR_PATH_SEGMENTS = 3
_MIN_PIE_SECTOR_COUNT = 2
_MIN_LINE_CHART_VERTICAL_RANGE_POINTS = 2
_MIN_CHART_SEQUENCE_LENGTH = 3
_CHART_BAND_BASELINE_TOLERANCE_POINTS = 3
_MIN_CHART_GRID_PITCH_POINTS = 3
_MIN_LINE_CHART_POINTS = 4
_MIN_AXIS_LABEL_SEPARATION_POINTS = 4
_MIN_BAR_CHART_GRID_LINES = 4
_MIN_LEGEND_SWATCH_SEPARATION_POINTS = 4
_MAX_LEGEND_SWATCH_BASELINE_DELTA_POINTS = 5
_MAX_LEGEND_WORD_BASELINE_DELTA_POINTS = 5

_CAPTION_VERTICAL_OVERLAP_POINTS = 3
_CAPTION_VERTICAL_GAP_POINTS = 8


_PIE_SIDE_PADDING = 15
_PIE_TOP_PADDING = 76
_PIE_BOTTOM_PADDING = 9

_MAX_AXIS_ERROR = 1.6
_MAX_MEDIAN_AXIS_ERROR = 0.9
_PRINTED_VALUE_TOLERANCE = 0.0001
_MAX_CONFLICT_FRACTION = 0.3
_MIN_TICK_OFFSET_RATIO = 0.36
_MAX_TICK_OFFSET_RATIO = 2.4
_TICK_SEARCH_ABOVE = 390
_TICK_SEARCH_BELOW = 65
_MAX_TICK_CANDIDATES = 90
_TICK_VALUE_TOLERANCE = 1e-6
_MIN_SLOPE = 1e-10
_MIN_BASELINE_RADIUS = 35
_BASELINE_GAP_RATIO = 0.5
_MIN_YEAR_LABELS = 4
_MAX_YEAR_LABELS = 50
_MIN_YEAR_GAP = 7
_MAX_YEAR_GAP_RATIO = 1.25
_GRID_LINE_TOLERANCE = 0.15
_GRID_TOP_MARGIN = 32
_MAX_BAR_WIDTH_RATIO = 0.92
_MIN_BAR_HEIGHT = 0.3
_BAR_TOP_MARGIN = 25
_BAR_CENTER_TOLERANCE = 0.47
_MAX_MARKER_RADIUS = 12
_MARKER_GAP_RATIO = 0.28
_MIN_POINT_RADIUS = 2.5
_POINT_GAP_RATIO = 0.11
_STACK_TOLERANCE = 0.7
_DUPLICATE_X_TOLERANCE = 3
_DUPLICATE_Y_TOLERANCE = 0.45
_LABEL_GAP_RATIO = 0.18
_MAX_LABEL_OFFSET_X = 14
_MAX_LABEL_OFFSET_Y = 18
_PROJECTED_VALUE_TOLERANCE = 1.7
_GRID_PITCH_TOLERANCE = 0.5
_LEGEND_BOTTOM_MARGIN = 58
_MIN_LINE_SWATCH_WIDTH = 6
_MAX_LINE_SWATCH_WIDTH = 36
_MAX_LINE_SWATCH_HEIGHT = 0.6
_MAX_BAR_SWATCH_WIDTH = 26
_MAX_BAR_SWATCH_HEIGHT = 9
_LEGEND_LABEL_GAP = 14
_MAX_LEGEND_WORD_GAP = 18
_MIN_WORD_GAP = 0.35
_WORD_GAP_RATIO = 0.06
_BASELINE_MARGIN = 42
_PLOT_BOTTOM_MARGIN = 14
_SWATCH_MARGIN = 11
_PAGE_FOOT_LIMIT = 0.943
_LEFT_MARGIN = 85
_TOP_MARGIN = 47
_RIGHT_MARGIN = 63
_FRAME_MAX_AREA_RATIO = 0.65
_FRAME_INNER_RATIO = 1.2
_MIN_PIE_RADIUS = 18
_CENTER_TOLERANCE_RATIO = 0.32
_RADIUS_TOLERANCE_RATIO = 0.18
_PIE_LABEL_RADIUS_RATIO = 2.35
_PIE_TEXT_TOLERANCE = 10
_ARC_MATCH_TOLERANCE = 0.65
_ESTIMATE_TOLERANCE = 1.5
_PLOT_ROW_HEIGHT = 30
_MIN_PLOT_COVERAGE = 0.85
_MIN_PLOT_REGION_OVERLAP = 0.52

if TYPE_CHECKING:
    from .pdf import Table

Rect = pymupdf.Rect
_PERCENT = re.compile(r"([-−]?\d+(?:[.٫]\d+)?)\s*[%٪]")
_YEAR = re.compile(YEAR_PATTERN)


# Extraction labels are part of the indexed evidence, independent of UI language.
_CHART_LABELS = catalog("ar")


def _series_label(kind: str, ordinal: int) -> str:
    key = "evidence.line" if kind == "line" else "evidence.bars"
    return f"{_CHART_LABELS[key]} {ordinal}"


def _matches_axis(errors: list[float]) -> bool:
    """Bound both the worst point and the typical distance from the plotted axis."""
    return max(errors) < _MAX_AXIS_ERROR and median(errors) < _MAX_MEDIAN_AXIS_ERROR


def _value(text: str) -> float | None:
    s = numeric_literal(search_key(text)).strip("%")
    if not re.fullmatch(r"[+-]?(?:\d{1,15}|\d{1,3}(?:,\d{3}){1,4})(?:\.\d{1,9})?", s):
        return None
    return float(s.replace(",", ""))


def chart_period(text: str) -> str | None:
    """Keep academic year pairs intact, including superscript note markers."""
    label = re.sub(r"^(?:\(\d+\)|⁽[⁰¹²³⁴⁵⁶⁷⁸⁹]+⁾)|⁽[⁰¹²³⁴⁵⁶⁷⁸⁹]+⁾$", "", text.strip())
    if re.fullmatch(r"\d{2,4}/\d{2,4}", label):
        return label
    return None


def _legend_matches(series: dict, name: str) -> bool:
    label = series.get("legend", {}).get("label", "")
    key = re.sub(r"[\W_]+", "", search_key(name))
    return bool(key) and any(re.sub(r"[\W_]+", "", search_key(s)) == key for s in label.split("/"))


def _scaled_matches(series: list[dict], candidates: list, divisor: int) -> list:
    """Require a common scale, full named traces and compatible printed labels."""
    matches = []
    for line in series:
        if len(line.get("axes", [])) != 1 or len(line["points"]) < _MIN_LINE_CHART_POINTS:
            return []
        axis = line["axes"][0]
        options = []
        for name, values in candidates:
            if not _legend_matches(line, name):
                continue
            raw = [literal_number(v) for v, _, _ in values]
            if any(v is None for v in raw):
                continue
            amounts = [v / divisor for v in raw]
            errors = [
                abs(axis["origin"] + axis["slope"] * float(v) - p[1])
                for v, p in zip(amounts, line["points"], strict=True)
            ]
            if not _matches_axis(errors):
                continue
            printed = line.get("printed")
            if printed and any(
                literal_number(s) is None or v.quantize(literal_number(s), rounding=ROUND_HALF_UP) != literal_number(s)
                for v, s in zip(amounts, printed, strict=True)
            ):
                continue
            options.append((name, values, axis))
        if len(options) != 1:
            return []
        matches.append(options[0])
    if len({m[0] for m in matches}) < _MIN_SCALED_POINT_MATCHES or len({key for _, values, _ in matches for _, key, _ in values}) != 1:
        return []
    return matches


@dataclass
class Plot:
    box: Rect
    kind: str
    labels: list[str]
    series: list[dict] = field(default_factory=list)
    exact: list[list[str]] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    printed_unit: str = ""
    page_number: int | None = None

    def metadata(self) -> dict:
        return {"kind": self.kind, "categories": self.labels, "series": self.series}

    def reconcile(self, tables: list[Table]) -> None:
        if self.kind == "pie":
            return
        candidates = _candidates(tables, self.labels)
        same_page = [t for t in tables if t.page_number == self.page_number and t.bbox and t.bbox[3] <= self.box.y0]
        scaled = []
        if unit := monetary_unit(self.printed_unit):
            local = _candidates(same_page, self.labels)
            alternatives = [
                (divisor, matched) for divisor in scale_divisors(unit)
                if (matched := _scaled_matches(self.series, local, divisor))
            ]
            if len(alternatives) == 1:
                divisor, scaled = alternatives[0]
        found = {}
        used = set()
        for index, series in enumerate(self.series):
            options = []
            for scale in series["axes"] + series.pop("grid_axes", []):
                for name, values in candidates:
                    errors = [
                        abs(scale["origin"] + scale["slope"] * _value(v) - point[1])
                        for (v, _, _), point in zip(values, series["points"], strict=True)
                    ]
                    if _matches_axis(errors) and not any(option[1] == values for option in options):
                        options.append((name, values, scale))
            if series.get("printed"):
                options = [
                    o
                    for o in options
                    if all(
                        math.isclose(_value(v), _value(p), abs_tol=_PRINTED_VALUE_TOLERANCE)
                        for (v, _, _), p in zip(o[1], series["printed"], strict=True)
                    )
                ]
            if scaled and not options:
                options = [scaled[index]]
                series.update(source_unit=self.printed_unit, source_divisor=divisor)
            if len(options) == 1:
                name, values, axis = options[0]
                if series.get("source_unit"):
                    name = f"{series['legend']['label']} ({series['source_unit']})"
                if sum(n == name for n, _ in candidates) > 1 and series.get("legend"):
                    name = series["legend"]["label"] + " / " + name
                used.add(axis["side"])
                if axis.get("grid"):
                    series.update(axis_warning=catalog("en")["evidence.tick_mismatch"], requires_review=True)
                series.update(
                    axis=axis["side"],
                    method="source_table",
                    label=name,
                    values=[v for v, _, _ in values],
                    sources=[{"locator": key, "row": i} for _, key, i in values],
                )
                found.update({key: True for _, key, _ in values})
            elif series.get("printed"):
                series.update(method="printed_labels", values=series["printed"])
        self.sources = list(found)
        for line in self.series:
            axes = line.pop("axes")
            if "method" in line:
                continue
            options = axes if len(axes) == 1 else [a for a in axes if a["side"] not in used]
            line.update(method="unresolved", requires_review=True)
            if len(options) != 1 or len(axes) > 1 and len(self.series) != _DUAL_AXIS_SERIES_COUNT:
                continue
            axis = options[0]
            # Report geometry separately. These are not exact table cells.
            estimates = [(point[1] - axis["origin"]) / axis["slope"] for point in line["points"]]
            tolerance = abs(_MAX_AXIS_ERROR / axis["slope"])
            if not all(axis["min"] - tolerance <= v <= axis["max"] + tolerance for v in estimates):
                continue
            line.update(
                method="geometry",
                axis=axis["side"],
                estimates=[round(v, 2) for v in estimates],
                resolution=round(tolerance, 3),
            )
            close = []
            for name, values in candidates:
                conflicts = [
                    i
                    for i, ((raw, _, _), v) in enumerate(zip(values, estimates, strict=True))
                    if abs(_value(raw) - v) > tolerance
                ]
                if conflicts and len(conflicts) <= len(values) * _MAX_CONFLICT_FRACTION:
                    close.append((name, values, conflicts))
            if len(close) == 1:
                name, values, conflicts = close[0]
                line["possible_label"] = name
                line["discrepancies"] = [
                    {
                        "category": self.labels[i],
                        "table": values[i][0],
                        "estimate": round(estimates[i], 2),
                        "locator": values[i][1],
                        "row": values[i][2],
                    }
                    for i in conflicts
                ]
        exact = [s for s in self.series if s.get("method") in {"source_table", "printed_labels"}]
        if exact:
            self.exact = [[_CHART_LABELS["evidence.year_bilingual"], *[s["label"] for s in exact]]]
            self.exact.extend([year, *[s["values"][i] for s in exact]] for i, year in enumerate(self.labels))


def _candidates(tables: list[Table], years: list[str]) -> list:
    data = defaultdict(lambda: defaultdict(set))
    names = {}
    for t in tables:
        if t.requires_review or not t.cells:
            continue
        for header in t.cells[: t.header_row_count]:
            columns = []
            for i, h in enumerate(header):
                period = chart_period(h)
                if period:
                    columns.append((i, period))
                elif m := _YEAR.search(search_key(h)):
                    columns.append((i, m[0]))
            if len(columns) < _MIN_CHART_CANDIDATE_COLUMNS:
                continue
            occurrences = Counter()
            for row_num, row in enumerate(t.cells[t.header_row_count :], t.header_row_count + 1):
                title = row[0].strip(" -") or row[-1].strip(" -")
                label = re.sub(r"[\W_]+", "", search_key(title))
                if not label:
                    continue
                occurrences[label] += 1
                key = (label, occurrences[label])
                # Adjacent panels with the same column axis may repeat metric names.
                section = t.cells[t.header_row_count][0] if t.header_row_count < len(t.cells) and t.cells[t.header_row_count] else ""
                if section and not any(t.cells[t.header_row_count][1:-1]) and any(
                    other is not t and other.page_number == t.page_number
                    and other.header_row_count < len(other.cells) and other.cells[other.header_row_count]
                    and other.cells[:other.header_row_count] == t.cells[:t.header_row_count]
                    and other.cells[other.header_row_count][0] != section
                    and not any(other.cells[other.header_row_count][1:-1])
                    for other in tables if not other.requires_review
                ):
                    key = (label, occurrences[label], search_key(section))
                    title = section.split("(")[0].strip() + " / " + title
                names.setdefault(key, title)
                for i, year in columns:
                    if i < len(row) and _value(row[i]) is not None:
                        data[key][year].add((row[i], t.locator, row_num))
    return [
        (names[k], [next(iter(row[y])) for y in years])
        for k, row in data.items()
        if all(len(row.get(y, ())) == 1 for y in years)
    ]


def _axes(numbers: list, xs: list[float], baseline: float, gap: float) -> list[dict]:
    result = []
    for side, left in (("left", True), ("right", False)):
        groups = defaultdict(list)
        for x, y, v, raw, box in numbers:
            delta = xs[0] - x if left else x - xs[-1]
            if (
                not _MIN_TICK_OFFSET_RATIO * gap < delta < _MAX_TICK_OFFSET_RATIO * gap
                or not baseline - _TICK_SEARCH_ABOVE < y < baseline + _TICK_SEARCH_BELOW
            ):
                continue
            for align, edge in enumerate((box.x1, box.x0, x)):
                key = next((k for k in groups if k[0] == align and abs(k[1] - edge) < _AXIS_EDGE_TOLERANCE_POINTS), (align, edge))
                groups[key].append((v, y))
        choices = []
        for ticks in groups.values():
            ticks = sorted(set(ticks), key=lambda p: p[1])
            if len(ticks) > _MAX_TICK_CANDIDATES:
                continue
            for i in range(len(ticks) - 2):
                a, b = ticks[i : i + 2]
                if a[0] <= b[0] or b[1] - a[1] < _MIN_AXIS_LABEL_SEPARATION_POINTS:
                    continue
                seq = [a, b]
                for pt in ticks[i + 2 :]:
                    if abs(pt[1] - seq[-1][1] - (b[1] - a[1])) > _MAX_AXIS_ERROR or not math.isclose(
                        seq[-1][0] - pt[0], a[0] - b[0], abs_tol=_TICK_VALUE_TOLERANCE
                    ):
                        break
                    seq.append(pt)
                if len(seq) < _MIN_CHART_SEQUENCE_LENGTH:
                    continue
                slope, zero = linear_regression([p[0] for p in seq], [p[1] for p in seq])
                if abs(slope) < _MIN_SLOPE or min(abs(baseline - zero), abs(baseline - seq[-1][1])) > max(
                    _MIN_BASELINE_RADIUS, gap * _BASELINE_GAP_RATIO
                ):
                    continue
                choices.append(
                    (
                        len(seq),
                        dict(
                            side=side,
                            slope=slope,
                            step=a[0] - b[0],
                            origin=zero,
                            min=seq[-1][0],
                            max=a[0],
                            top=seq[0][1],
                            bottom=seq[-1][1],
                        ),
                    )
                )
        if choices:
            result.append(max(choices, key=lambda p: p[0])[1])
    return result


def _cartesian(page: pymupdf.Page, shapes: list, words: list) -> list[Plot]:
    numbers = []
    bands = []
    for box, text in sorted(words, key=lambda pair: pair[0].y0):
        text = re.sub(r"^\(\d+\)(?=" + YEAR_PATTERN + r"$)", "", search_key(text))
        value = _value(text)
        if re.fullmatch(r"\d{2,4}/\d{2,4}", text):
            value = 0
            fiscal = True
        else:
            fiscal = False
        if value is None:
            continue
        x, y = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
        if fiscal or _YEAR.fullmatch(search_key(text)):
            if not bands or abs(y - bands[-1][0][1]) > _CHART_BAND_BASELINE_TOLERANCE_POINTS:
                bands.append([])
            bands[-1].append((x, y, search_key(text)))
        numbers.append((x, y, value, text, box))
    plots = []
    matrix = page.rotation_matrix
    for band in bands:
        if not _MIN_YEAR_LABELS <= len(band) <= _MAX_YEAR_LABELS:
            continue
        band.sort()
        xs = [x for x, _, _ in band]
        years = [v for _, _, v in band]
        gaps = [b - a for a, b in pairwise(xs)]
        if min(gaps) < _MIN_YEAR_GAP or max(gaps) > min(gaps) * _MAX_YEAR_GAP_RATIO or len(set(years)) != len(years):
            continue
        gap = median(gaps)
        baseline = median(y for _, y, _ in band)
        axes = _axes(numbers, xs, baseline, gap)
        if not axes:
            continue
        top = min(a["top"] for a in axes)
        bottom = max(a["bottom"] for a in axes)
        groups = defaultdict(dict)
        grid_lines = set()
        floating = []
        bases = {}
        for shape in shapes:
            items = shape["items"]
            if len(items) >= _MIN_LINEAR_POLYGON_SEGMENTS and all(cmd[0] == "l" for cmd in items):
                for _, a, b in items:
                    a, b = a * matrix, b * matrix
                    if (
                        abs(a.y - b.y) < _GRID_LINE_TOLERANCE
                        and abs(a.x - b.x) > xs[-1] - xs[0] - 1
                        and top - _GRID_TOP_MARGIN <= a.y < baseline
                    ):
                        grid_lines.add(round(a.y, 2))
            bars = [cmd[1] * matrix for cmd in items if cmd[0] == "re" and shape["fill"]]
            if bars:
                for rect in bars:
                    cx = (rect.x0 + rect.x1) / 2
                    if (
                        not 1 < rect.width < gap * _MAX_BAR_WIDTH_RATIO
                        or rect.height < _MIN_BAR_HEIGHT
                        or rect.y0 < top - _BAR_TOP_MARGIN
                        or rect.y0 >= baseline - 1
                    ):
                        continue
                    k = min(range(len(xs)), key=lambda i: abs(cx - xs[i]))
                    if abs(cx - xs[k]) > gap * _BAR_CENTER_TOLERANCE:
                        continue
                    if min(min(abs(rect.y1 - axis["origin"]), abs(rect.y1 - axis["bottom"])) for axis in axes) > max(
                        3, min(_MAX_MARKER_RADIUS, gap * _MARKER_GAP_RATIO)
                    ):
                        floating.append((rect, k, shape["fill"]))
                        continue
                    groups[("bar", shape["fill"])][k] = (cx, rect.y0)
                    bases[(shape["fill"], k)] = rect.y1
            if shape["color"] and len(items) >= len(xs) - 1 and all(cmd[0] in {"l", "c"} for cmd in items):
                points = [pt * matrix for cmd in items for pt in (cmd[1], cmd[-1])]
                for pt in points:
                    k = min(range(len(xs)), key=lambda i: abs(pt.x - xs[i]))
                    if (
                        abs(xs[k] - pt.x) < max(_MIN_POINT_RADIUS, gap * _POINT_GAP_RATIO)
                        and top - 3 <= pt.y <= bottom + 3
                    ):
                        groups[("line", shape["color"])][k] = (pt.x, pt.y)
        # Follow stacked segments up from bars with a known zero baseline.
        if len(axes) == 1 and axes[0]["min"] == 0:
            ends = {(k, round(x)): y for (kind, _), pts in groups.items() if kind == "bar" for k, (x, y) in pts.items()}
            for rect, k, color in sorted(floating, key=lambda entry: -entry[0].y1):
                x = (rect.x0 + rect.x1) / 2
                if abs(ends.get((k, round(x)), math.inf) - rect.y1) < _STACK_TOLERANCE:
                    groups[("stack", color)][k] = (x, axes[0]["origin"] - rect.height)
                    ends[k, round(x)] = rect.y0
        series = []
        for (kind, color), items in groups.items():
            if len(items) != len(xs):
                continue
            points = [items[i] for i in range(len(xs))]
            if kind == "line" and max(y for x, y in points) - min(y for x, y in points) < _MIN_LINE_CHART_VERTICAL_RANGE_POINTS:
                continue
            if any(
                all(
                    abs(x - xx) < _DUPLICATE_X_TOLERANCE and abs(y - yy) < _DUPLICATE_Y_TOLERANCE
                    for (x, y), (xx, yy) in zip(points, s["points"], strict=True)
                )
                for s in series
            ):
                continue
            printed = []
            for x, y in points:
                hits = [
                    raw
                    for tx, ty, value, raw, b in numbers
                    if abs(tx - x) < min(gap * _LABEL_GAP_RATIO, _MAX_LABEL_OFFSET_X)
                    and abs(ty - y) < _MAX_LABEL_OFFSET_Y
                    and not _YEAR.fullmatch(search_key(raw))
                    and any(abs(value * a["slope"] + a["origin"] - y) < _PROJECTED_VALUE_TOLERANCE for a in axes)
                ]
                if len(hits) == 1:
                    printed.append(hits[0])
            grid_axes = []
            if len(grid_lines) >= _MIN_BAR_CHART_GRID_LINES and kind == "bar" and len(axes) == 1 and axes[0]["min"] == 0:
                origin = median(bases[color, i] for i in range(len(xs)))
                distances = [b - a for a, b in pairwise(sorted(grid_lines | {origin}))]
                pitch = median(distances)
                if pitch > _MIN_CHART_GRID_PITCH_POINTS and all(abs(d - pitch) < _GRID_PITCH_TOLERANCE for d in distances):
                    grid_axes.append(dict(axes[0], origin=origin, slope=-pitch / axes[0]["step"], grid=True))
            label = _series_label(kind, len(series) + 1)
            series.append(
                dict(
                    kind=kind,
                    color=list(color),
                    points=[list(point) for point in points],
                    axes=axes,
                    grid_axes=grid_axes,
                    label=label,
                    printed=printed if len(printed) == len(xs) else [],
                )
            )
        if not series:
            continue
        # Line keys use a short stroke, often overlaid with a marker.
        # Match the stroke color, never the order in which paths were drawn.
        swatches = []
        for shape in shapes:
            r = shape["rect"] * matrix
            if not baseline + 4 < r.y0 < baseline + _LEGEND_BOTTOM_MARGIN or not xs[0] - gap < r.x0 < xs[-1] + gap:
                continue
            if (
                shape["color"]
                and _MIN_LINE_SWATCH_WIDTH <= r.width <= _MAX_LINE_SWATCH_WIDTH
                and r.height < _MAX_LINE_SWATCH_HEIGHT
            ):
                swatches.append((r, shape["color"], "line"))
            elif shape["fill"] and _MIN_BAR_SWATCH_SIZE_POINTS <= r.width <= _MAX_BAR_SWATCH_WIDTH and _MIN_BAR_SWATCH_SIZE_POINTS <= r.height <= _MAX_BAR_SWATCH_HEIGHT:
                swatches.append((r, shape["fill"], "bar"))
        # Some publishers recolour just one of two bars without changing
        # its key. Infer the unmatched key only for an unambiguous pair.
        bar_keys = [(r, c) for r, c, k in swatches if k == "bar"]
        for line in series:
            inferred = False
            matches = [r for r, c, kind in swatches if list(c) == line["color"] and kind == line["kind"]]
            if (
                not matches
                and len(series) == len(bar_keys) == _PAIRED_BAR_SERIES_COUNT
                and all(s["kind"] == "bar" for s in series)
                and abs(bar_keys[0][0].y0 - bar_keys[1][0].y0) < _MAX_BAR_KEY_BASELINE_DELTA_POINTS
            ):
                other = next(s for s in series if s is not line)
                if sum(list(c) == other["color"] for _, c in bar_keys) == 1:
                    matches = [r for r, c in bar_keys if list(c) != other["color"]]
                    inferred = True
            if len(matches) == 1:
                r = matches[0]
                end = min(
                    (other.x0 for other, _, _ in swatches if other.x0 > r.x1 + _MIN_LEGEND_SWATCH_SEPARATION_POINTS and abs(other.y0 - r.y0) < _MAX_LEGEND_SWATCH_BASELINE_DELTA_POINTS),
                    default=page.rect.width,
                )
                parts = [
                    (w, t) for w, t in words if r.x1 - 1 <= w.x0 < end and abs((w.y0 + w.y1 - r.y0 - r.y1) / 2) < _MAX_LEGEND_WORD_BASELINE_DELTA_POINTS
                ]
                if (
                    parts
                    and min(w.x0 for w, _ in parts) - r.x1 <= _LEGEND_LABEL_GAP
                    and any(ch.isalpha() for _, t in parts for ch in t)
                ):
                    parts.sort(key=lambda item: item[0].x0)
                    for i in range(1, len(parts)):
                        if parts[i][0].x0 - parts[i - 1][0].x1 > _MAX_LEGEND_WORD_GAP:
                            parts = parts[:i]
                            break
                    latin = " ".join(t for _, t in parts if t.isascii())
                    arabic = ""
                    edge = None
                    for box, text in reversed(parts):
                        if text.isascii():
                            continue
                        # Word extraction can split a connected label when its font changes.
                        if edge is not None and edge - box.x1 > max(_MIN_WORD_GAP, box.height * _WORD_GAP_RATIO):
                            arabic += " "
                        arabic += text
                        edge = box.x0
                    line["label"] = " / ".join(v for v in (arabic, latin) if v)
                    line["legend"] = {
                        "label": line["label"],
                        **({"binding": "paired_key_inference"} if inferred else {}),
                        "swatch_bbox": list(r),
                        "text_bbox": list(
                            Rect(
                                min(w.x0 for w, _ in parts),
                                min(w.y0 for w, _ in parts),
                                max(w.x1 for w, _ in parts),
                                max(w.y1 for w, _ in parts),
                            )
                        ),
                    }
        foot = min(
            max(
                baseline + _BASELINE_MARGIN,
                bottom + _PLOT_BOTTOM_MARGIN,
                max((r.y1 + _SWATCH_MARGIN for r, _, _ in swatches), default=0),
            ),
            page.rect.height * _PAGE_FOOT_LIMIT,
        )
        box = (
            Rect(xs[0] - gap * 0.5 - _LEFT_MARGIN, top - _TOP_MARGIN, xs[-1] + gap * 0.5 + _RIGHT_MARGIN, foot)
            & page.rect
        )
        outer = _frame(page, shapes, Rect(xs[0], top, xs[-1], baseline))
        if outer is not None and outer.width > xs[-1] - xs[0] + gap:
            box = outer
        units = " ".join(t for w, t in words if w.y1 < box.y0 and box.x0 <= w.x0 < box.x1)
        currency = printed_currency(units)
        plots.append(
            Plot(
                box,
                "combined" if len({s["kind"] for s in series}) > 1 else series[0]["kind"],
                years,
                series,
                printed_unit=currency[0] if currency else "",
                page_number=page.number + 1,
            )
        )
    return plots


def _frame(page: pymupdf.Page, shapes: list, inner: Rect) -> Rect | None:
    candidates = []
    for shape in shapes:
        if shape["fill"]:
            continue
        box = shape["rect"] * page.rotation_matrix
        if (
            box.contains(inner)
            and box.get_area() < page.rect.get_area() * _FRAME_MAX_AREA_RATIO
            and box.width > inner.width * _FRAME_INNER_RATIO
            and box.height > inner.height * _FRAME_INNER_RATIO
        ):
            candidates.append(box)
    return min(candidates, key=lambda r: r.get_area(), default=None)


def _pies(page: pymupdf.Page, shapes: list) -> list[Plot]:
    matrix = page.rotation_matrix
    circles = []
    for shape in shapes:
        items = shape["items"]
        if not shape["fill"] or len(items) < _MIN_PIE_SECTOR_PATH_SEGMENTS or items[0][0] != "c" or [i[0] for i in items[-2:]] != ["l", "l"]:
            continue
        center = items[-1][1] * matrix
        radius = abs(items[-1][2] * matrix - center)
        if radius < _MIN_PIE_RADIUS or not page.rect.contains(center):
            continue
        group = next(
            (
                g
                for g in circles
                if abs(g[0] - center) < radius * _CENTER_TOLERANCE_RATIO
                and abs(g[1] - radius) < radius * _RADIUS_TOLERANCE_RATIO
            ),
            None,
        )
        if group:
            group[2].append(shape)
        else:
            circles.append((center, radius, [shape]))
    circles = [g for g in circles if len(g[2]) >= _MIN_PIE_SECTOR_COUNT]
    if not circles:
        return []
    blocks = []
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        lines = [
            (
                Rect(line["bbox"]) * matrix,
                unicodedata.normalize("NFKC", "".join(s["text"] for s in line["spans"])).strip(),
            )
            for line in block.get("lines", [])
        ]
        text = " ".join(value for _, value in lines).strip()
        if not text:
            continue
        if len(_PERCENT.findall(text)) > 1:
            blocks.extend(lines)
        else:
            blocks.append((Rect(block["bbox"]) * matrix, text))
    result = []
    for center, radius, sectors in circles:
        region = Rect(center.x - radius, center.y - radius, center.x + radius, center.y + radius)
        labels = []
        for b, text in blocks:
            pos = (b.tl + b.br) / 2
            matches = list(_PERCENT.finditer(text))
            if len(matches) != 1 or abs(pos - center) > radius * _PIE_LABEL_RADIUS_RATIO or b.width > radius * 3:
                continue
            if min(circles, key=lambda g: abs(g[0] - pos))[0] != center:
                continue
            label = re.sub(r"(?<=[\u0600-\u06ff])(?=[a-zA-Z])", " / ", _PERCENT.sub("", text).strip())
            if not label:
                above = [
                    (b.y0 - other.y1, name, other)
                    for other, name in blocks
                    if -_CAPTION_VERTICAL_OVERLAP_POINTS <= b.y0 - other.y1 < _CAPTION_VERTICAL_GAP_POINTS
                    and other.x0 - _PIE_TEXT_TOLERANCE <= pos.x <= other.x1 + _PIE_TEXT_TOLERANCE
                    and other.width < 2 * radius
                    and not _PERCENT.search(name)
                ]
                if len(above) == 1:
                    _, label, extra = above[0]
                    b = b | extra
            value = matches[0][1]
            if not label or _value(value) is None or not 0 <= _value(value) <= defaults.PERCENT:
                continue
            region |= b
            labels.append((label, value, list(b)))
        # Some publishers omit shares, retaining only an ellipsis. Keep the literal
        # category and measure its sector separately from explicitly printed numbers.
        for b, text in blocks:
            pos = (b.tl + b.br) / 2
            if (
                ("…" in text or "..." in text)
                and abs(pos - center) < radius * _PIE_LABEL_RADIUS_RATIO
                and not _PERCENT.search(text)
                and min(circles, key=lambda g: abs(g[0] - pos))[0] == center
            ):
                region |= b
                labels.append((text.replace("…", "").replace("...", "").strip(), "", list(b)))
        frame = _frame(page, shapes, Rect(center.x - radius, center.y - radius, center.x + radius, center.y + radius))
        region = frame if frame is not None else (region + (-_PIE_SIDE_PADDING, -_PIE_TOP_PADDING, _PIE_SIDE_PADDING, _PIE_BOTTOM_PADDING)) & page.rect
        if len(labels) != len(sectors):
            result.append(Plot(region, "pie", []))
            continue
        arcs = []
        for sector in sectors:
            cmds = sector["items"]
            hub = cmds[-1][1] * matrix
            radians = 0.0
            for cmd in cmds:
                if cmd[0] != "c":
                    continue
                start = cmd[1] * matrix - hub
                end = cmd[-1] * matrix - hub
                radians += math.atan2(start.x * end.y - start.y * end.x, start.x * end.x + start.y * end.y)
            p = cmds[0][1] * matrix - hub
            arcs.append((math.atan2(p.y, p.x) + radians / 2, abs(radians) * defaults.PERCENT / math.tau))
        matches = []
        for label, value, bounds in labels:
            x0, y0, x1, y1 = bounds
            angle = math.atan2((y0 + y1) / 2 - center.y, (x0 + x1) / 2 - center.x)
            error, index = min((abs(math.remainder(angle - theta, math.tau)), i) for i, (theta, _) in enumerate(arcs))
            if error < _ARC_MATCH_TOLERANCE:
                matches.append(index)
        plot = Plot(region, "pie", [name for name, _, _ in labels])
        values = [v for _, v, _ in labels]
        total = sum(_value(v) for v in values if v)
        incomplete = any(not v for v in values)
        detail = dict(
            kind="pie",
            label=f"{_CHART_LABELS['evidence.percentage']} / %",
            method="printed_labels",
            values=values,
            boxes=[b for _, _, b in labels],
            printed_sum=round(total, 3),
            incomplete=incomplete,
            requires_review=incomplete or abs(total - defaults.PERCENT) > defaults.PIE_TOLERANCE,
        )
        if len(set(matches)) == len(labels) and abs(sum(v for _, v in arcs) - defaults.PERCENT) < 1:
            geometry = [round(arcs[i][1], 2) for i in matches]
            detail["sector_percentages"] = geometry
            discrepancies = [
                dict(category=labels[i][0], printed=v, estimate=geometry[i])
                for i, v in enumerate(values)
                if v and abs(_value(v) - geometry[i]) > _ESTIMATE_TOLERANCE
            ]
            if discrepancies or incomplete:
                detail.update(estimates=geometry, requires_review=True, discrepancies=discrepancies)
        plot.exact = [
            [_CHART_LABELS["evidence.category_bilingual"], f"{_CHART_LABELS['evidence.printed_percentage']} / %"],
            *[[name, v] for name, v, _ in labels],
        ]
        plot.series = [detail]
        result.append(plot)
    return result


def detect_plots(page: pymupdf.Page) -> list[Plot]:
    """Vector detection also runs without layout or vision weights."""
    shapes = page.get_drawings()
    if not shapes:
        return []
    plots = _pies(page, shapes)
    matrix = page.rotation_matrix
    words = [(Rect(w[:4]) * matrix, unicodedata.normalize("NFKC", w[4])) for w in numeric_words(page)]
    plots += _cartesian(page, shapes, words)
    plots.sort(key=lambda plot: (round(plot.box.y0 / _PLOT_ROW_HEIGHT), -plot.box.x0))
    for first, second in pairwise(plots):
        if (
            first.box.y0 < second.box.y0 < first.box.y1
            and first.box.x0 < second.box.x1
            and second.box.x0 < first.box.x1
        ):
            boundary = (second.box.y0 + first.box.y1) / 2
            first.box.y1 = second.box.y0 = boundary
    return plots


def chart_evidence(page: pymupdf.Page, tables: dict[int, list[dict]]) -> tuple[list[dict], list[dict]]:
    """Give ingestion chart locators and keep numeric estimates outside searchable text."""
    from .extract import _unit
    from .pdf import Table

    number = page.number + 1
    current = tables.get(number, [])
    plots = detect_plots(page)
    if not plots:
        return current, []
    retained = []
    for unit in current:
        rect = Rect(unit["locatorJson"]["bbox"])
        if not any(p.series and (p.box & rect).get_area() > _MIN_PLOT_COVERAGE * rect.get_area() for p in plots):
            retained.append(unit)
    adjacent = []
    for n in (number - 1, number, number + 1):
        for unit in retained if n == number else tables.get(n, []):
            meta = unit["locatorJson"]
            adjacent.append(
                Table(
                    n,
                    unit["locator"],
                    tuple(meta["bbox"]),
                    unit["textContent"],
                    meta["cells"],
                    meta["headerRowCount"],
                    meta.get("columnHeaderPaths", []),
                    "",
                )
            )
    evidence = []
    for i, plot in enumerate(plots, 1):
        plot.reconcile(adjacent)
        if not plot.series:
            continue
        text = "\n".join(" | ".join(row) for row in plot.exact)
        if not text:
            text = f"{_CHART_LABELS['evidence.chart']} · " + "، ".join(s["label"] for s in plot.series)
        item = _unit(
            f"pdf-chart-{number}-{i}",
            f"page:{number}:chart:{i}",
            text,
            extraction_method="s3dyeh-vector",
            page=number,
            bounds=list(plot.box * page.derotation_matrix),
        )
        item["locatorJson"].update(
            kind="chart",
            chartData=plot.metadata(),
            sourceTables=plot.sources,
            requiresReview=any(s.get("requires_review") for s in plot.series),
        )
        evidence.append(item)
    return retained, evidence


def plot_regions(regions: list[Region], plots: list[Plot]) -> list[Region]:
    """Resolve one-to-many layout boxes before cropping. Preserve the detector's order."""
    if not plots:
        return regions
    result = []
    pending = list(plots)
    for region in regions:
        if region.label not in {"image", "chart"}:
            result.append(region)
            continue
        covered = [
            p
            for p in plots
            if (region.box & p.box).get_area() > _MIN_PLOT_REGION_OVERLAP * min(region.box.get_area(), p.box.get_area())
        ]
        if not covered:
            result.append(region)
            continue
        for plot in covered:
            if plot in pending:
                pending.remove(plot)
                result.append(Region("chart", plot.box, 1.0))
    for plot in pending:
        i = next((i for i, r in enumerate(result) if r.box.y0 > plot.box.y1), len(result))
        result.insert(i, Region("chart", plot.box, 1.0))
    return result
