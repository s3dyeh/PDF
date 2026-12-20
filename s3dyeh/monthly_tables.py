"""Reconcile native bilingual statistical layouts before scheduling visual review."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import replace
from difflib import SequenceMatcher
from statistics import median

import pymupdf

from .defaults import BYTE_MAX, RGB_CHANNEL_COUNT, RGB_WHITE
from .pdf import Block, Page, Table
from .statistical_checks import literal_number
from .statistical_panels import Mark, Rect, _label, grid, marks

# Extraction tolerances and evidence requirements.
_PAIRED_LEGEND_COUNT = 2
_PAIRED_SERIES_COUNT = 2
_PAIRED_SERIES_VALUES = 2
_MAX_ITEM_HEADER_ROWS = 2
_MIN_VISUAL_PERIOD_MATCHES = 2
_MAX_SECTION_LABEL_NONEMPTY_CELLS = 2
_MIN_DISTINCT_SECTION_PARENTS = 2
_MIN_FIRST_PERIOD_COLUMN_INDEX = 2
_MIN_REGULAR_HEADER_NONEMPTY_CELLS = 2
_MIN_OVERLAID_TITLES = 2
_MIN_OVERLAID_HEADER_ROWS = 2
_MAX_MONTHLY_BASELINE_DELTA_POINTS = 2
_MAX_BAR_MONTH_ALIGNMENT_DELTA_POINTS = 3
_MIN_MONTHLY_BAND_WIDTH = 3
_MIN_MONTHLY_HEADING_WIDTH = 3
_MIN_NUMERIC_BODY_VALUES = 3
_MIN_QUARTER_AXIS_DIMENSIONS = 3
_MAX_HIDDEN_SPAN_BASELINE_DELTA_POINTS = 3
_MIN_SECTION_ROW_COLUMNS = 5
_MIN_REGULAR_TABLE_COLUMNS = 5
_MIN_PERIODIC_COLUMN_IDS = 5
_MIN_QUARTERLY_TABLE_COLUMNS = 4

_MIN_MONTHLY_TABLE_ROW_COUNT = 6
_MIN_SECTION_TABLE_ROWS = 6
_MIN_REGULAR_TABLE_ROWS = 8
_MIN_LARGE_SPAN_FONT_SIZE_POINTS = 12
_MIN_DUPLICATE_PARENT_TABLE_ROWS = 6
_MIN_RECONSTRUCTION_TABLE_ROWS = 8
_MIN_HIDDEN_SPAN_FONT_SIZE_POINTS = 11
_MAX_SMALL_LABEL_NUMBER = 100
_MIN_NEARBY_LARGE_FONT_SIZE_POINTS = 12
_MIN_CARD_WIDTH_RATIO = 0.06
_MAX_CARD_WIDTH_RATIO = 0.2
_MIN_CARD_HEIGHT_RATIO = 0.04
_MAX_CARD_HEIGHT_RATIO = 0.24
_MIN_CARD_COLOR_SPREAD = 0.2
_CARD_TEXT_BASELINE_OFFSET_EM = 0.4
_MIN_CARD_VALUE_FONT_HEIGHT_RATIO = 0.18
_CARD_FLANK_EDGE_TOLERANCE_POINTS = 3
_MIN_CARD_FLANK_WIDTH_RATIO = 0.65
_CARD_FLANK_MAX_GAP_POINTS = 5
_MIN_BAR_SERIES_RECTS = 3
_MAX_BAR_SERIES_RECTS = 12
_MIN_BAR_WIDTH_POINTS = 4
_MIN_BAR_HEIGHT_POINTS = 3
_BAR_AXIS_LABEL_SEARCH_POINTS = 45
_BAR_VALUE_VERTICAL_REACH_EM = 1.9
_MIN_BAR_VALUE_CENTER_TOLERANCE_POINTS = 4
_BAR_VALUE_CENTER_WIDTH_RATIO = 0.3
_BAR_AXIS_CENTER_WIDTH_RATIO = 1.35
_YEAR_LABEL_VERTICAL_REACH_POINTS = 26
_YEAR_LABEL_CENTER_TOLERANCE_POINTS = 9
_BAR_TITLE_SEARCH_HEIGHT_POINTS = 80
_BAR_TITLE_HORIZONTAL_DISTANCE_WEIGHT = 0.25
_BAR_LEGEND_CENTER_REACH_POINTS = 130
_MIN_LEGEND_SWATCH_EDGE_POINTS = 2
_MAX_LEGEND_SWATCH_EDGE_POINTS = 12
_LEGEND_LABEL_X_REACH_POINTS = 55
_LEGEND_LABEL_Y_TOLERANCE_POINTS = 6
_MIN_PERIOD_AXIS_MARKS = 5
_MIN_PERIOD_AXIS_PITCH_POINTS = 10
_PERIOD_AXIS_PITCH_TOLERANCE_RATIO = 0.1
_QUARTER_LEGEND_SEARCH_HEIGHT_POINTS = 60
_MAX_QUARTER_LEGEND_SWATCH_EDGE_POINTS = 9
_QUARTER_LEGEND_LABEL_GAP_POINTS = 10
_QUARTER_LEGEND_LABEL_Y_TOLERANCE_POINTS = 4
_MIN_PERIOD_SERIES = 2
_MAX_PERIOD_SERIES = 5
_PERIOD_VALUE_SEARCH_HEIGHT_RATIO = 0.19
_PERIOD_POINT_PITCH_TOLERANCE = 0.55
_QUARTER_PAIR_PITCH_TOLERANCE = 0.24
_MIN_SCALE_DENOMINATOR = 0.1
_STACK_HEIGHT_TOLERANCE_POINTS = 0.42
_PERIOD_REGION_ABOVE_AXIS_HEIGHT_RATIO = 0.22
_MIN_CARD_DUPLICATE_OVERLAP = 0.88
_MIN_SERIES_LABEL_SIMILARITY = 0.84
_TABLE_NUMERIC_LEFT_MARGIN_RATIO = 0.13
_TABLE_NUMERIC_RIGHT_MARGIN_RATIO = 0.12
_NUMERIC_ROW_BASELINE_TOLERANCE_POINTS = 1.5
_QUARTER_HEADER_VERTICAL_REACH_EM = 12
_QUARTER_HEADER_HORIZONTAL_REACH_EM = 1.55
_MONTH_HEADER_CENTER_TOLERANCE_POINTS = 13
_MIN_REBUILD_NUMERIC_ROWS = 4
_OVERLAID_HEADER_RIGHT_START_RATIO = 0.62
_OVERLAID_HEADER_HEIGHT_RATIO = 0.18
_OVERLAID_HEADER_BASELINE_TOLERANCE_EM = 0.5
_MIN_REPLACED_BLOCK_OVERLAP = 0.84
_NUMERIC_BODY_TOP_RATIO = 0.12
_NUMERIC_BODY_BOTTOM_RATIO = 0.95
_PAGE_HEADER_HEIGHT_RATIO = 0.25


_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
_AR = "يناير فبراير مارس أبريل مايو يونيو يوليو أغسطس سبتمبر أكتوبر نوفمبر ديسمبر".split()
_AXIS = re.compile(r"(" + "|".join(_MONTHS) + r")(?:\s+((?:19|20)\d\d))?$", re.I)
_YEAR = re.compile(r"(?:19|20)\d{2}")
_ARABIC = re.compile("[ء-ي]")


def _center(r: Rect) -> float:
    return (r.x0 + r.x1) / 2


def _rects(ds: list[dict]) -> Iterator[tuple[Rect, tuple]]:
    for d in ds:
        if d.get("fill") and len(d["fill"]) == RGB_CHANNEL_COUNT:
            for item in d["items"]:
                if item[0] == "re":
                    yield Rect(item[1]), d["fill"]


def _cards(ss: list[Mark], rects: list[tuple[Rect, tuple]], width: float) -> Iterator[tuple[Rect, list[str]]]:
    # Require a contrasting central value and aligned bilingual flanks.
    for box, color in rects:
        if not (
            _MIN_CARD_WIDTH_RATIO * width < box.width < _MAX_CARD_WIDTH_RATIO * width
            and _MIN_CARD_HEIGHT_RATIO * width < box.height < _MAX_CARD_HEIGHT_RATIO * width
            and max(color) - min(color) > _MIN_CARD_COLOR_SPREAD
        ):
            continue
        values = [
            s
            for s in ss
            if s.number is not None
            and s.color == RGB_WHITE
            and box.contains((s.x, s.y - _CARD_TEXT_BASELINE_OFFSET_EM * s.size))
            and s.size > box.height * _MIN_CARD_VALUE_FONT_HEIGHT_RATIO
        ]
        if len(values) != 1:
            continue
        adjacent = [
            r for r, c in rects if abs(r.y0 - box.y0) < _CARD_FLANK_EDGE_TOLERANCE_POINTS and abs(r.y1 - box.y1) < _CARD_FLANK_EDGE_TOLERANCE_POINTS and r.width > _MIN_CARD_FLANK_WIDTH_RATIO * box.width
        ]
        left = [r for r in adjacent if -1 <= box.x0 - r.x1 <= _CARD_FLANK_MAX_GAP_POINTS]
        right = [r for r in adjacent if -1 <= r.x0 - box.x1 <= _CARD_FLANK_MAX_GAP_POINTS]
        if len(left) != 1 or len(right) != 1:
            continue

        def label(r: Rect, rtl: bool) -> str:
            items = [s for s in ss if r.contains((s.x, s.y - s.size * _CARD_TEXT_BASELINE_OFFSET_EM))]
            return " ".join(s.text for s in sorted(items, key=lambda s: (round(s.y), -s.x if rtl else s.x)))

        ar, en = label(left[0], True), label(right[0], False)
        if not _ARABIC.search(ar) or "Item" in ar or not re.search("[A-Za-z]", en):
            continue
        value = values[0].text
        if value.startswith("%"):
            value = value[1:] + "%"
        yield left[0] | right[0], [en, value, ar]


def _bars(ss: list[Mark], ds: list[dict], rects: list[tuple[Rect, tuple]]) -> Iterator[tuple[Mark, list[str], list]]:
    """Only use printed labels directly above vector bars, never estimates from height."""
    series = defaultdict(list)
    for d in ds:
        if not d.get("fill") or not _MIN_BAR_SERIES_RECTS <= len(d["items"]) <= _MAX_BAR_SERIES_RECTS or any(a[0] != "re" for a in d["items"]):
            continue
        bars = sorted([Rect(a[1]) for a in d["items"]], key=_center)
        if any(r.width < _MIN_BAR_WIDTH_POINTS or r.height < _MIN_BAR_HEIGHT_POINTS or abs(r.y1 - bars[0].y1) > 1 for r in bars):
            continue
        base = bars[0].y1
        labels = [s for s in ss if 0 < s.y - base < _BAR_AXIS_LABEL_SEARCH_POINTS and _AXIS.fullmatch(s.text)]
        data = []
        for r in bars:
            values = [
                s
                for s in ss
                if 0 < r.y0 - s.y < _BAR_VALUE_VERTICAL_REACH_EM * s.size
                and abs(s.x - _center(r)) < max(_MIN_BAR_VALUE_CENTER_TOLERANCE_POINTS, r.width * _BAR_VALUE_CENTER_WIDTH_RATIO)
                and s.number is not None
            ]
            axes = [s for s in labels if abs(s.x - _center(r)) < r.width * _BAR_AXIS_CENTER_WIDTH_RATIO]
            if len(values) != 1 or len(axes) != 1:
                break
            m = _AXIS.fullmatch(axes[0].text)
            years = {
                s.text for s in ss if _YEAR.fullmatch(s.text) and 0 < s.y - axes[0].y < _YEAR_LABEL_VERTICAL_REACH_POINTS and abs(s.x - axes[0].x) < _YEAR_LABEL_CENTER_TOLERANCE_POINTS
            }
            year = m[2] or (next(iter(years)) if len(years) == 1 else None)
            if not year:
                explicit = {match[2] for a in labels if (match := _AXIS.fullmatch(a.text)) and match[2]}
                if len(explicit) != 1:
                    break
                year = next(iter(explicit))
            data.append((year, _MONTHS.index(m[1].title()), values[0]))
        if len(data) != len(bars) or len(set((y, m) for y, m, v in data)) != len(data):
            continue
        key = tuple((y, m) for y, m, v in data)
        series[key, int(median(s.x for y, m, s in data) / 250)].append((d["fill"], data, base))
    for key, group in series.items():
        top = min(v.y for _, data, _ in group for y, m, v in data)
        base = group[0][2]
        if any(abs(base - b) > _MAX_MONTHLY_BASELINE_DELTA_POINTS for _, _, b in group):
            continue
        titles = [
            s
            for s in ss
            if 0 < top - s.y < _BAR_TITLE_SEARCH_HEIGHT_POINTS and re.search("[a-zA-Z]{3}", s.text) and not re.search("Source", s.text, re.I)
        ]
        if not titles:
            continue
        center = median(v.x for _, data, _ in group for y, m, v in data)
        title = min(titles, key=lambda s: (top - s.y) + abs(s.x - center) * _BAR_TITLE_HORIZONTAL_DISTANCE_WEIGHT)
        labels = []
        for color, data, b in group:
            if len(group) == 1:
                labels.append(title.text)
                continue
            keys = [
                r
                for r, c in rects
                if c == color
                and abs(_center(r) - center) < _BAR_LEGEND_CENTER_REACH_POINTS
                and 0 < r.y0 - base < _BAR_AXIS_LABEL_SEARCH_POINTS
                and _MIN_LEGEND_SWATCH_EDGE_POINTS < r.height < _MAX_LEGEND_SWATCH_EDGE_POINTS
                and r.width < _MAX_LEGEND_SWATCH_EDGE_POINTS
            ]
            if len(keys) != 1:
                break
            words = [s for s in ss if 0 < s.x - keys[0].x1 < _LEGEND_LABEL_X_REACH_POINTS and abs(s.y - keys[0].y1) < _LEGEND_LABEL_Y_TOLERANCE_POINTS and s.text.isalpha()]
            if not words:
                break
            labels.append(min(words, key=lambda s: s.x).text)
        if len(set(labels)) != len(group):
            continue
        yield title, labels, group


def _norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower()).removeprefix("total")


def _axis_series(n: int, ss: list[Mark], drawings: list[dict], width: float, height: float) -> Iterator[Table]:
    """Associate printed values with a complete annual or quarterly horizontal axis."""
    axes = defaultdict(list)
    for s in ss:
        if re.fullmatch(r"(?:19|20)\d\d(?:Q[1-4])?", s.text):
            axes[round(s.y)].append(s)
    for base, axis in axes.items():
        axis.sort(key=lambda s: s.x)
        if len(axis) < _MIN_PERIOD_AXIS_MARKS:
            continue
        quarterly = all("Q" in a.text for a in axis)
        if not quarterly and any("Q" in a.text for a in axis):
            continue
        step = median(b.x - a.x for a, b in zip(axis, axis[1:]))
        if step < _MIN_PERIOD_AXIS_PITCH_POINTS or any(abs(b.x - a.x - step) > step * _PERIOD_AXIS_PITCH_TOLERANCE_RATIO for a, b in zip(axis, axis[1:])):
            continue
        legends = {}
        for d in drawings:
            r = Rect(d["rect"])
            if not d.get("fill") or not (0 < r.y0 - base < _QUARTER_LEGEND_SEARCH_HEIGHT_POINTS and _MIN_LEGEND_SWATCH_EDGE_POINTS < r.width < _MAX_QUARTER_LEGEND_SWATCH_EDGE_POINTS and _MIN_LEGEND_SWATCH_EDGE_POINTS < r.height < _MAX_QUARTER_LEGEND_SWATCH_EDGE_POINTS):
                continue
            names = [
                s for s in ss if 0 < s.box[0] - r.x1 < _QUARTER_LEGEND_LABEL_GAP_POINTS and abs(s.y - r.y1) < _QUARTER_LEGEND_LABEL_Y_TOLERANCE_POINTS and re.search("[a-zA-Z]", s.text)
            ]
            if len(names) == 1:
                legends[tuple(round(c * BYTE_MAX) for c in d["fill"])] = names[0].text
        if not _MIN_PERIOD_SERIES <= len(legends) <= _MAX_PERIOD_SERIES:
            continue
        vals = [
            s
            for s in ss
            if 0 < base - s.y < _PERIOD_VALUE_SEARCH_HEIGHT_RATIO * height
            and s.number is not None
            and axis[0].x - step * _PERIOD_POINT_PITCH_TOLERANCE < s.x < axis[-1].x + step * _PERIOD_POINT_PITCH_TOLERANCE
        ]
        rows = []
        if not quarterly:
            for color, label in legends.items():
                points = sorted(
                    [s for s in vals if tuple((s.color >> b) & BYTE_MAX for b in (16, 8, 0)) == color], key=lambda s: s.x
                )
                if len(points) != len(axis) or any(abs(s.x - a.x) > _PERIOD_POINT_PITCH_TOLERANCE * step for s, a in zip(points, axis)):
                    break
                rows.append([label, *[s.text for s in points]])
        elif len(legends) == _PAIRED_LEGEND_COUNT:
            # The top/bottom annotations on signed stacked bars need not
            # follow the legend order. Require a unique scale-consistent assignment.
            groups = {}
            for d in drawings:
                color = tuple(round(c * BYTE_MAX) for c in d.get("fill") or ())
                if color not in legends or len(d["items"]) != len(axis) or not all(a[0] == "re" for a in d["items"]):
                    continue
                bars = sorted([Rect(a[1]) for a in d["items"]], key=_center)
                if all(abs(_center(r) - a.x) < _MAX_BAR_MONTH_ALIGNMENT_DELTA_POINTS for r, a in zip(bars, axis)):
                    groups[color] = bars
            pairs = [sorted([s for s in vals if abs(s.x - a.x) < step * _QUARTER_PAIR_PITCH_TOLERANCE], key=lambda s: s.y) for a in axis]
            if len(groups) != _PAIRED_SERIES_COUNT or not all(len(pair) == _PAIRED_SERIES_VALUES for pair in pairs):
                continue
            scale = sum(r.height for bars in groups.values() for r in bars) / max(
                _MIN_SCALE_DENOMINATOR, sum(abs(float(s.number)) for pair in pairs for s in pair)
            )
            baseline = Counter(round(y, 1) for bars in groups.values() for r in bars for y in (r.y0, r.y1)).most_common(
                1
            )[0][0]
            rows = [[legends[k]] for k in groups]
            for pair, barpair in zip(pairs, zip(*groups.values())):
                choices = [
                    order
                    for order in (pair, pair[::-1])
                    if all(
                        abs(abs(float(s.number)) * scale - r.height) < _STACK_HEIGHT_TOLERANCE_POINTS
                        and (s.number == 0 or (s.number > 0) == ((r.y0 + r.y1) / 2 < baseline))
                        for s, r in zip(order, barpair)
                    )
                ]
                if len(choices) != 1:
                    rows = []
                    break
                for row, s in zip(rows, choices[0]):
                    row.append(s.text)
        if len(rows) == len(legends):
            paths = [[s.text[:4], s.text[4:]] if quarterly else [s.text] for s in axis]
            yield grid(
                n,
                f"axis-{base}",
                (0, base - height * _PERIOD_REGION_ABOVE_AXIS_HEIGHT_RATIO, width, min(height, base + 65)),
                [["Indicator"], *paths],
                rows,
            )


def _visuals(n: int, page: Page, ss: list[Mark], drawings: list[dict]) -> Iterator[Table]:
    rects = list(_rects(drawings))
    yield from _axis_series(n, ss, drawings, page.width, page.height)
    zones = defaultdict(list)
    for box, row in _cards(ss, rects, page.width):
        if any(
            t.bbox
            and len(t.cells) > _MIN_MONTHLY_TABLE_ROW_COUNT
            and (Rect(t.bbox) & box).get_area() > _MIN_CARD_DUPLICATE_OVERLAP * box.get_area()
            and re.search(r"\bchanges?\b|نسبة التغير", t.text, re.I)
            for t in page.tables
        ):
            continue
        zones[round(box.y0 / 6)].append((box, row))
    for tag, items in zones.items():
        region = Rect(items[0][0])
        for box, row in items:
            region |= box
        yield grid(n, f"cards-{tag}", region, [["Indicator"], ["القيمة"], ["المؤشر"]], [r for b, r in items])
    for title, labels, group in _bars(ss, drawings, rects):
        region = Rect(0, title.box[1] - 6, page.width, min(page.height, group[0][2] + 48))
        rows = []
        for label, (_, data, _) in zip(labels, group):
            # A series may extend a monthly row. Require the same named
            # measure and multiple matching month/value pairs before merging.
            links = []
            for t in page.tables:
                for r in t.cells[t.header_row_count :]:
                    if (
                        not r
                        or not _norm(label)
                        or SequenceMatcher(
                            None, _norm(label).removeprefix("noof"), _norm(r[0]).removeprefix("noof").removesuffix("no")
                        ).ratio()
                        < _MIN_SERIES_LABEL_SIMILARITY
                    ):
                        continue
                    matches = set()
                    paths = t.column_header_paths
                    if len(t.cells) > _MAX_ITEM_HEADER_ROWS and t.cells[1][0] == "Item" and len(set(map(tuple, paths))) == 1:
                        paths = [[v] for v in t.cells[1]]
                    for year, month, v in data:
                        for val, path in zip(r, paths):
                            text = " ".join(path)
                            if (
                                year in text
                                and re.search(r"\b" + _MONTHS[month] + r"\b", text)
                                and not re.search("End|Changes", text, re.I)
                                and literal_number(val) == v.number
                            ):
                                matches.add((year, month))
                    if len(matches) >= _MIN_VISUAL_PERIOD_MATCHES:
                        links.append((r[-1], matches))
            ar, covered = links[0] if len(links) == 1 else ("", set())
            subject = ar or label
            if len(group) > 1:
                subject = title.text + " · " + subject
            if "percentage" in title.text.lower():
                subject += " (%)"
            for year, month, v in data:
                if (year, month) not in covered:
                    rows.append([subject, year, _AR[month] + " / " + _MONTHS[month], v.text])
        if rows:
            yield grid(
                n,
                f"series-{round(title.y)}-{round(title.x)}",
                region,
                [["المؤشر"], ["السنة"], ["الشهر"], ["القيمة"]],
                rows,
            )


def _numeric_bands(ss: list[Mark], box: Rect) -> list[list[Mark]]:
    bands = defaultdict(list)
    for s in ss:
        if (
            box.contains((s.x, s.y))
            and s.number is not None
            and s.x > box.x0 + _TABLE_NUMERIC_LEFT_MARGIN_RATIO * box.width
            and s.x < box.x1 - _TABLE_NUMERIC_RIGHT_MARGIN_RATIO * box.width
        ):
            bands[next((y for y in bands if abs(s.y - y) < _NUMERIC_ROW_BASELINE_TOLERANCE_POINTS), s.y)].append(s)
    return [sorted(row, key=lambda s: s.x) for y, row in sorted(bands.items())]


def _quarter_headers(ss: list[Mark], lines: list[list[Mark]]) -> list[list[str]] | None:
    headers = []
    quarters = 0
    for a in lines[0]:
        above = [s for s in ss if 0 < a.y - s.y < _QUARTER_HEADER_VERTICAL_REACH_EM * a.size and abs(s.x - a.x) < _QUARTER_HEADER_HORIZONTAL_REACH_EM * a.size]
        years = list(dict.fromkeys(s.text for s in above if _YEAR.fullmatch(s.text)))
        arabic = list(dict.fromkeys(s.text for s in above if s.text.startswith("الربع ")))
        english = list(dict.fromkeys(s.text for s in above if re.search(r"\b(?:quarter|q[1-4]|qr\.\s*[1-4])\b", s.text, re.I)))
        # Bilingual quarter labels describe one position. Prefer the native
        # Arabic label when present; later header enrichment binds its translation.
        q = arabic or english
        if len(q) == 1:
            quarters += 1
            headers.append([*years, _label(q[0])] if years else ["نسبة التغير %", q[0]])
        else:
            names = list(dict.fromkeys(s.text for s in above if s.text.isalpha() and not _ARABIC.search(s.text)))
            if len(names) != 1:
                return None
            # Preserve the conventional bilingual spelling of a common printed heading.
            headers.append(["الأوزان / Weights" if names[0].casefold() == "weights" else names[0]])
    if quarters and len({tuple(h) for h in headers}) == len(headers):
        return headers
    return None


def _monthly_headers(ss: list[Mark], line: list[Mark]) -> list[list[str]] | None:
    """Build period paths from their printed positions, including a cumulative group."""
    paths = []
    months_at = []
    merged_years = set(re.findall(r"⁽.⁾(\d{4})(?=[^\W\d_])", " ".join(a.text for a in ss)))
    for i, s in enumerate(line):
        near = [a.text for a in ss if abs(a.x - s.x) < _MONTH_HEADER_CENTER_TOLERANCE_POINTS]
        years = {m[0] for v in near if (m := _YEAR.fullmatch(re.sub("⁽.⁾", "", v)))}
        months = list(dict.fromkeys(v for v in near if v in _MONTHS))
        if not years and i == 0 and any(re.search(r"changes?\s*%?|نسبة التغير", a.text, re.I) for a in ss):
            paths.append(["نسبة التغير / Changes %"])
            continue
        if not years and len(merged_years) == 1:
            years = merged_years
        if len(years) != 1 or len(months) > 1:
            return None
        paths.append([next(iter(years)), *[_AR[_MONTHS.index(m)] + " / " + m for m in months]])
        if months:
            months_at.append(i)
    if not months_at:
        return None
    first_month = months_at[0]
    month = paths[first_month][-1]
    if not any(re.search(r"\b(?:end|through)\s*[-–]?\s*" + re.escape(month[-3:]), a.text, re.I) for a in ss):
        return None
    for i in range(first_month):
        if len(paths[i]) == 1 and _YEAR.fullmatch(paths[i][0]):
            paths[i].insert(0, "الجملة حتى نهاية " + month)
    return paths if len(set(map(tuple, paths))) == len(paths) else None


def _rebuild(table: Table, ss: list[Mark]) -> tuple[list[list[str]], list[list[str]], list[int]] | None:
    """Restore split cells only from complete numeric bands and positioned headers."""
    cells = table.cells
    box = Rect(table.bbox)
    bands = _numeric_bands(ss, box)
    widths = {len(line) for line in bands if len(line) >= _MIN_MONTHLY_BAND_WIDTH}
    matches = []
    for width in widths:
        lines = [line for line in bands if len(line) == width]
        if len(lines) < _MIN_REBUILD_NUMERIC_ROWS:
            continue
        start = lines[0][0].y
        above = [s for s in ss if box.y0 < s.y < start]
        candidates = [i for i, row in enumerate(cells) if len(row) >= _MIN_MONTHLY_HEADING_WIDTH
                      and sum(literal_number(v) is not None for v in row[1:-1]) >= width - 2]
        if len(cells[0]) != width + 2 and len(lines) == len(candidates) and (paths := _monthly_headers(above, lines[0])):
            rows = []
            for idx, line in zip(candidates, lines, strict=True):
                r = cells[idx]
                fragments = [v for v in r[1:-1] if v.strip()]
                ar, *tail = r[-1].splitlines() or [""]
                if not fragments or [s.text for s in line] != [*fragments[:-1], fragments[-1] + "".join(tail)]:
                    break
                context = [v[-1] for v in cells[:idx] if v[0] and v[-1] and not any(v[1:-1])]
                title = " · ".join(dict.fromkeys([*context[:1], *context[-1:], ar])).replace("ـ", "")
                rows.append([r[0], *[s.text for s in line], title])
            if len(rows) == len(lines):
                matches.append(([["Item"], *paths, ["البيان"]], rows, candidates))
        if len(cells[0]) == width + 2 or len(lines) != len(cells) - 2 or not (paths := _quarter_headers(above, lines)):
            continue
        rows = []
        for i, line in enumerate(lines):
            y = line[0].y
            lo = (lines[i - 1][0].y + y) / 2 if i else y - 7
            hi = (lines[i + 1][0].y + y) / 2 if i + 1 < len(lines) else y + 12
            flank = sorted([s for s in ss if lo < s.y < hi and s.number is None], key=lambda s: s.y)
            en = " ".join(s.text for s in flank if s.x < line[0].x)
            ar = " ".join(s.text for s in flank if s.x > line[-1].x)
            if not ar or not en:
                break
            rows.append([en, *[a.text for a in line], _label(ar)])
        if len(rows) == len(lines):
            matches.append(([["Item"], *paths, ["البيان"]], rows, list(range(1, len(cells) - 1))))
    return matches[0] if len(matches) == 1 else None


def _section_labels(t: Table) -> Table:
    """Disambiguate repeated bilingual rows using only explicit source subheadings."""
    if len(t.cells) < _MIN_SECTION_TABLE_ROWS or not any(row and "Item" in row[0] for row in t.cells[:4]):
        return t
    cells = [r.copy() for r in t.cells]
    current = None
    by_label = defaultdict(list)
    for i, r in enumerate(cells):
        if len(r) < _MIN_SECTION_ROW_COLUMNS or not r[0]:
            continue
        name = r[0].strip()
        arabic = next((v for v in reversed(r[1:]) if _ARABIC.search(v)), "")
        if not arabic:
            continue
        if (
            not any(literal_number(v) is not None for v in r[1:-1])
            and sum(bool(v.strip()) for v in r) <= _MAX_SECTION_LABEL_NONEMPTY_CELLS
            and re.search("[A-Za-z]", name)
            or re.match(r"^\([A-Z]\)\s|^\d+\s*[-)(]\s*", name)
        ):
            current = (name, arabic)
            continue
        if current and r[-1] and sum(literal_number(v) is not None for v in r[1:-1]) >= _MIN_NUMERIC_BODY_VALUES:
            by_label[re.sub("[^a-z]", "", name.lower())].append((i, current))
    changed = False
    for label, occurrences in by_label.items():
        if not label or len({parent for _, parent in occurrences}) < _MIN_DISTINCT_SECTION_PARENTS:
            continue
        for i, (en, ar) in occurrences:
            cells[i][0] = en + " · " + cells[i][0]
            cells[i][-1] = ar + " · " + cells[i][-1]
            changed = True
    if not changed:
        return t
    return replace(
        t, cells=cells, text="\n".join(" | ".join(r) for r in cells), original_text=t.original_text or t.text
    )


def _regular(t: Table, ss: list[Mark]) -> tuple[list[list[str]], list[list[str]], list[str]] | None:
    cells = t.cells
    if not cells or not t.bbox or len(cells) < _MIN_REGULAR_TABLE_ROWS:
        return
    width = len(cells[0])
    if width < _MIN_REGULAR_TABLE_COLUMNS or any(len(r) != width for r in cells):
        return
    if not ("Item" in " ".join(r[0] for r in cells[:4]) and "البيان" in " ".join(r[-1] for r in cells[:4])):
        return
    if not (t.requires_review or any(v.startswith("0\n") for v in cells[1]) or "Flow" in " ".join(cells[1])):
        return
    # Validate intact rows against the native text layer before detaching
    # a graph, section title or duplicated zero trapped in a header.
    ids = [i for i, r in enumerate(cells) if all(literal_number(v) is not None for v in r[1:-1])]
    if len(ids) < _MIN_PERIODIC_COLUMN_IDS or ids[0] < _MIN_FIRST_PERIOD_COLUMN_INDEX:
        return
    nums = Counter(v.number for v in ss if v.number is not None)
    words = " ".join(s.text for s in ss)
    if any(v not in words and literal_number(v) not in nums for i in ids for v in cells[i][1:-1]):
        return
    heads = cells[1 : ids[0]]
    heads = [r for r in heads if sum(bool(v) for v in r) >= _MIN_REGULAR_HEADER_NONEMPTY_CELLS and not (r[0] and r[-1] and not any(r[1:-1]))]
    paths = []
    for c in range(width):
        path = []
        for r in heads:
            value = r[c].removeprefix("0\n")
            if (
                not value
                and c > 1
                and c < width - 1
                and (
                    re.search(r"Total|Flow|Value", r[c - 1])
                    or _YEAR.search(r[c - 1])
                    and any("Value" in a[c] for a in heads)
                )
            ):
                value = r[c - 1]
            if value:
                path.append(value)
        paths.append(path)
    if not all(paths) or len(set(map(tuple, paths))) != width:
        return
    rows = []
    notes = []
    for i, r in enumerate(cells):
        if i in ids:
            rows.append(r)
        elif i == 0 or i >= ids[0] or r not in heads:
            if any(literal_number(v) is not None for v in r[1:-1]):
                return
            notes.append(" | ".join(v for v in r if v))
    return paths, rows, notes


def _overlaid_header(t: Table, ss: list[Mark]) -> Table:
    if not t.bbox or not t.cells or len(t.cells[0]) < _MIN_QUARTERLY_TABLE_COLUMNS or not any("الربع" in v for row in t.cells[:3] for v in row):
        return t
    titles = [
        s
        for s in ss
        if s.size >= _MIN_LARGE_SPAN_FONT_SIZE_POINTS
        and _ARABIC.search(s.text)
        and not re.search(r"\d", s.text)
        and s.x > t.bbox[0] + _OVERLAID_HEADER_RIGHT_START_RATIO * (t.bbox[2] - t.bbox[0])
        and t.bbox[1] <= s.y < t.bbox[1] + _OVERLAID_HEADER_HEIGHT_RATIO * (t.bbox[3] - t.bbox[1])
    ]
    titles = [
        s
        for s in titles
        if any(
            a is not s and abs(a.y - s.y) < _OVERLAID_HEADER_BASELINE_TOLERANCE_EM * s.size and abs(a.x - s.x) < s.size and a.text != s.text
            for a in titles
        )
    ]
    if (
        len(titles) < _MIN_OVERLAID_TITLES
        or abs(titles[-1].y - titles[-2].y) > titles[-1].size
        or abs(titles[-1].x - titles[-2].x) > titles[-1].size
    ):
        return t
    # Later text paints over the previous header in some exported spreadsheets.
    label = titles[-1].text
    for s in ss:
        if abs(s.x - titles[-1].x) < s.size and 0 < s.y - titles[-1].y < 2 * s.size and "(" in s.text and ")" in s.text:
            label += " (" + s.text.strip("() ") + ")"
    cells = [r.copy() for r in t.cells]
    paths = [p.copy() for p in t.column_header_paths]
    if t.header_row_count >= _MIN_OVERLAID_HEADER_ROWS:
        axis = cells[t.header_row_count - 1]
        years = cells[t.header_row_count - 2]
        dims = sum(h.startswith("الربع") for h in axis)
        if dims < _MIN_QUARTER_AXIS_DIMENSIONS or any(not h.startswith("الربع") for h in axis[:dims]):
            return t
        paths = []
        year = None
        for h, v in zip(axis[:dims], years):
            year = v or year
            if not year or not _YEAR.fullmatch(year):
                return t
            paths.append([year, h])
        rows = []
        for r in cells[t.header_row_count :]:
            if not any(r):
                continue
            if all(literal_number(v) is not None for v in r[:dims]) and not any(r[dims:-1]):
                if rows and not rows[-1][-1]:
                    return t
                rows.append([*r[:dims], r[-1]])
            elif rows and not rows[-1][-1] and r[-1] and not any(r[:-1]):
                rows[-1][-1] = r[-1]
            else:
                return t
        if rows and all(r[-1] for r in rows):
            for row in rows:
                row[-1] = label + " · " + row[-1].replace("ـ", "")
            updated = grid(t.page_number, "quarters", t.bbox, [*paths, [label]], rows)
            return replace(updated, locator=t.locator, filename=t.filename, preview=t.preview, original_text=t.text)
    if not paths or not t.header_row_count or not all(len(r) == len(paths) for r in cells):
        return t
    for r in cells[t.header_row_count :]:
        if r[-1] and sum(literal_number(v) is not None for v in r) >= _MIN_NUMERIC_BODY_VALUES:
            r[-1] = label + " · " + r[-1]
    paths[-1] = [label]
    cells[t.header_row_count - 1][-1] = label
    return replace(
        t, cells=cells, column_header_paths=paths, original_text=t.text, text="\n".join(" | ".join(r) for r in cells)
    )


def recover_statistics(native: pymupdf.Page, page: Page) -> Page:
    if native.rotation or page.status == "blank" or not page.tables:
        return page
    ss = list(marks(native))
    if not ss:
        return page
    if any(s.text.casefold() == "table of contents" for s in ss):
        plan = page.processing.copy()
        plan.pop("visual_page_review", None)
        blocks = [
            Block(numeric.page_number, numeric.locator, numeric.bbox, numeric.text, role="caption")
            if isinstance(numeric, Table)
            else numeric
            for numeric in page.blocks
        ]
        return replace(page, processing=plan, blocks=blocks)
    n = page.page_idx + 1
    blocks = []
    additions = list(_visuals(n, page, ss, native.get_cdrawings()))
    for b in page.blocks:
        if (
            b.bbox
            and isinstance(b, Table)
            and b.header_row_count >= len(b.cells)
            and any(
                t.bbox
                and t is not b
                and Rect(t.bbox).contains(Rect(b.bbox))
                and len(t.cells) > _MIN_DUPLICATE_PARENT_TABLE_ROWS
                and (_YEAR.search(t.text) or any(_YEAR.search(v) for path in t.column_header_paths for v in path))
                for t in page.tables
            )
        ):
            continue
        if b.bbox and any(
            (Rect(b.bbox) & Rect(t.bbox)).get_area() > _MIN_REPLACED_BLOCK_OVERLAP * max(1, Rect(b.bbox).get_area()) for t in additions
        ):
            if b.kind != "image" or b.role == "chart":
                continue
        if isinstance(b, Table):
            rebuilt = _rebuild(b, ss) if b.bbox and len(b.cells) >= _MIN_RECONSTRUCTION_TABLE_ROWS and b.cells[0] else None
            if rebuilt:
                paths, rows, _ = rebuilt
                notes = [b.cells[-1][0]] if not any(b.cells[-1][1:]) else []
                result = paths, rows, [b.cells[0][0].splitlines()[0], *notes]
            else:
                b = _section_labels(b)
                result = _regular(b, ss)
            if result:
                paths, rows, notes = result
                t = grid(n, "grid-" + str(len(blocks)), b.bbox, paths, rows)
                if notes and notes[0]:
                    blocks.append(Block(n, t.locator + ":title", None, notes[0], role="caption"))
                blocks.append(
                    replace(t, locator=b.locator, filename=b.filename, original_text=b.text, preview=b.preview)
                )
                for i, note in enumerate(notes[1:]):
                    if note:
                        blocks.append(Block(n, t.locator + f":note:{i}", None, note, role="footnote"))
                continue
            b = _overlaid_header(b, ss)
            if b.column_header_paths:
                cleaned = [
                    [re.sub(r"^(⁽.⁾\d{4})(?:\s+\1)+$", r"\1", h) for h in path] for path in b.column_header_paths
                ]
                if cleaned != b.column_header_paths:
                    b = replace(b, column_header_paths=cleaned)
            if (
                not any(v.strip() for r in b.cells[b.header_row_count :] for v in r)
                and len([v for r in b.cells for v in r if v.strip()]) <= 1
            ):
                b = Block(
                    n, b.locator, b.bbox, " ".join(v.strip() for r in b.cells for v in r if v.strip()), role="caption"
                )
            elif any(s.text == "الفهرس" for s in ss) and all(re.fullmatch("[0-9]?", v) for r in b.cells for v in r):
                b = Block(n, b.locator, b.bbox, "\n".join("".join(r) for r in b.cells if any(r)), role="caption")
        blocks.append(b)
    for t in additions:
        idx = next((i for i, b in enumerate(blocks) if b.bbox and b.bbox[1] > t.bbox[1]), len(blocks))
        blocks.insert(idx, t)
    if not additions and len(blocks) == len(page.blocks) and all(a is b for a, b in zip(blocks, page.blocks)):
        return page
    plan = page.processing.copy()
    if additions and plan.get("visual_page_review", {}).get("required"):
        observed = [
            s
            for s in ss
            if s.number is not None and _NUMERIC_BODY_TOP_RATIO * page.height < s.y < _NUMERIC_BODY_BOTTOM_RATIO * page.height and not _YEAR.fullmatch(s.text)
        ]
        if all(
            any(
                t.bbox and Rect(t.bbox).contains((s.x, s.y)) and not t.requires_review
                for t in blocks
                if isinstance(t, Table)
            )
            or s.size >= _MIN_HIDDEN_SPAN_FONT_SIZE_POINTS
            and s.number is not None
            and s.number < _MAX_SMALL_LABEL_NUMBER
            and s.y < page.height * _PAGE_HEADER_HEIGHT_RATIO
            and any(a.size > _MIN_NEARBY_LARGE_FONT_SIZE_POINTS and abs(a.y - s.y) < _MAX_HIDDEN_SPAN_BASELINE_DELTA_POINTS and _ARABIC.search(a.text) for a in ss)
            for s in observed
        ):
            plan.pop("visual_page_review")
    return replace(page, blocks=blocks, text="\n\n".join(b.text for b in blocks if b.text), processing=plan)
