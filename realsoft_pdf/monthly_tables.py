"""Reconcile native bilingual statistical layouts before scheduling visual review."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import replace
from difflib import SequenceMatcher
from statistics import median

import pymupdf

from .pdf import Block, Page, Table
from .statistical_checks import literal_number
from .statistical_panels import Mark, Rect, _label, grid, marks

_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
_AR = "يناير فبراير مارس أبريل مايو يونيو يوليو أغسطس سبتمبر أكتوبر نوفمبر ديسمبر".split()
_AXIS = re.compile(r"(" + "|".join(_MONTHS) + r")(?:\s+((?:19|20)\d\d))?$", re.I)
_YEAR = re.compile(r"(?:19|20)\d{2}")
_ARABIC = re.compile("[ء-ي]")


def _center(r: Rect) -> float:
    return (r.x0 + r.x1) / 2


def _rects(ds: list[dict]) -> Iterator[tuple[Rect, tuple]]:
    for d in ds:
        if d.get("fill") and len(d["fill"]) == 3:
            for item in d["items"]:
                if item[0] == "re":
                    yield Rect(item[1]), d["fill"]


def _cards(ss: list[Mark], rects: list[tuple[Rect, tuple]], width: float) -> Iterator[tuple[Rect, list[str]]]:
    # Require a contrasting central value and aligned bilingual flanks.
    for box, color in rects:
        if not (
            0.06 * width < box.width < 0.2 * width
            and 0.04 * width < box.height < 0.24 * width
            and max(color) - min(color) > 0.2
        ):
            continue
        values = [
            s
            for s in ss
            if s.number is not None
            and s.color == 0xFFFFFF
            and box.contains((s.x, s.y - 0.4 * s.size))
            and s.size > box.height * 0.18
        ]
        if len(values) != 1:
            continue
        adjacent = [
            r for r, c in rects if abs(r.y0 - box.y0) < 3 and abs(r.y1 - box.y1) < 3 and r.width > 0.65 * box.width
        ]
        left = [r for r in adjacent if -1 <= box.x0 - r.x1 <= 5]
        right = [r for r in adjacent if -1 <= r.x0 - box.x1 <= 5]
        if len(left) != 1 or len(right) != 1:
            continue

        def label(r: Rect, rtl: bool) -> str:
            items = [s for s in ss if r.contains((s.x, s.y - s.size * 0.4))]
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
        if not d.get("fill") or not 3 <= len(d["items"]) <= 12 or any(a[0] != "re" for a in d["items"]):
            continue
        bars = sorted([Rect(a[1]) for a in d["items"]], key=_center)
        if any(r.width < 4 or r.height < 3 or abs(r.y1 - bars[0].y1) > 1 for r in bars):
            continue
        base = bars[0].y1
        labels = [s for s in ss if 0 < s.y - base < 45 and _AXIS.fullmatch(s.text)]
        data = []
        for r in bars:
            values = [
                s
                for s in ss
                if 0 < r.y0 - s.y < 1.9 * s.size
                and abs(s.x - _center(r)) < max(4, r.width * 0.3)
                and s.number is not None
            ]
            axes = [s for s in labels if abs(s.x - _center(r)) < r.width * 1.35]
            if len(values) != 1 or len(axes) != 1:
                break
            m = _AXIS.fullmatch(axes[0].text)
            years = {
                s.text for s in ss if _YEAR.fullmatch(s.text) and 0 < s.y - axes[0].y < 26 and abs(s.x - axes[0].x) < 9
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
        if any(abs(base - b) > 2 for _, _, b in group):
            continue
        titles = [
            s
            for s in ss
            if 0 < top - s.y < 80 and re.search("[a-zA-Z]{3}", s.text) and not re.search("Source", s.text, re.I)
        ]
        if not titles:
            continue
        center = median(v.x for _, data, _ in group for y, m, v in data)
        title = min(titles, key=lambda s: (top - s.y) + abs(s.x - center) * 0.25)
        labels = []
        for color, data, b in group:
            if len(group) == 1:
                labels.append(title.text)
                continue
            keys = [
                r
                for r, c in rects
                if c == color
                and abs(_center(r) - center) < 130
                and 0 < r.y0 - base < 45
                and 2 < r.height < 12
                and r.width < 12
            ]
            if len(keys) != 1:
                break
            words = [s for s in ss if 0 < s.x - keys[0].x1 < 55 and abs(s.y - keys[0].y1) < 6 and s.text.isalpha()]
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
        if len(axis) < 5:
            continue
        quarterly = all("Q" in a.text for a in axis)
        if not quarterly and any("Q" in a.text for a in axis):
            continue
        step = median(b.x - a.x for a, b in zip(axis, axis[1:]))
        if step < 10 or any(abs(b.x - a.x - step) > step * 0.1 for a, b in zip(axis, axis[1:])):
            continue
        legends = {}
        for d in drawings:
            r = Rect(d["rect"])
            if not d.get("fill") or not (0 < r.y0 - base < 60 and 2 < r.width < 9 and 2 < r.height < 9):
                continue
            names = [
                s for s in ss if 0 < s.box[0] - r.x1 < 10 and abs(s.y - r.y1) < 4 and re.search("[a-zA-Z]", s.text)
            ]
            if len(names) == 1:
                legends[tuple(round(c * 255) for c in d["fill"])] = names[0].text
        if not 2 <= len(legends) <= 5:
            continue
        vals = [
            s
            for s in ss
            if 0 < base - s.y < 0.19 * height
            and s.number is not None
            and axis[0].x - step * 0.55 < s.x < axis[-1].x + step * 0.55
        ]
        rows = []
        if not quarterly:
            for color, label in legends.items():
                points = sorted(
                    [s for s in vals if tuple((s.color >> b) & 255 for b in (16, 8, 0)) == color], key=lambda s: s.x
                )
                if len(points) != len(axis) or any(abs(s.x - a.x) > 0.55 * step for s, a in zip(points, axis)):
                    break
                rows.append([label, *[s.text for s in points]])
        elif len(legends) == 2:
            # The top/bottom annotations on signed stacked bars need not
            # follow the legend order. Require a unique scale-consistent assignment.
            groups = {}
            for d in drawings:
                color = tuple(round(c * 255) for c in d.get("fill") or ())
                if color not in legends or len(d["items"]) != len(axis) or not all(a[0] == "re" for a in d["items"]):
                    continue
                bars = sorted([Rect(a[1]) for a in d["items"]], key=_center)
                if all(abs(_center(r) - a.x) < 3 for r, a in zip(bars, axis)):
                    groups[color] = bars
            pairs = [sorted([s for s in vals if abs(s.x - a.x) < step * 0.24], key=lambda s: s.y) for a in axis]
            if len(groups) != 2 or not all(len(pair) == 2 for pair in pairs):
                continue
            scale = sum(r.height for bars in groups.values() for r in bars) / max(
                0.1, sum(abs(float(s.number)) for pair in pairs for s in pair)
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
                        abs(abs(float(s.number)) * scale - r.height) < 0.42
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
                (0, base - height * 0.22, width, min(height, base + 65)),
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
            and len(t.cells) > 6
            and (Rect(t.bbox) & box).get_area() > 0.88 * box.get_area()
            and "Changes" in t.text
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
                        < 0.84
                    ):
                        continue
                    matches = set()
                    paths = t.column_header_paths
                    if len(t.cells) > 2 and t.cells[1][0] == "Item" and len(set(map(tuple, paths))) == 1:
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
                    if len(matches) >= 2:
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


def _body(ss: list[Mark], box: Rect, width: int) -> list[list[Mark]]:
    bands = defaultdict(list)
    for s in ss:
        if (
            box.contains((s.x, s.y))
            and s.number is not None
            and s.x > box.x0 + 0.13 * box.width
            and s.x < box.x1 - 0.12 * box.width
        ):
            bands[next((y for y in bands if abs(s.y - y) < 1.5), s.y)].append(s)
    return [sorted(row, key=lambda s: s.x) for y, row in sorted(bands.items()) if len(row) == width]


def _quarter_headers(ss: list[Mark], lines: list[list[Mark]]) -> list[list[str]] | None:
    headers = []
    for i, a in enumerate(lines[0]):
        above = [s for s in ss if 0 < a.y - s.y < 12 * a.size and abs(s.x - a.x) < 1.55 * a.size]
        years = [s.text for s in above if _YEAR.fullmatch(s.text)]
        q = [s.text for s in above if s.text.startswith("الربع ")]
        if len(q) == 1:
            headers.append([*years, _label(q[0])] if years else ["نسبة التغير %", q[0]])
        elif any(s.text == "Weights" for s in above):
            headers.append(["الأوزان / Weights"])
        else:
            return
    if len({tuple(h) for h in headers}) == len(headers):
        return headers


def _rebuild(table: Table, ss: list[Mark]) -> tuple[list[list[str]], list[list[str]], list[int]] | None:
    """Rejoin a split final column only against an independent, aligned native row."""
    cells = table.cells
    box = Rect(table.bbox)
    text = " ".join(" ".join(row) for row in cells[:5])
    if len(cells[0]) > 9 and any("Changes" in s.text for s in ss) and any("Total (End" in s.text for s in ss):
        lines = _body(ss, box, 7)
        candidates = [i for i, row in enumerate(cells) if sum(literal_number(v) is not None for v in row[1:-1]) >= 5]
        if len(lines) < 4 or len(lines) != len(candidates):
            return
        start = lines[0][0].y
        above = [s for s in ss if box.y0 < s.y < start]
        paths = [["نسبة التغير / Changes %"]]
        for i, s in enumerate(lines[0][1:], 1):
            near = [a.text for a in above if abs(a.x - s.x) < 13]
            years = {m[0] for v in near if (m := _YEAR.fullmatch(re.sub("⁽.⁾", "", v)))}
            months = [v for v in near if v in _MONTHS]
            if i == 6 and not years:
                years = {v for v in re.findall(r"⁽.⁾(\d{4})البيان", " ".join(a.text for a in above))}
            if len(years) != 1 or i in (3, 4, 5) and len(months) != 1:
                return
            paths.append([next(iter(years)), *[_AR[_MONTHS.index(m)] + " / " + m for m in months]])
        if not any(re.search(r"End\s*-\s*" + paths[3][-1][-3:], a.text) for a in above):
            return
        for i in (1, 2):
            paths[i].insert(0, "الجملة حتى نهاية " + paths[3][-1])
        rows = []
        for idx, line in zip(candidates, lines):
            r = cells[idx]
            fragments = [v for v in r[1:-1] if v.strip()]
            ar, *tail = r[-1].splitlines()
            if [s.text for s in line] != [*fragments[:-1], fragments[-1] + "".join(tail)]:
                return
            context = [v[-1] for v in cells[:idx] if v[0] and v[-1] and not any(v[1:-1])]
            title = " · ".join(dict.fromkeys([*context[:1], *context[-1:], ar])).replace("ـ", "")
            rows.append([r[0], *[s.text for s in line], title])
        return [["Item"], *paths, ["البيان"]], rows, candidates
    if "Weights" in text and "Prev. Q" in text:
        lines = _body(ss, box, 6)
        if len(lines) < 4 or len(lines) != len(cells) - 2:
            return
        paths = _quarter_headers(ss, lines)
        if not paths:
            return
        rows = []
        for i, line in enumerate(lines):
            y = line[0].y
            start = (lines[i - 1][0].y + y) / 2 if i else y - 7
            end = (lines[i + 1][0].y + y) / 2 if i + 1 < len(lines) else y + 12
            flank = sorted([s for s in ss if start < s.y < end and s.number is None], key=lambda s: s.y)
            en = " ".join(s.text for s in flank if s.x < line[0].x)
            ar = " ".join(s.text for s in flank if s.x > line[-1].x)
            if not ar or not en:
                return
            rows.append([en, *[a.text for a in line], _label(ar)])
        return [["Item"], *paths, ["البيان"]], rows, list(range(1, len(cells) - 1))


def _section_labels(t: Table) -> Table:
    """Disambiguate repeated bilingual rows using only explicit source subheadings."""
    if len(t.cells) < 6 or not any(row and "Item" in row[0] for row in t.cells[:4]):
        return t
    cells = [r.copy() for r in t.cells]
    current = None
    by_label = defaultdict(list)
    for i, r in enumerate(cells):
        if len(r) < 5 or not r[0]:
            continue
        name = r[0].strip()
        arabic = next((v for v in reversed(r[1:]) if _ARABIC.search(v)), "")
        if not arabic:
            continue
        if (
            not any(literal_number(v) is not None for v in r[1:-1])
            and sum(bool(v.strip()) for v in r) <= 2
            and re.search("[A-Za-z]", name)
            or re.match(r"^\([A-Z]\)\s|^\d+\s*[-)(]\s*", name)
        ):
            current = (name, arabic)
            continue
        if current and r[-1] and sum(literal_number(v) is not None for v in r[1:-1]) >= 3:
            by_label[re.sub("[^a-z]", "", name.lower())].append((i, current))
    changed = False
    for label, occurrences in by_label.items():
        if not label or len({parent for _, parent in occurrences}) < 2:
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
    if not cells or not t.bbox or len(cells) < 8:
        return
    if result := _rebuild(t, ss):
        paths, rows, ids = result
        notes = [cells[-1][0]] if not any(cells[-1][1:]) else []
        return paths, rows, [cells[0][0].splitlines()[0], *notes]
    width = len(cells[0])
    if width < 5 or any(len(r) != width for r in cells):
        return
    if not ("Item" in " ".join(r[0] for r in cells[:4]) and "البيان" in " ".join(r[-1] for r in cells[:4])):
        return
    if not (t.requires_review or any(v.startswith("0\n") for v in cells[1]) or "Flow" in " ".join(cells[1])):
        return
    # Validate intact rows against the native text layer before detaching
    # a graph, section title or duplicated zero trapped in a header.
    ids = [i for i, r in enumerate(cells) if all(literal_number(v) is not None for v in r[1:-1])]
    if len(ids) < 5 or ids[0] < 2:
        return
    nums = Counter(v.number for v in ss if v.number is not None)
    words = " ".join(s.text for s in ss)
    if any(v not in words and literal_number(v) not in nums for i in ids for v in cells[i][1:-1]):
        return
    heads = cells[1 : ids[0]]
    heads = [r for r in heads if sum(bool(v) for v in r) >= 2 and not (r[0] and r[-1] and not any(r[1:-1]))]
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
    if not t.bbox or not t.cells or len(t.cells[0]) < 4 or not any("الربع" in v for row in t.cells[:3] for v in row):
        return t
    titles = [
        s
        for s in ss
        if s.size >= 12
        and _ARABIC.search(s.text)
        and not re.search(r"\d", s.text)
        and s.x > t.bbox[0] + 0.62 * (t.bbox[2] - t.bbox[0])
        and t.bbox[1] <= s.y < t.bbox[1] + 0.18 * (t.bbox[3] - t.bbox[1])
    ]
    titles = [
        s
        for s in titles
        if any(
            a is not s and abs(a.y - s.y) < 0.5 * s.size and abs(a.x - s.x) < s.size and a.text != s.text
            for a in titles
        )
    ]
    if (
        len(titles) < 2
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
    if t.header_row_count >= 2:
        axis = cells[t.header_row_count - 1]
        years = cells[t.header_row_count - 2]
        dims = sum(h.startswith("الربع") for h in axis)
        if dims < 3 or any(not h.startswith("الربع") for h in axis[:dims]):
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
        if r[-1] and sum(literal_number(v) is not None for v in r) >= 3:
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
                and len(t.cells) > 6
                and "Weights" in t.text
                for t in page.tables
            )
        ):
            continue
        if b.bbox and any(
            (Rect(b.bbox) & Rect(t.bbox)).get_area() > 0.84 * max(1, Rect(b.bbox).get_area()) for t in additions
        ):
            if b.kind != "image" or b.role == "chart":
                continue
        if isinstance(b, Table):
            if not any("Total (End" in s.text and "البيان" in s.text for s in ss):
                b = _section_labels(b)
            if result := _regular(b, ss):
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
            if s.number is not None and 0.12 * page.height < s.y < 0.95 * page.height and not _YEAR.fullmatch(s.text)
        ]
        if all(
            any(
                t.bbox and Rect(t.bbox).contains((s.x, s.y)) and not t.requires_review
                for t in blocks
                if isinstance(t, Table)
            )
            or s.size >= 11
            and s.number is not None
            and s.number < 100
            and s.y < page.height * 0.25
            and any(a.size > 12 and abs(a.y - s.y) < 3 and _ARABIC.search(a.text) for a in ss)
            for s in observed
        ):
            plan.pop("visual_page_review")
    return replace(page, blocks=blocks, text="\n\n".join(b.text for b in blocks if b.text), processing=plan)
