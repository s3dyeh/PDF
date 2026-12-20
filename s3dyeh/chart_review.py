"""Read-only checks of individual points on charts that failed whole-chart verification."""

from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal
from typing import Any

from . import defaults
from .book import search_key
from .currencies import MENTION
from .digits import normalize_digits
from .resources import UNIT_RULES, VOCABULARY, YEAR_PATTERN
from .semantic_facts import printed_currency
from .statistical_checks import literal_number, year

# Extraction tolerances and evidence requirements.
_MIN_PAIRED_REVIEW_ROW_COLUMNS = 2
_MIN_PREFIX_LABEL_CHARACTERS = 3


_TABLE_SEARCH_PAGES = 10

_MIN_TRAJECTORY_POINTS = 3
_MIN_TRAJECTORY_AGREEMENT = 0.6

Record = dict[str, Any]


def _name(raw: str) -> str:
    return re.sub(r"[\W_]+", "", search_key(re.sub(r"^[IVX]+\.\s+", "", raw)))


def _ref(t: Record, row: int, col: int) -> Record:
    return {"locator": t["locator"], "table_id": t["id"], "row": row, "column": col, "value": t["cells"][row][col]}


def _years(line: Record, periods: list[str], tables: list[Record], figure: Record) -> list[Record]:
    """Only compare the same named metric, period and scale. Require a unique matching trajectory."""
    name = _name(line.get("possible_label") or line.get("label", "").split("/")[-1])
    estimates = line.get("estimates", [])
    tolerance = line.get("resolution")
    if not name or not tolerance or len(estimates) != len(periods):
        return []
    options = {}
    target = printed_currency(figure["text"])
    if not target and MENTION.search(figure["text"]):
        return []
    for table in tables:
        distance = abs(table["page"] - figure["page"])
        caption = " ".join([*table.get("caption_text", []), table.get("unit_label", "")])
        source = printed_currency(caption)
        if not source and MENTION.search(caption):
            continue
        divisor = 1
        if source and target:
            if source[1].code != target[1].code or target[1].scale % source[1].scale:
                continue
            divisor = target[1].scale // source[1].scale
        elif distance > 1:
            continue
        for r, row in enumerate(table["cells"]):
            if not row or _name(row[0]) != name:
                continue
            candidate = []
            for c, path in enumerate(table["column_paths"]):
                if c >= len(row) or "%" in "".join(path) or "٪" in "".join(path):
                    continue
                years = [str(year(v)) for v in path if year(v)]
                if len(years) != 1 or years[0] not in periods or (v := literal_number(row[c])) is None:
                    continue
                i = periods.index(years[0])
                agrees = abs(float(v) / divisor - estimates[i]) <= tolerance
                candidate.append(
                    {
                        "category": years[0],
                        "status": "consistent" if agrees else "conflict",
                        "source": _ref(table, r, c),
                        "divisor": divisor,
                    }
                )
            if len(candidate) < _MIN_TRAJECTORY_POINTS or sum(
                p["status"] == "consistent" for p in candidate
            ) < _MIN_TRAJECTORY_AGREEMENT * len(candidate):
                continue
            for point in candidate:
                options.setdefault(point["category"], []).append(point)
    return [values[0] for values in options.values() if len(values) == 1]


def _terms(text: str) -> set[str]:
    return set(re.findall(r"[^\W\d_]{3,}", search_key(text))) - {"the", "and", "for", "from"}


def _section_label(row: list[str]) -> bool:
    return bool(row and row[0].strip() and not any(literal_number(v) is not None for v in row[1:]))


def _paired_rows(rows: list[list[str]], start: int, heading: str, pair: tuple[str, str]) -> tuple[int, int] | None:
    """Find a complementary row pair within a printed parent and optional subheading."""
    first = start + 1
    if heading:
        matches = []
        for index in range(first, len(rows)):
            if not _section_label(rows[index]):
                continue
            if _name(rows[index][0]) == heading:
                matches.append(index)
            else:
                break
        if len(matches) != 1:
            return None
        first = matches[0] + 1
    indices = (first, first + 1)
    if indices[-1] >= len(rows):
        return None
    if not all(len(rows[i]) >= _MIN_PAIRED_REVIEW_ROW_COLUMNS and _name(rows[i][0]).rstrip("s") == label for i, label in zip(indices, pair, strict=True)):
        return None
    return indices


def _printed_scale(text: str) -> int | None:
    scales = {int(scale) for scale, pattern in UNIT_RULES["scale_aliases"].items()
              if re.search(r"(?<!\w)(?:" + pattern + r")(?!\w)", text, re.I)}
    return next(iter(scales)) if len(scales) == 1 else 1 if not scales else None


def _combined_series(figure: Record, line: Record, periods: list[str], tables: list[Record]) -> list[Record]:
    """Check explicitly complementary measures against a chart's named row groups."""
    text = search_key(figure["text"])
    terms = _terms(text)
    estimates, tolerance = line.get("estimates", []), line.get("resolution")
    label = _name(line.get("label", "").split("/")[-1])
    if not label or not line.get("legend") or not tolerance or len(estimates) != len(periods):
        return []
    target_scale = _printed_scale(text)
    if target_scale is None:
        return []
    candidates = {}
    for table in tables:
        period = str(table.get("reference_year", ""))
        caption = " ".join(table.get("caption_text", []))
        overlap = _terms(caption) & terms
        source_scale = _printed_scale(" ".join([caption, table.get("unit_label", "")]))
        if period not in periods or not overlap or source_scale is None or target_scale % source_scale:
            continue
        divisor = target_scale // source_scale
        totals = [i for i, path in enumerate(table["column_paths"])
                  if path and search_key(path[-1]) in VOCABULARY["totals"]]
        if len(totals) != 1:
            continue
        col = totals[0]
        rows = table["cells"]
        for i, row in enumerate(rows):
            if not _section_label(row) or not _name(row[0]).startswith(label):
                continue
            headings = []
            for sub in rows[i + 1:]:
                if not _section_label(sub):
                    continue
                name = _name(sub[0])
                if name and name in {_name(word) for word in terms}:
                    headings.append(name)
                else:
                    break
            heading = headings[0] if len(headings) == 1 else ""
            if len(headings) > 1:
                continue
            for pair in VOCABULARY["complementary_row_pairs"]:
                indices = _paired_rows(rows, i, heading, tuple(pair))
                if not indices or any(col >= len(rows[j]) for j in indices):
                    continue
                values = [literal_number(rows[j][col]) for j in indices]
                if None in values:
                    continue
                delta = abs(float(sum(values)) / divisor - estimates[periods.index(period)])
                candidates.setdefault(period, []).append((len(overlap), {
                    "category": period,
                    "status": "consistent" if delta <= tolerance else "conflict",
                    "operation": "_plus_".join(name + "s" for name in pair),
                    "divisor": divisor,
                    "operands": [_ref(table, j, col) for j in indices],
                }))
    points = []
    for options in candidates.values():
        best = max(score for score, _ in options)
        matches = [point for score, point in options if score == best]
        if len(matches) == 1:
            points.append(matches[0])
    return points


def _category_words(text: str) -> list[str]:
    return [s for s in re.findall(r"[^\W\d_]+", search_key(text)) if s not in {"and", "the", "of"}]


def _category_match(label: str, category: str) -> bool:
    """Compare printed labels, allowing unique word abbreviations in a chart legend."""
    for pattern in (r"[a-z]+", r"[\u0600-\u06ff]+"):
        left = [s for s in _category_words(label) if re.fullmatch(pattern, s)]
        right = [s for s in _category_words(category) if re.fullmatch(pattern, s)]
        if not left or not right:
            continue
        shorter, longer = sorted((left, right), key=len)
        if any(
            all(a == b or min(len(a), len(b)) >= _MIN_PREFIX_LABEL_CHARACTERS and (a.startswith(b) or b.startswith(a))
                for a, b in zip(shorter, longer[i:i + len(shorter)], strict=True))
            for i in range(len(longer) - len(shorter) + 1)
        ):
            return True
    return False


def _pie_sources(points: list[Record], period: str, tables: list[Record], figure: Record) -> None:
    """Bind printed percentages or a complete, named breakdown to the chart's categories."""
    captions = {t["id"]: search_key(" ".join(t.get("caption_text", []))) for t in tables}
    terms = _terms(figure["text"])
    direct = {i: [] for i in range(len(points))}
    derived = []
    for table in tables:
        caption = captions[table["id"]] + " " + captions.get(table.get("part", {}).get("previous_table_id"), "")
        if not (_terms(caption) & terms):
            continue
        paths, rows = table["column_paths"], table["cells"]
        for r, row in enumerate(rows):
            if not row:
                continue
            matches = [i for i, point in enumerate(points) if _category_match(row[0], point["category"])]
            if len(matches) != 1:
                continue
            for pct, amount in table.get("percentage_pairs", []):
                if amount < len(paths) and paths[amount] and str(year(paths[amount][0])) == period and pct < len(row) and literal_number(row[pct]) is not None:
                    direct[matches[0]].append(_ref(table, r, pct))
        # A printed period may be a column header, a row dimension or a table caption.
        body = [(r, row) for r, row in enumerate(rows) if r not in table.get("header_rows", [])]
        year_dimensions = [c for c, path in enumerate(paths) if any(search_key(v) in {"year", "السنة", "العام"} for v in path)]
        for c, path in enumerate(paths):
            if not path or c in year_dimensions or "%" in " ".join(path) or "٪" in " ".join(path):
                continue
            bound = str(table.get("reference_year", "")) == period or any(str(year(v)) == period for v in path)
            if not bound and not year_dimensions:
                continue
            score = len(_terms(" ".join(path)) & terms)
            # A named measure is required when several columns share one row period.
            if not bound and not score:
                continue
            values = {}
            duplicate = False
            label = ""
            for r, row in body:
                if not row or c >= len(row):
                    continue
                if row[0].strip():
                    label = row[0].strip()
                if not bound and not any(k < len(row) and str(year(row[k])) == period for k in year_dimensions):
                    continue
                value = literal_number(row[c])
                if value is None or value < 0 or not label:
                    continue
                if label in values:
                    duplicate = True
                    break
                values[label] = (value, r)
            if duplicate:
                continue
            totals = [k for k in values if search_key(k) in VOCABULARY["totals"]]
            if len(totals) != 1:
                continue
            total, total_row = values.pop(totals[0])
            if not total or sum(v for v, _ in values.values()) != total:
                continue
            groups = []
            used = set()
            residual = []
            for i, point in enumerate(points):
                if _name(point["category"].split("/")[-1]) in {"other", "others", "أخرى", "اخرى"} or set(_category_words(point["category"])) & {"other", "others", "أخرى", "اخرى"}:
                    residual.append(i)
                    groups.append([])
                    continue
                matches = [k for k in values if _category_match(k, point["category"])]
                if len(matches) != 1 or matches[0] in used:
                    break
                used.update(matches)
                groups.append(matches)
            if len(groups) != len(points) or len(residual) > 1:
                continue
            remaining = set(values) - used
            if residual:
                groups[residual[0]] = sorted(remaining)
            elif remaining:
                continue
            if not all(groups):
                continue
            refs = []
            for group in groups:
                share = (sum(values[k][0] for k in group) * defaults.PERCENT / total).quantize(Decimal("0.1"))
                refs.append({"derived_share": str(share), "denominator": _ref(table, total_row, c),
                             "operands": [_ref(table, values[k][1], c) for k in group]})
            derived.append((score, refs))
    if derived:
        best = max(score for score, _ in derived)
        options = [refs for score, refs in derived if score == best]
        if len(options) == 1:
            for point, ref in zip(points, options[0], strict=True):
                point.update(ref)
                if point["printed"]:
                    point["status"] = "consistent" if literal_number(point["printed"]) == literal_number(ref["derived_share"]) else "conflict"
    for i, matches in direct.items():
        if len(matches) == 1:
            points[i]["source"] = matches[0]
            if points[i]["printed"]:
                points[i]["status"] = "consistent" if literal_number(matches[0]["value"]) == literal_number(points[i]["printed"]) else "conflict"


def _pie(f: Record, line: Record, categories: list[str], tables: list[Record]) -> list[Record]:
    periods = set(re.findall(r"\b" + YEAR_PATTERN + r"\b", normalize_digits(f["text"])))
    points = []
    for category, value in zip(categories, line.get("values", [])):
        point = {"category": category, "printed": value, "status": "printed" if value else "missing_label"}
        if any(normalize_digits(str(d["category"])) == category for d in line.get("discrepancies", [])):
            point["status"] = "conflict"
        points.append(point)
    if len(periods) == 1:
        _pie_sources(points, periods.pop(), tables, f)
    return points


def point_audit(figure: Record, tables: list[Record]) -> Record:
    """Retain supporting cells only in review metadata. Never write model text into retrieval."""
    chart = figure.get("chart_data", {})
    categories = [normalize_digits(str(c)) for c in chart.get("categories", [])]
    nearby = [t for t in tables if not t["requires_review"] and abs(t["page"] - figure["page"]) <= _TABLE_SEARCH_PAGES]
    traces = []
    for line in chart.get("series", []):
        if line.get("kind") == "pie":
            points = _pie(figure, line, categories, nearby)
        elif line.get("method") == "source_table":
            points = [
                dict(category=cat, status="table_reference", source=ref)
                for cat, ref in zip(categories, line.get("sources", []))
            ]
        else:
            points = _years(line, categories, nearby, figure) or _combined_series(figure, line, categories, nearby)
        index = {p["category"]: p for p in points}
        traces.append(
            {
                "label": line.get("label", ""),
                "points": [index.get(c, dict(category=c, status="unsupported")) for c in categories],
            }
        )
    return {
        "review_only": True,
        "series": traces,
        "counts": dict(Counter(p["status"] for t in traces for p in t["points"])),
    }
