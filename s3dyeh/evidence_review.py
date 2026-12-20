"""Conservative safeguards for evidence shared by multiple PDF blocks."""

from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal, localcontext
from typing import Any

from . import defaults
from .book import search_key
from .resources import VOCABULARY
from .statistical_checks import literal_number

# Extraction tolerances and evidence requirements.
_MIN_NUMERIC_COPY_MATCHES = 2


_MIN_SOURCE_OVERLAP = 0.6

Record = dict[str, Any]
_NUM = re.compile(r"(?<!\w)[+−-]?\d+(?:[,٬٫.]\d+)*(?!\w)")
_MEASURE = re.compile(
    VOCABULARY["unit_pattern"],
    re.I,
)


def _check_chart_grid(chart: Record, rows: list[list[str]]) -> str | None:
    categories = chart.get("categories", [])
    series = chart.get("series", [])
    if not categories or not series:
        return None
    if len(rows[0]) != len(series) + 1:
        return "series_count_mismatch"
    labels = [search_key(str(c)) for c in categories]
    keyed = {search_key(r[0]): r for r in rows[1:]}
    if len(keyed) != len(rows) - 1 or set(keyed) != set(labels):
        return "category_mismatch"
    used = set()
    for line in series:
        if len(series) == 1:
            column = 1
        else:
            names = {search_key(s) for s in line.get("label", "").split("/")}
            matches = [i for i, v in enumerate(rows[0]) if i and search_key(v) in names]
            if len(matches) != 1 or matches[0] in used:
                return "legend_mismatch"
            column = matches[0]
            used.add(column)
        estimates = line.get("estimates", [])
        printed = line.get("values", [])
        for i, key in enumerate(labels):
            v = literal_number(keyed[key][column])
            if v is None:
                return "missing_value"
            if i < len(printed) and printed[i]:
                reference = literal_number(printed[i])
                if reference is None or v * line.get("source_divisor", 1) != reference:
                    return "source_mismatch"
            elif i < len(estimates) and line.get("resolution"):
                if abs(float(v) - estimates[i]) > line["resolution"]:
                    return "geometry_mismatch"
            else:
                return "unverified_value"
    return None


def screen_suggestion(item: Record, review: Record) -> Record:
    """A rectangular generation is not a verification of the printed categories."""
    if review["status"] != "candidate":
        return review
    rows = review.get("cells", [])
    cells = [value.strip() for row in rows for value in row if value.strip()]
    reason = None
    if not cells:
        reason = "empty_cells"
    elif item["role"] == "chart":
        categories = item.get("chart_data", {}).get("categories", [])
        labels = {search_key(v) for v in cells if search_key(v)}
        if not any(literal_number(v) is not None for v in cells):
            reason = "no_numeric_values"
        elif categories and not all(
            any(f" {label} " in f" {search_key(str(category))} " for label in labels) for category in categories
        ):
            reason = "category_mismatch"
        else:
            reason = _check_chart_grid(item.get("chart_data", {}), rows)
    if reason:
        return {**review, "status": "rejected", "reason": reason}
    return review


def reconcile(table: Record) -> None:
    """Explain arithmetic discrepancies without relaxing the release threshold.

    Try the hypothesis that integer measurements were rounded to whole
    displayed units. Never apply that hypothesis to an unlabelled count.
    """
    cells = table["cells"]
    for check in table["checks"]:
        if check["status"] != "mismatch":
            continue
        r, c = check["target"]
        with localcontext() as ctx:
            ctx.prec = defaults.DECIMAL_PRECISION
            delta = Decimal(check["observed"]) - Decimal(check["expected"])
            detail = {"delta": str(delta), "classification": "unresolved_conflict"}
            check["reconciliation"] = detail
            if check["rule"] == "female_share" or check.get("prior_operands"):
                continue
            axis = " ".join(table["column_paths"][c])
            # A section heading can specify a different unit from its neighbours.
            heading = next((row[0] for row in reversed(cells[:r]) if row and row[0] and not any(row[1:-1])), "")
            unit = " ".join([axis, heading, *table.get("unit_text", []), *table.get("caption_text", [])])
            if not _MEASURE.search(unit):
                continue
            values = [literal_number(cells[i][j]) for i, j in [check["target"], *check["operands"]]]
            if None in values:
                continue
            bound = sum(Decimal("0.5").scaleb(v.as_tuple().exponent) for v in values)
            detail["measurement_rounding_bound"] = str(bound)
            if abs(delta) <= bound:
                detail["classification"] = "possible_measurement_rounding"


def _numbers(text: str) -> set[Decimal]:
    return {n for s in _NUM.findall(text) if (n := literal_number(s)) is not None}


def _covered(box: list[float], parent: list[float]) -> bool:
    x, y, right, bottom = box
    w = min(right, parent[2]) - max(x, parent[0])
    h = min(bottom, parent[3]) - max(y, parent[1])
    return w > 0 and h > 0 and w * h >= _MIN_SOURCE_OVERLAP * (right - x) * (bottom - y)


def quarantine_copies(tables: list[Record], passages: list[Record]) -> int:
    """Quarantine overlapping copies of excluded values, before sentence/triple extraction."""
    candidates = defaultdict(list)
    for t in tables:
        if not t["requires_review"] or not t["bbox"]:
            continue
        for row in t["row_quality"]:
            if not row["excluded_columns"]:
                continue
            cells = t["cells"][row["row"]]
            blocked = _numbers(" ".join(cells[c] for c in row["excluded_columns"]))
            if blocked:
                candidates[t["page"]].append((t, row["row"], blocked, _numbers(" ".join(cells))))
    count = 0
    for p in passages:
        if "start" not in p or not p["bbox"] or p["page"] not in candidates:
            continue
        numbers = _numbers(p["text"])
        if not numbers:
            continue
        matches = []
        for t, row, blocked, values in candidates[p["page"]]:
            if not numbers & blocked or not _covered(p["bbox"], t["bbox"]):
                continue
            # A single shared year in prose is insufficient. A standalone
            # numeric fragment inside the source region is itself a copy.
            tokens = f" {search_key(p['text'])} "
            label_match = any(
                any(ch.isalpha() for ch in cell) and f" {search_key(cell)} " in tokens for cell in t["cells"][row]
            )
            if label_match or len(numbers & values) >= _MIN_NUMERIC_COPY_MATCHES or not any(ch.isalpha() for ch in p["text"]):
                matches.append({"table_id": t["id"], "row": row})
        if matches:
            p.update(requires_review=True, review_reasons=["quarantined_table_copy"], review_sources=matches)
            count += 1
    return count
