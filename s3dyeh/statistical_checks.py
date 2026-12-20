"""Conservative arithmetic checks on explicit statistical axes. Never impute a missing cell."""

from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal, localcontext
from typing import Any

from . import defaults
from .book import search_key
from .digits import numeric_literal
from .nationalities import complementary_groups, population
from .resources import VOCABULARY, YEAR_PATTERN
from .semantic_facts import _unit, monetary_unit

# Extraction tolerances and evidence requirements.
_MIN_CONTRADICTORY_TOTAL_COLUMNS = 3
_TOTAL_GROUP_PATH_DEPTH = 2
_MIN_ARITHMETIC_PARTS = 3
_MIN_COMPLETE_ARITHMETIC_ROWS = 2
_MIN_CHECK_BODY_ROWS = 3
_MIN_STATISTICAL_BODY_ROWS = 4

_MIN_STATISTICAL_PATH_COUNT = 6


_MONTHS = tuple(VOCABULARY["months"])
Record = dict[str, Any]
Coord = tuple[int, int]
_NUMBER = re.compile(r"[+\-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_TOTAL = frozenset(VOCABULARY["totals"])

_RATE = re.compile(VOCABULARY["non_additive_pattern"], re.I)
_PRICE = re.compile(VOCABULARY["price_pattern"], re.I)
_YEAR = re.compile(YEAR_PATTERN)
_FOOTNOTE = re.compile(r"⁽[⁰¹²³⁴⁵⁶⁷⁸⁹]+⁾|[¹²³⁴⁵⁶⁷⁸⁹]+$")


def literal_number(raw: str) -> Decimal | None:
    # Reject footnotes, scientific notation and ambiguous grouping. Keep exact decimal precision.
    text = numeric_literal(raw.strip()).removesuffix("%").strip()
    text = re.sub(r"^([+-])\s+(?=\d)", r"\1", text)
    if len(text) > defaults.MAX_LITERAL_CHARACTERS or not _NUMBER.fullmatch(text):
        return None
    return Decimal(text.replace(",", ""))


def year(raw: str) -> int | None:
    label = search_key(_FOOTNOTE.sub("", raw.strip())).strip("*").strip()
    return int(label) if _YEAR.fullmatch(label) else None


def annual_percentages(paths: list[list[str]]) -> dict[int, int]:
    """Accept only a complete, repeated (% , year) axis bounded by text labels."""
    if (
        len(paths) < _MIN_STATISTICAL_PATH_COUNT
        or len(paths) % 2
        or not all(
            any(ch.isalpha() for ch in " ".join(p)) for p in (paths[0], paths[-1])
        )
    ):
        return {}
    pairs = {}
    for i in range(1, len(paths) - 1, 2):
        if (
            paths[i] not in (["%"], ["٪"])
            or len(paths[i + 1]) != 1
            or year(paths[i + 1][0]) is None
        ):
            return {}
        pairs[i] = i + 1
    if len({year(paths[c][0]) for c in pairs.values()}) != len(pairs):
        return {}
    return pairs


def _role(label: str) -> str:
    key = search_key(label)
    tokens = set(re.findall(r"\w+", key))
    if tokens & frozenset(VOCABULARY["female_labels"]):
        return "female"
    if tokens & frozenset(VOCABULARY["male_labels"]):
        return "male"
    if key in _TOTAL or tokens & frozenset(VOCABULARY["total_tokens"]):
        return "total"
    return ""


def contradictory_total(row: list[str]) -> bool:
    """Do not treat a bilingual total as an ordinary named category."""
    if len(row) < _MIN_CONTRADICTORY_TOTAL_COLUMNS or not any(literal_number(x) is not None for x in row[1:-1]):
        return False
    left, right = search_key(row[0]), search_key(row[-1])
    return bool(
        right in _TOTAL
        and re.fullmatch(r"[a-z ]+", left)
        and "total" not in left
        and left not in _TOTAL
    )


def column_context(path: list[str]) -> Record:
    text = " ".join(path)
    context: Record = {}
    if "%" in text or "٪" in text:
        context["unit"] = "%"
    gender = _role(text)
    if gender in {"female", "male"}:
        context["gender"] = gender
    groups = {group for label in path if (group := population(label))}
    if len(groups) == 1:
        context["nationality"] = groups.pop().label
    return context


def table_context(lines: list[str], paths: list[list[str]]) -> Record:
    """Only a standalone year can supply the period for a single-period table."""
    labels = [s.strip() for line in lines for s in line.splitlines() if s.strip()]
    result: Record = {}
    years = {n for label in labels if (n := year(label)) is not None}
    for label in labels:
        match = re.search(VOCABULARY["reference_date_pattern"], search_key(label))
        if match:
            years.add(int(match[1]))
    if len(years) == 1 and not any(
        year(v) or re.search(VOCABULARY["year_heading_pattern"], search_key(v))
        for path in paths
        for v in path
    ):
        result["reference_year"] = years.pop()
    headers = frozenset(VOCABULARY["unit_headers"])
    units = [
        line
        for line in lines
        if search_key(line).strip(".") in headers
        or monetary_unit(line)
        or ((unit := _unit(line)) and unit.code and unit.scale > 1)
    ]
    if len(units) == 1:
        result["unit_label"] = units[0].strip()
    return result


def _axes(paths: list[list[str]]) -> dict[tuple[str, ...], dict[str, list[int]]]:
    groups: dict[tuple[str, ...], dict[str, list[int]]] = {}
    for c, path in enumerate(paths):
        if not path:
            continue
        field = _role(path[-1])
        if not field:
            continue
        parent = path[:-1]
        # Some PDFs put Arabic and English equivalents on separate header tiers.
        if (
            parent
            and field == _role(parent[-1])
            and search_key(parent[-1]) in frozenset(VOCABULARY["demographic_headings"])
        ):
            parent = parent[:-1]
        if _RATE.search(" ".join(path)):
            if field != "female" or not any(s in " ".join(path) for s in "%٪"):
                continue
            field = "female_share"
        group = groups.setdefault(tuple(map(search_key, parent)), {})
        group.setdefault(field, []).append(c)
    return groups


def additive_column(path: list[str]) -> bool:
    label = " ".join(path)
    return bool(path) and not _RATE.search(label) and not _PRICE.search(label)


def distribution_columns(
    cells: list[list[str]], paths: list[list[str]], body: list[int]
) -> set[int]:
    """Recognize separately normalized distributions, not additive population counts."""
    if len(body) < _MIN_STATISTICAL_BODY_ROWS or not any(search_key(s) in _TOTAL for s in cells[body[-1]]):
        return set()
    if any(len(cells[i]) != len(paths) for i in body):
        return set()
    for group in _axes(paths).values():
        fields = ("total", "female", "male")
        if any(len(group.get(key, [])) != 1 for key in fields):
            continue
        cols = [group[key][0] for key in fields]
        if any(
            j not in cols and any(literal_number(cells[r][j]) is not None for r in body)
            for j in range(len(paths))
        ):
            continue
        values = [[literal_number(cells[r][j]) for j in cols] for r in body]
        if values[-1] != [defaults.PERCENT] * 3:
            continue
        if any(
            v is None or not 0 <= v <= defaults.PERCENT for row in values for v in row
        ):
            continue
        if not all(any(v != int(v) for v in series) for series in zip(*values)):
            continue
        if not all(min(a, b) <= total <= max(a, b) for total, a, b in values):
            continue
        if all(
            sum_result(last, list(parts))["status"] != "mismatch"
            for *parts, last in zip(*values)
        ):
            return set(cols)
    return set()


def printed_sum_gap(
    total: Decimal, parts: list[Decimal], *, shares: bool = False
) -> Decimal | None:
    """Return the signed rounding gap when a published breakdown is usable.

    The RAG views allow half of the finest printed unit per term, including
    the total. Shares also need a positive base, bounded amounts and a small
    relative gap. Signed balance equations can contain negative terms.
    """
    if not parts:
        return None
    gap = sum(parts) - total
    exponent = min(v.as_tuple().exponent for v in (total, *parts))
    tolerance = Decimal("0.5").scaleb(exponent) * (len(parts) + 1)
    if abs(gap) > tolerance:
        return None
    if shares and (
        total <= 0
        or any(value < 0 or value > total for value in parts)
        or abs(gap) * defaults.PERCENT > total * defaults.MAX_RECONCILIATION_PERCENT
    ):
        return None
    return gap


def sum_result(actual: Decimal, operands: list[Decimal]) -> Record:
    """Count integers exactly and allow half a printed decimal unit per rounded term."""
    with localcontext() as ctx:
        ctx.prec = defaults.DECIMAL_PRECISION
        expected = sum(operands, Decimal(0))
        tolerance = sum(
            (
                Decimal("0.5").scaleb(v.as_tuple().exponent)
                for v in [actual, *operands]
                if v.as_tuple().exponent < 0
            ),
            Decimal(0),
        )
        delta = abs(expected - actual)
        return {
            "observed": str(actual),
            "expected": str(expected),
            "tolerance": str(tolerance),
            "status": "exact"
            if not delta
            else "rounded"
            if delta <= tolerance
            else "mismatch",
        }


def arithmetic(
    cells: list[list[str]],
    paths: list[list[str]],
    body: list[int],
    dimensions: list[int],
    context: list[str],
    *,
    flat_columns: bool = True,
) -> list[Record]:
    """Generate auditable equations. A missing operand makes a check inapplicable."""
    if not body or _RATE.search(" ".join(context)):
        return []
    numbers = {
        (r, c): v
        for r in body
        for c, value in enumerate(cells[r])
        if (v := literal_number(value)) is not None
    }
    checks = []

    def check(rule: str, target: Coord, parts: list[Coord]) -> None:
        if target not in numbers or any(p not in numbers for p in parts):
            return
        actual = numbers[target]
        operands = [numbers[p] for p in parts]
        if rule == "female_share":
            with localcontext() as ctx:
                ctx.prec = defaults.DECIMAL_PRECISION
                if operands[1] <= 0:
                    return
                expected = operands[0] * defaults.PERCENT / operands[1]
                tolerance = Decimal("0.5").scaleb(actual.as_tuple().exponent)
                delta = abs(expected - actual)
                result = {
                    "observed": str(actual),
                    "expected": format(expected, ".16g"),
                    "tolerance": str(tolerance),
                    "status": "exact"
                    if not delta
                    else "rounded"
                    if delta <= tolerance
                    else "mismatch",
                }
        else:
            if any(
                cells[r][c].strip().endswith(("%", "٪")) for r, c in [target, *parts]
            ):
                return
            result = sum_result(actual, operands)
        checks.append(
            {
                "rule": rule,
                "target": list(target),
                "operands": [list(p) for p in parts],
                **result,
            }
        )

    # A shared parent and complete, named additive axis establish a column total.
    if (
        len(paths) >= _MIN_STATISTICAL_PATH_COUNT
        and len(paths[1]) == _TOTAL_GROUP_PATH_DEPTH
        and _role(paths[1][-1]) == "total"
        and additive_column(paths[1])
        and all(
            len(path) == _TOTAL_GROUP_PATH_DEPTH and path[0] == paths[1][0] for path in paths[2:-1] if path
        )
    ):
        parts = [i for i in range(2, len(paths) - 1) if paths[i]]
        if (
            len(parts) >= _MIN_ARITHMETIC_PARTS
            and all(additive_column(paths[c]) and not _role(paths[c][-1]) for c in parts)
            and len({search_key(paths[c][-1]) for c in parts}) == len(parts)
        ):
            complete = [r for r in body if (r, 1) in numbers and all((r, c) in numbers for c in parts)]
            supported = sum(sum_result(numbers[r, 1], [numbers[r, c] for c in parts])["status"] != "mismatch"
                            for r in complete)
            # Confirm the proposed breakdown from independent complete rows before auditing conflicts.
            if len(complete) >= _MIN_COMPLETE_ARITHMETIC_ROWS and supported * 2 >= len(complete):
                for r in complete:
                    check("grouped_column_total", (r, 1), [(r, c) for c in parts])
    monthly_targets = set()
    if paths and paths[0] and search_key(paths[0][-1]) == VOCABULARY["month_heading"]:
        for i, r in enumerate(body):
            if i < len(_MONTHS) or search_key(cells[r][0]) not in _TOTAL:
                continue
            months = body[i - len(_MONTHS) : i]
            if tuple(cells[j][0].strip().casefold() for j in months) != _MONTHS:
                continue
            for c, path in enumerate(paths):
                if (
                    path
                    and c not in dimensions
                    and not _RATE.search(" ".join(path))
                    and not _PRICE.search(" ".join(path))
                ):
                    check("monthly_total", (r, c), [(j, c) for j in months])
                    monthly_targets.add((r, c))
    groups = _axes(paths)
    distributions = distribution_columns(cells, paths, body) if groups else set()
    populations = {}
    total_group = None
    for group in groups.values():
        cols = {key: items[0] for key, items in group.items() if len(items) == 1}
        if not {"total", "male", "female"} <= cols.keys():
            continue
        if cols["total"] in distributions:
            for col in sorted(distributions):
                check("column_total", (body[-1], col), [(r, col) for r in body[:-1]])
            continue
        parent = paths[cols["total"]][0]
        if nationality := population(parent):
            populations[nationality] = cols
        elif _role(parent) == "total":
            total_group = cols
        for r in body:
            if any(_RATE.search(cells[r][i]) for i in dimensions):
                continue
            check(
                "gender_total",
                (r, cols["total"]),
                [(r, cols["female"]), (r, cols["male"])],
            )
            if "female_share" in cols:
                check(
                    "female_share",
                    (r, cols["female_share"]),
                    [(r, cols["female"]), (r, cols["total"])],
                )
    if (
        total_group
        and len(groups) == len(populations) + 1
        and complementary_groups(list(populations))
    ):
        for r in body:
            if any(_RATE.search(cells[r][i]) for i in dimensions):
                continue
            for field in ("total", "female", "male"):
                check(
                    "nationality_total",
                    (r, total_group[field]),
                    [(r, cols[field]) for cols in populations.values()],
                )
    # Sum down a column only for a single flat set of explicitly labelled categories.
    if not flat_columns or len(body) < _MIN_CHECK_BODY_ROWS or not dimensions:
        return checks
    axis = dimensions[0]
    if cells[body[-1]][axis].strip() in {"%", "٪"}:
        body = body[:-1]
    if len(body) < _MIN_CHECK_BODY_ROWS:
        return checks
    labels = [search_key(cells[r][axis]) for r in body]
    if (
        labels[-1] not in _TOTAL
        or len(set(labels)) != len(labels)
        or any(
            not v or v in _TOTAL or v.startswith(("-", "•")) or v.endswith((":", "-"))
            for v in labels[:-1]
        )
    ):
        return checks
    for c, path in enumerate(paths):
        if c in dimensions or c in distributions or not additive_column(path):
            continue
        if (body[-1], c) not in monthly_targets:
            check("column_total", (body[-1], c), [(r, c) for r in body[:-1]])
    return checks


def check_positions(check: Record) -> list[list[int]]:
    """A link from an earlier page contains local operands only."""
    return (
        [check["target"], *check["operands"]]
        if "target" in check
        else check["operands"]
    )


def checked_cells(checks: list[Record]) -> dict[Coord, str]:
    status: dict[Coord, set[str]] = defaultdict(set)
    for check in checks:
        for r, c in check_positions(check):
            status[r, c].add(check["status"])
    return {
        pos: "rounded" if "rounded" in values else "exact"
        for pos, values in status.items()
        if "mismatch" not in values
    }
