"""Conservative arithmetic checks on explicit statistical axes. Never impute a missing cell."""

from __future__ import annotations

import re
from calendar import month_name
from collections import defaultdict
from decimal import Decimal, localcontext
from typing import Any

from .book import search_key

Record = dict[str, Any]
Coord = tuple[int, int]
_NUMBER = re.compile(r"[+\-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_TRANSLATE = str.maketrans("٬٫−٪", ",.-%")
_TOTAL = {"total", "grand total", "الجملة", "المجموع", "الاجمالي", "الإجمالي", "الإجمالي العام", "الاجمالي العام"}
_TOTAL.update({"الجملة total", "total الجملة", "الإجمالي total", "المجموع total", "ttoottaall"})
_RATE = re.compile(
    r"[%٪]|\b(?:rates?|ratios?|averages?|index|share|density|per capita)\b|نسبة|معدل|متوسط|كثافة|مؤشر", re.I
)
_PRICE = re.compile(r"\bprices?\b|[أا]سعار|سعر", re.I)
_YEAR = re.compile(r"(?:19|20)\d{2}")
_FOOTNOTE = re.compile(r"⁽[⁰¹²³⁴⁵⁶⁷⁸⁹]+⁾|[¹²³⁴⁵⁶⁷⁸⁹]+$")


def literal_number(raw: str) -> Decimal | None:
    # Reject footnotes, scientific notation and ambiguous grouping. Keep exact decimal precision.
    text = raw.strip().translate(_TRANSLATE).removesuffix("%").strip()
    if len(text) > 40 or not _NUMBER.fullmatch(text):
        return None
    return Decimal(text.replace(",", ""))


def year(raw: str) -> int | None:
    label = search_key(_FOOTNOTE.sub("", raw.strip()))
    return int(label) if _YEAR.fullmatch(label) else None


def annual_percentages(paths: list[list[str]]) -> dict[int, int]:
    """Accept only a complete, repeated (% , year) axis bounded by text labels."""
    if (
        len(paths) < 6
        or len(paths) % 2
        or not all(any(ch.isalpha() for ch in " ".join(p)) for p in (paths[0], paths[-1]))
    ):
        return {}
    pairs = {}
    for i in range(1, len(paths) - 1, 2):
        if paths[i] not in (["%"], ["٪"]) or len(paths[i + 1]) != 1 or year(paths[i + 1][0]) is None:
            return {}
        pairs[i] = i + 1
    if len({year(paths[c][0]) for c in pairs.values()}) != len(pairs):
        return {}
    return pairs


def _role(label: str) -> str:
    key = search_key(label)
    tokens = set(re.findall(r"\w+", key))
    if tokens & {"female", "females", "إناث", "اناث"}:
        return "female"
    if tokens & {"male", "males", "ذكور"}:
        return "male"
    if key in _TOTAL or tokens & {"total", "الجملة", "المجموع", "الإجمالي", "الاجمالي"}:
        return "total"
    return ""


def contradictory_total(row: list[str]) -> bool:
    """Do not treat a bilingual total as an ordinary named category."""
    if len(row) < 3 or not any(literal_number(x) is not None for x in row[1:-1]):
        return False
    left, right = search_key(row[0]), search_key(row[-1])
    return bool(right in _TOTAL and re.fullmatch(r"[a-z ]+", left) and "total" not in left and left not in _TOTAL)


def column_context(path: list[str]) -> Record:
    text = " ".join(path)
    key = search_key(text)
    context: Record = {}
    if "%" in text or "٪" in text:
        context["unit"] = "%"
    gender = _role(text)
    if gender in {"female", "male"}:
        context["gender"] = gender
    if re.search(r"\b(?:expatriates?|وافد|وافدون|وافدين|non[- ]omanis?)\b", key):
        context["nationality"] = "Expatriate"
    elif re.search(r"\b(?:omanis?|عماني|عمانيون|عمانيين)\b", key):
        context["nationality"] = "Omani"
    return context


def table_context(lines: list[str], paths: list[list[str]]) -> Record:
    """Only a standalone year can supply the period for a single-period table."""
    labels = [s.strip() for line in lines for s in line.splitlines() if s.strip()]
    result: Record = {}
    years = {n for label in labels if (n := year(label)) is not None}
    for label in labels:
        match = re.search(r"(?:end of december|نهاية ديسمبر)\s+((?:19|20)\d{2})$", search_key(label))
        if match:
            years.add(int(match[1]))
    if len(years) == 1 and not any(
        year(v) or re.search(r"\b(?:years?|السنوات|السنة)\b", search_key(v)) for path in paths for v in path
    ):
        result["reference_year"] = years.pop()
    units = [
        line
        for line in lines
        if search_key(line).strip(".")
        in {
            "عدد no",
            "no. عدد",
            "no عدد",
            "عدد. no",
            "عدد",
            "no",
            "المعدل rate",
            "rate المعدل",
            "ton",
            "طن ton",
            "(000) طن (000) ton",
            "(000) ton (000) طن",
            "طن",
            "طن metric ton",
            "ميجاوات mw",
            "million",
            "مليون ر.ع m.n.r.o",
            "مليون ر.ع. mn.r.o",
            "mn. r.o مليون ر.ع",
            "kg",
            "km",
            "km²",
            "mw",
        }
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
        if parent and field == _role(parent[-1]) and search_key(parent[-1]) in {"إناث", "اناث", "ذكور", "الجملة"}:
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


def sum_result(actual: Decimal, operands: list[Decimal]) -> Record:
    """Count integers exactly and allow half a printed decimal unit per rounded term."""
    with localcontext() as ctx:
        ctx.prec = 100
        expected = sum(operands, Decimal(0))
        tolerance = sum(
            (Decimal("0.5").scaleb(v.as_tuple().exponent) for v in [actual, *operands] if v.as_tuple().exponent < 0),
            Decimal(0),
        )
        delta = abs(expected - actual)
        return {
            "observed": str(actual),
            "expected": str(expected),
            "tolerance": str(tolerance),
            "status": "exact" if not delta else "rounded" if delta <= tolerance else "mismatch",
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
    numbers = {(r, c): v for r in body for c, value in enumerate(cells[r]) if (v := literal_number(value)) is not None}
    checks = []

    def check(rule: str, target: Coord, parts: list[Coord]) -> None:
        if target not in numbers or any(p not in numbers for p in parts):
            return
        actual = numbers[target]
        operands = [numbers[p] for p in parts]
        if rule == "female_share":
            with localcontext() as ctx:
                ctx.prec = 100
                if operands[1] <= 0:
                    return
                expected = operands[0] * 100 / operands[1]
                tolerance = Decimal("0.5").scaleb(actual.as_tuple().exponent)
                delta = abs(expected - actual)
                result = {
                    "observed": str(actual),
                    "expected": format(expected, ".16g"),
                    "tolerance": str(tolerance),
                    "status": "exact" if not delta else "rounded" if delta <= tolerance else "mismatch",
                }
        else:
            if any(cells[r][c].strip().endswith(("%", "٪")) for r, c in [target, *parts]):
                return
            result = sum_result(actual, operands)
        checks.append({"rule": rule, "target": list(target), "operands": [list(p) for p in parts], **result})

    # Check a total over the explicitly named airports of a single flight panel.
    if (
        len(paths) >= 6
        and len(paths[1]) == 2
        and _role(paths[1][-1]) == "total"
        and re.search(r"\b(?:domestic|international) flights\b", paths[1][0], re.I)
        and all(len(path) == 2 and path[0] == paths[1][0] for path in paths[2:-1] if path)
    ):
        parts = [i for i in range(2, len(paths) - 1) if paths[i]]
        if len(parts) >= 3:
            for r in body:
                check("airport_total", (r, 1), [(r, c) for c in parts])
    monthly_targets = set()
    if paths and paths[0] and search_key(paths[0][-1]) == "month":
        for i, r in enumerate(body):
            if i < 12 or search_key(cells[r][0]) not in _TOTAL:
                continue
            months = body[i - 12 : i]
            if [cells[j][0].strip().casefold() for j in months] != [label.casefold() for label in month_name[1:]]:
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
    populations = {}
    for group in groups.values():
        cols = {key: items[0] for key, items in group.items() if len(items) == 1}
        if not {"total", "male", "female"} <= cols.keys():
            continue
        parent = paths[cols["total"]][0]
        nationality = column_context([parent]).get("nationality")
        if nationality:
            populations[nationality] = cols
        elif _role(parent) == "total":
            populations["total"] = cols
        for r in body:
            if any(_RATE.search(cells[r][i]) for i in dimensions):
                continue
            check("gender_total", (r, cols["total"]), [(r, cols["female"]), (r, cols["male"])])
            if "female_share" in cols:
                check("female_share", (r, cols["female_share"]), [(r, cols["female"]), (r, cols["total"])])
    if len(groups) == 3 and set(populations) == {"total", "Omani", "Expatriate"}:
        for r in body:
            if any(_RATE.search(cells[r][i]) for i in dimensions):
                continue
            for field in ("total", "female", "male"):
                check(
                    "nationality_total",
                    (r, populations["total"][field]),
                    [(r, populations[k][field]) for k in ("Omani", "Expatriate")],
                )
    # Sum down a column only for a single flat set of explicitly labelled categories.
    if not flat_columns or len(body) < 3 or not dimensions:
        return checks
    axis = dimensions[0]
    if cells[body[-1]][axis].strip() in {"%", "٪"}:
        body = body[:-1]
    if len(body) < 3:
        return checks
    labels = [search_key(cells[r][axis]) for r in body]
    if (
        labels[-1] not in _TOTAL
        or len(set(labels)) != len(labels)
        or any(not v or v in _TOTAL or v.startswith(("-", "•")) or v.endswith((":", "-")) for v in labels[:-1])
    ):
        return checks
    for c, path in enumerate(paths):
        if c in dimensions or not additive_column(path):
            continue
        if (body[-1], c) not in monthly_targets:
            check("column_total", (body[-1], c), [(r, c) for r in body[:-1]])
    return checks


def check_positions(check: Record) -> list[list[int]]:
    """A link from an earlier page contains local operands only."""
    return [check["target"], *check["operands"]] if "target" in check else check["operands"]


def checked_cells(checks: list[Record]) -> dict[Coord, str]:
    status: dict[Coord, set[str]] = defaultdict(set)
    for check in checks:
        for r, c in check_positions(check):
            status[r, c].add(check["status"])
    return {
        pos: "rounded" if "rounded" in values else "exact" for pos, values in status.items() if "mismatch" not in values
    }
