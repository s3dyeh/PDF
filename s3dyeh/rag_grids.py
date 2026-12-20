"""Compact, cited Markdown views for questions spanning several source rows."""

from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal
from itertools import combinations
from typing import TYPE_CHECKING, Any

from . import defaults
from .evidence_chunks import _count
from .partition import optimal_ranges
from .rag_fields import _join, _plain, _units, _value
from .statistical_checks import _role
from .statistical_checks import year as printed_year

# Extraction tolerances and evidence requirements.
_MIN_PERIOD_PANEL_VALUES = 2
_MIN_PERIOD_PANEL_ROWS = 2
_MIN_ANNUAL_GRID_COLUMNS = 2
_MIN_ANNUAL_GRID_ROWS = 2
_MIN_SERIES_GRID_SERIES = 2
_MIN_SERIES_GRID_DATES = 2
_MIN_SERIES_GRID_RANGE_LENGTH = 2


if TYPE_CHECKING:
    from .rag_markdown import _Markdown

Record = dict[str, Any]


def _panel_references(md: _Markdown) -> tuple[dict, dict]:
    """Index alternative spellings from released tables, never their amounts."""
    # A code alone is not a key across tables. Require the very same
    # description and code, and cite the alternate label independently.
    references = defaultdict(dict)
    for tid, rows in md.period_labels.items():
        if md.profiles[tid]["status"] != "released":
            continue
        for labels in rows.values():
            for code_label in labels:
                number = re.fullmatch(r"[^\d]+\s+(\d+)", code_label)
                if number:
                    for description in labels:
                        if description.strip() and not re.search(r"\d", description):
                            references[number[1], description.casefold()][_plain(code_label)] = md.profiles[tid]["ref"]

    # Column headings sometimes appear as expanded bilingual row names in
    # other tables. Only use exact English text plus a matching Arabic word.
    columns_by_name = defaultdict(set)
    for mid, member in md.members.items():
        name = re.sub(r"^\d+\s*\.\s*", "", member["label"]).casefold()
        for alias in member.get("aliases", ()):
            if mid not in md.member_tables:
                continue
            for tid in md.member_tables[mid]:
                if not md.tables[tid]["column_paths"] or md.profiles[tid]["status"] == "withheld":
                    continue
                right = md.tables[tid]["column_paths"][-1]
                axis = _plain(" ".join(right))
                columns_by_name[name].add((re.sub(r"^\d+\s*\.\s*", "", alias), axis))
    return references, columns_by_name


def _column_variants(names: list[str], index: dict, is_total: bool) -> list[str]:
    variants = []
    for name in names:
        if _role(name) == "total":
            continue
        latin = " ".join(re.findall("[a-z]+", name.casefold()))
        arabic = set(re.findall("[ء-ي]+", name))
        if not arabic or not latin:
            continue
        for variant, axis in sorted(index.get(latin, ())):
            if arabic.issubset(variant.split()):
                if variant not in name:
                    variants.append(_plain(variant))
                if is_total and axis:
                    variants.append(axis)
    return variants


def period_panels(md: _Markdown) -> tuple[list[str], list[str]]:
    """Pivot repeated wide rows by year within one table.

    Keep the same label columns, measurement columns and scale. A missing
    column changes the grouping key. Never backfill or merge across tables.
    """
    references, columns_by_name = _panel_references(md)
    totals, details = [], []
    for tid, table in md.tables.items():
        periods = table.get("year_columns", [])
        if len(periods) != 1 or md.profiles[tid]["status"] != "released":
            continue
        groups = defaultdict(list)
        for pid in table["passage_ids"]:
            p = md.passages.get(pid)
            if not p or "row" not in p or p.get("review_status") == "partial":
                continue
            facts = [*md.inherited[tid, p["row"]], *md.rows[pid]]
            year = next((f for f in facts if f["column"] == periods[0]), None)
            values = [f for f in facts if "numeric_value" in f]
            if not year or len(values) < _MIN_PERIOD_PANEL_VALUES or any(f["id"] in md.ambiguous for f in values):
                continue
            units = {_units(f) for f in values}
            dates = {f.get("year") for f in values}
            if len(units) != 1 or not all(units) or dates != {printed_year(year["value"])} or None in dates:
                continue
            keys = sorted(
                (f["column"], " ".join(f["value"].split())) for f in facts if f != year and "numeric_value" not in f
            )
            if not keys or not any(any(c.isalpha() for c in val) for _, val in keys):
                continue
            # Published totals can have a merged label instead of a complete
            # coordinate. Display only the physical cells, never infer values.
            if any(f["id"] not in md.coordinates for f in values) and not any(_role(v) == "total" for _, v in keys):
                continue
            columns = tuple(sorted(f["column"] for f in values))
            groups[tuple(keys), columns, units.pop()].append(
                (dates.pop(), _value(year), p["row"] + 1, {f["column"]: f for f in values})
            )

        paths = table["column_paths"]
        for (keys, columns, unit), rows in groups.items():
            if len(rows) < _MIN_PERIOD_PANEL_ROWS or len({r[0] for r in rows}) != len(rows):
                continue
            rows.sort()
            names = [_plain(" / ".join(paths[col])) for col in columns]
            if not all(names) or len(set(names)) != len(names) or any("|" in s for s in names):
                continue
            is_total = any(_role(val) == "total" for _, val in keys)
            label = md.tr("rag.column_totals") if is_total else md.tr("rag.values_by_year")
            title = _join([label, *[_join([_plain(" ".join(paths[c])), _plain(val)], " = ") for c, val in keys]])
            links = {}
            for _, code in keys:
                if code.isdigit():
                    for _, name in keys:
                        links.update(references.get((code, name.casefold()), {}))
            if links:
                title += " · " + md.tr("rag.matching_code_and_label") + " · " + _join([*links, *links.values()])
            variants = _column_variants(names, columns_by_name, is_total)
            if variants:
                source_hint = md.tr("rag.related_labels") + " · " + _join(variants)
            else:
                source_hint = ""
            source = _join([md.captions.get(tid, ""), unit, md.profiles[tid]["ref"], f"PDF {table['source_page']}"])
            header = " | ".join(
                [md.tr("rag.item"), *(f"{date} ({md.tr('rag.row')} {row})" for _, date, row, _ in rows)]
            )
            lines = [header, " | ".join(["---"] * (len(rows) + 1))]
            for col, name in zip(columns, names):
                name = md.column_label(tid, col, name, is_total)
                lines.append(" | ".join([name, *(_value(row[col]) for _, _, _, row in rows)]))
            block = f"### {title}\n\n{source}\n\n" + "\n".join(lines)
            if source_hint and _count(block) + _count(source_hint) <= md.budget:
                block += "\n\n" + source_hint
            if _count(block) <= md.budget:
                (totals if is_total else details).append(block)
    return totals, details


def printed_code(member: Record) -> str:
    """A number must be printed unambiguously, including on any translated label."""
    labels = [member["label"], *member.get("aliases", [])]
    codes = [re.findall(r"(?<!\w)\d+(?!\w)", label) for label in labels]
    if not all(len(ns) == 1 and ns == codes[0] for ns in codes):
        return ""
    if not any(re.match(r"^\d+\s*[.)]", label) for label in labels):
        return ""
    return codes[0][0]


def annual_grids(md: _Markdown) -> list[str]:
    """Pivot a flat table of period rows into one panel per period.

    Never combine separate tables, omit an axis or substitute a missing cell.
    A printed code allows a smaller grid when long labels would split it.
    """
    panels = defaultdict(lambda: defaultdict(dict))
    for (metric, axis, level, fixed), items in md.groups.items():
        if level != 0 or md.dims[axis]["origin"] != "column:0" or len(fixed) != 1:
            continue
        dim, period = fixed[0]
        if md.dims[dim]["origin"] != "period:year" or not md.measures[metric]["header"]:
            continue
        for mid, fact in items:
            tid = fact["table_id"]
            if not md.tables[tid].get("year_columns") or md.profiles[tid]["status"] != "released":
                continue
            unit = _units(fact)
            if unit and not md.members[mid].get("parent_id"):
                panels[tid, axis, period, unit][mid][metric] = fact

    result = []
    for (tid, axis, period, unit), rows in panels.items():
        columns = list(next(iter(rows.values())))
        if len(columns) < _MIN_ANNUAL_GRID_COLUMNS or len(rows) < _MIN_ANNUAL_GRID_ROWS or any(set(row) != set(columns) for row in rows.values()):
            continue
        if any(len({f["row"] for f in row.values()}) != 1 for row in rows.values()):
            continue
        columns.sort(key=lambda k: next(iter(rows.values()))[k]["column"])
        names = [" / ".join(map(_plain, md.measures[k]["header"])) for k in columns]
        if len(set(names)) != len(names):
            continue
        label = md.axis_label(md.dims[axis])
        year = md.member(period)
        source = md.profiles[tid]["ref"] + f" · PDF {md.tables[tid]['source_page']} · {unit}"
        caption = md.captions.get(tid, "")
        if any("|" in name for name in [label, *names]):
            continue
        columns_text = " | ".join([label, *names])
        heading = "### " + _join([year, caption, md.tr("rag.group_comparison"), *names])
        codes = {mid: printed_code(md.members[mid]) for mid in rows}
        can_shorten = all(codes.values()) and len(set(codes.values())) == len(rows)
        formats = [False, True] if can_shorten else [False]
        for compact in formats:
            lines = []
            for mid, row in rows.items():
                name = codes[mid] if compact else md.member(mid).replace("|", r"\|")
                values = [_value(row[k]) for k in columns]
                lines.append(" | ".join([name, *values, str(row[columns[0]]["row"] + 1)]))
            header = f"{heading}\n\n{source}\n\n{columns_text} | {md.tr('rag.row_title')}\n" + " | ".join(
                ["---"] * (len(columns) + 2)
            )
            block = header + "\n" + "\n".join(lines)
            if _count(block) <= md.budget:
                result.append(block)
                break
        # Paired values use only the renderer's validated prior-year links.
        cells = [f for row in rows.values() for f in row.values()]
        if not all(
            (prev := md.previous.get(f["id"])) and prev["table_id"] == tid and _units(prev) == unit for f in cells
        ):
            continue
        heading = "### " + _join([f"{int(year) - 1} → {year}", caption, md.tr("rag.compare_group_values")])
        for compact in formats:
            lines = []
            for mid, row in rows.items():
                name = codes[mid] if compact else md.member(mid).replace("|", r"\|")
                values = [f"{_value(md.previous[row[k]['id']])} → {_value(row[k])}" for k in columns]
                lines.append(" | ".join([name, *values]))
            header = f"{heading}\n\n{source}\n\n{columns_text}\n" + " | ".join(["---"] * (len(columns) + 1))
            block = header + "\n" + "\n".join(lines)
            if _count(block) <= md.budget:
                result.append(block)
                break
    return result


def _observed_equations(
    series: dict, names: dict[str, str], targets: tuple[str, ...]
) -> tuple[str, str, str, str, Decimal] | None:
    """Find a unique pair explaining both a sum and a difference over time.

    Require independent variation, aligned units (checked by series_grid),
    several periods and a joint exact match. Report observed identities only.
    """
    if (
        len(series) < defaults.MIN_IDENTITY_PERIODS
        or len(names) < defaults.IDENTITY_SERIES
        or len(set(names.values())) != len(names)
    ):
        return None
    values = {m: tuple(Decimal(series[y][m][0]["numeric_value"]) for y in sorted(series)) for m in names}
    # Index candidate series by their first value. Derive the two operands
    # from the sum and difference instead of enumerating quadruples.
    precision = min(v.as_tuple().exponent for seq in values.values() for v in seq)
    quantum = Decimal(1).scaleb(precision)
    index = defaultdict(list)
    for m, seq in values.items():
        if len(set(seq)) > 1:
            index[seq[0]].append(m)

    def operand(estimate: Decimal) -> str | None:
        choices = [m for k in (-1, 0, 1) for m in index.get(estimate + k * quantum, ())]
        return choices[0] if len(choices) == 1 else None

    match = None
    for total, difference in combinations(targets, 2):
        a, b = values[total], values[difference]
        if abs(a[0]) < abs(b[0]):
            total, difference, a, b = difference, total, b, a
        # Rounded sums can put the estimated operands half a unit off-grid.
        left = operand(((a[0] + b[0]) / 2).quantize(quantum))
        right = operand(((a[0] - b[0]) / 2).quantize(quantum))
        if not left or not right or len({left, right, total, difference}) != defaults.IDENTITY_SERIES:
            continue
        x, y = values[left], values[right]
        if min(min(x), min(y)) < 0 or not any(i * y[0] != j * x[0] for i, j in zip(x, y)):
            continue
        errors = [max(abs(s - i - j), abs(d - i + j)) for s, d, i, j in zip(a, b, x, y)]
        if (
            min(errors) == 0
            and max(errors) <= quantum
            and all(e * defaults.PERCENT <= s * defaults.MAX_RECONCILIATION_PERCENT for e, s in zip(errors, a))
        ):
            if match is not None:
                return None
            match = total, difference, left, right, max(errors)
    return match


def series_grid(md: _Markdown, primary: tuple[str, ...], series: dict, title: str) -> list[str]:
    """Combine aligned years only when rows, labels and units stay stable."""
    if len(series) < _MIN_SERIES_GRID_SERIES:
        return []
    years = sorted(series)
    first = series[years[0]]
    unit = _units(first[primary[0]][0])
    if not unit:
        return []
    refs = defaultdict(list)
    for year in years:
        tid = series[year][primary[0]][0]["table_id"]
        refs[tid].append(str(year))
    if [y for group in refs.values() for y in group] != list(map(str, years)):
        return []  # Non-contiguous table runs would contradict the column order.
    currency = first[primary[0]][0].get("currency")
    display_unit = unit
    if currency and currency in md.currency_names:
        display_unit += f" ({md.currency_names[currency]})"
    source = _join(
        [
            display_unit,
            *(f"{md.profiles[t]['ref']} PDF {md.tables[t]['source_page']} ({' '.join(ys)})" for t, ys in refs.items()),
        ]
    )
    lines = {}
    names = {}
    for mid, (fact, alias) in first.items():
        if not all(
            mid in row and row[mid][1] == alias and row[mid][0]["row"] == fact["row"] and _units(row[mid][0]) == unit
            for row in series.values()
        ):
            continue
        name = _join([md.member(mid), md.member(alias) if alias else ""])
        names[mid] = name
        lines[mid] = f"- {fact['row'] + 1}. {name} = " + " / ".join(_value(series[y][mid][0]) for y in years)
    if not all(mid in lines for mid in primary):
        return []
    result = []
    if identity := _observed_equations(series, names, primary):
        total, difference, left, right, gap = identity
        sign = "≈" if gap else "="
        label = md.tr("rag.observed_formula_inferred_from_values")
        panel = "### " + _join([label, title, source])

        # Identify terms by their source rows, including the parent of a sub-item.
        def operand_name(mid: str) -> str:
            parent = md.members[mid].get("parent_id")
            return (md.member(parent) + " › " if parent else "") + names[mid].lstrip("- ")

        panel += f"\n\n- {names[total]} {sign} {operand_name(left)} + {operand_name(right)}"
        panel += f"\n- {names[difference]} {sign} {operand_name(left)} − {operand_name(right)}"
        if gap:
            panel += "\n\n" + md.tr("rag.maximum_discrepancy") + f" = {gap:,f}"
        # Keep both operands and results in the same passage.
        panel += "\n\n" + "\n".join(lines[m] for m in (left, right, total, difference))
        if md.fits(panel):
            result.append(panel)
    groups = [list(primary)]
    for parent in primary:
        children = [m for m in first if md.members[m].get("parent_id") == parent]
        if children and all(m in lines for m in children):
            groups.append([parent, *children])
    for group in groups:
        label = (
            md.tr("rag.annual_values_for_comparing_changes")
            if group == list(primary)
            else md.tr("rag.distinguish_the_total_from_its_components")
        )
        heading = "### " + _join([label, *(names[mid] for mid in group)])
        header = _join([heading, source]) + "\n\n" + title
        header += " · " + (
            md.tr("rag.component_years") if tuple(group) == primary else md.tr("rag.values_in_year_order")
        )
        grouped = {mid: [lines[mid]] for mid in group}
        space = md.budget - _count(header) - sum(_count(lines[mid]) for mid in group)
        if tuple(group) == primary:
            for mid, line in lines.items():
                parent = md.members[mid].get("parent_id")
                if parent in grouped and _count(line) <= space:
                    grouped[parent].append("  " + line)
                    space -= _count(line)
        if space >= 0:
            result.append(header + "\n\n" + "\n".join(s for group_lines in grouped.values() for s in group_lines))
    # A long document-wide series can omit secondary rows to stay compact.
    # Also present complete per-table slices, retaining their printed scales.
    for tid, dates in refs.items():
        if len(dates) < _MIN_SERIES_GRID_DATES or len(lines) <= len(primary):
            continue
        subset = [y for y in years if str(y) in dates]
        label = md.tr("rag.annual_comparison")
        head = "### " + _join(
            [label, title, display_unit, md.profiles[tid]["ref"], f"PDF {md.tables[tid]['source_page']}"]
        )
        labels = [md.tr("rag.row_definite"), "---"]
        for mid, name in names.items():
            number = first[mid][0]["row"] + 1
            # Replace mirrored outline bullets with one hierarchy marker.
            # Preserve the source row index even in compact grids.
            clean = name.replace("|", r"\|")
            if first[mid][1]:
                clean = " ".join(part.removeprefix("- ").removesuffix(":-") for part in clean.split(" · "))
            indent = "› " if md.members[mid].get("parent_id") else ""
            labels.append(f"{number} {indent}{clean}")
        columns = []
        for y in subset:
            facts = [series[y][mid][0] for mid in names]
            statuses = {f.get("data_status") for f in facts}
            if len(statuses) == 1 and all(statuses):
                date = f"{y} ({_plain(statuses.pop())})"
                columns.append([date, "---", *(_plain(f["value"]) for f in facts)])
            else:
                columns.append([str(y), "---", *map(_value, facts)])
        capacity = md.budget - _count(head) - sum(map(_count, labels))
        costs = [sum(map(_count, column)) + len(column) for column in columns]
        for start, end in optimal_ranges(costs, capacity):
            if end - start < _MIN_SERIES_GRID_RANGE_LENGTH:
                continue
            body = [" | ".join(row) for row in zip(labels, *columns[start:end])]
            result.append(head + "\n\n" + "\n".join(body))
    return result


def rank_changes(md: _Markdown, group: list, header: str) -> list[str]:
    """Compare leaders over the same observed population. Never cut through ties."""
    ranked = []
    for prior in (True, False):
        observations = [(m, md.previous[f["id"]] if prior else f) for m, f in group]
        observations.sort(key=lambda item: Decimal(item[1]["numeric_value"]), reverse=True)
        ranked.append(observations)
    lines = []
    best = 0
    space = md.budget - _count(header)
    for i, pair in enumerate(zip(*ranked), 1):
        parts = [
            f"{md.member(mid)} = {_value(f)} ({md.profiles[f['table_id']]['ref']} · {f['row'] + 1})" for mid, f in pair
        ]
        lines.append("- " + " → ".join(parts))
        space -= _count(lines[-1])
        if space < 0:
            break
        if i == len(group) or all(
            Decimal(r[i - 1][1]["numeric_value"]) != Decimal(r[i][1]["numeric_value"]) for r in ranked
        ):
            best = i
    return [header + "\n\n" + "\n".join(lines[:best])] if best else []
