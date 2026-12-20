"""Numbered row groups and auditable grand totals across physical table parts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .book import search_key
from .resources import VOCABULARY
from .statistical_checks import _RATE, _TOTAL, additive_column, arithmetic, literal_number, sum_result

# Extraction tolerances and evidence requirements.
_MAX_SHORT_CONTINUATION_BODY_ROWS = 2
_MIN_LOCAL_HIERARCHY_CHECKS = 2
_MAX_SIMPLE_GEOGRAPHY_PATHS = 2


Record = dict[str, Any]
_GROUP = re.compile(r"^(\d{1,3})\s+[^\W\d_]")
_DETAIL = re.compile(r"^\d{1,3}\s*[.٫]\s*[^\W\d_]")
_SUBGROUP = re.compile(r"^[^\W\d_]\)\s*[^\W\d_]")
_CONTINUED = re.compile(VOCABULARY["continuation_pattern"])
_NUMBER = re.compile(r"\b(\d{1,3})\s*[-–]\s*(\d{1,3})\b")
_GEOGRAPHY = frozenset(VOCABULARY["geographic_axis"])


def continuation_heading(text: str) -> bool:
    return bool(_CONTINUED.match(search_key(text)))


@dataclass
class Hierarchy:
    metadata: Record = field(default_factory=dict)
    ancestors: dict[int, list[int]] = field(default_factory=dict)
    checks: list[Record] = field(default_factory=list)
    issue: str = ""


def table_part(heading: str, units: list[str], paths: list[list[str]], page: int, tables: list[Record]) -> Record:
    """Bind an explicit continuation only to a compatible, adjacent table."""
    title = search_key(heading)
    continued = bool(_CONTINUED.match(title))
    match = _NUMBER.search(title) if continued else _NUMBER.match(title)
    part: Record = {}
    if match:
        part["number"] = "-".join(match.groups())
    if units:
        part["units"] = [search_key(u) for u in units]
    if not continued:
        return part
    part["continued"] = True
    if tables:
        previous = tables[-1]
        prior = previous.get("part", {})
        if (
            previous["page"] == page - 1
            and not previous["requires_review"]
            and previous["column_paths"] == paths
            and prior.get("number") == part.get("number")
            and prior.get("units") == part.get("units")
            and (not prior.get("continued") or "previous_table_id" in prior)
        ):
            part["previous_table_id"] = previous["id"]
    return part


def prior_parts(part: Record, tables: list[Record]) -> list[Record]:
    """Follow only links proved when the intermediate pages were processed."""
    chain = []
    for table in reversed(tables):
        if part.get("previous_table_id") != table["id"]:
            break
        chain.append(table)
        part = table.get("part", {})
    return chain[::-1]


def flat_continuation(
    cells: list[list[str]],
    paths: list[list[str]],
    body: list[int],
    dimensions: list[int],
    context: list[str],
    part: Record,
    tables: list[Record],
    checks: list[Record],
) -> list[Record]:
    """Check the complete flat axis, then restore physical page and row coordinates."""
    if not dimensions or not body or search_key(cells[body[-1]][dimensions[0]]) not in _TOTAL:
        return checks
    local = [c for c in checks if c["rule"] == "column_total"]
    if not local and len(body) > _MAX_SHORT_CONTINUATION_BODY_ROWS:
        return checks
    if "number" not in part and (len(local) < _MIN_LOCAL_HIERARCHY_CHECKS or not any(c["status"] == "mismatch" for c in local)):
        return checks

    earlier_rows = []
    sources = []
    for previous in prior_parts(part, tables):
        skip = set(previous["header_rows"] + previous["context_rows"])
        rows = [r for r, row in enumerate(previous["cells"]) if r not in skip and any(row)]
        if not rows or "hierarchy" in previous:
            return checks
        sources.append((previous, rows))
        earlier_rows.extend(previous["cells"][r] for r in rows)
    # Reuse the same uniqueness, additive measure, missing cell and precision
    # checks as a one-page table. No source matrix is modified.
    combined = earlier_rows + [cells[r] for r in body]
    equations = arithmetic(combined, paths, list(range(len(combined))), dimensions, context)
    totals = [c for c in equations if c["rule"] == "column_total"]
    if not totals or (local and [c["target"][1] for c in totals] != [c["target"][1] for c in local]):
        return checks
    if "number" not in part and any(c["status"] != "exact" for c in totals):
        return checks
    for check in totals:
        col = check["target"][1]
        refs = [{"table_id": t["id"], "page": t["page"], "operands": [[r, col] for r in rows]} for t, rows in sources]
        check.update(
            rule="continued_column_total",
            target=[body[-1], col],
            operands=[[r, col] for r in body[:-1]],
            prior_operands=refs,
        )
        if len(refs) == 1:
            check.update(previous_table_id=refs[0]["table_id"], previous_operands=refs[0]["operands"])
    return [c for c in checks if c["rule"] != "column_total"] + totals


def numbered_hierarchy(
    cells: list[list[str]],
    paths: list[list[str]],
    body: list[int],
    dimensions: list[int],
    context: list[str],
    part: Record,
    tables: list[Record],
) -> Hierarchy | None:
    """Recognize '1 Region', optional 'A) Area', and '1. Country' on a labelled axis."""
    if not body or not paths or not paths[0]:
        return None
    geography = search_key(paths[0][-1]).replace(" ", "") in _GEOGRAPHY
    if not geography and (not dimensions or dimensions[0] != 0 or len(paths[0]) != 1):
        return None
    labels = {r: search_key(cells[r][0]) for r in body}
    prior = tables[-1].get("hierarchy") if "previous_table_id" in part else None
    if geography and part.get("continued") and not prior and labels[body[-1]] in _TOTAL:
        return Hierarchy(issue="unverified_continuation")
    if not prior and not (
        any(_DETAIL.match(label) for label in labels.values()) and any(_GROUP.match(label) for label in labels.values())
    ):
        return None
    groups: list[int] = []
    metadata: Record = {"group_rows": groups}
    result = Hierarchy(metadata)
    start = 1
    if part.get("continued"):
        if not prior or "total_row" in prior:
            return Hierarchy(issue="unverified_continuation")
        start = prior["last_group"] + 1

    bilingual = len(paths) > _MAX_SIMPLE_GEOGRAPHY_PATHS and paths[-1] and search_key(paths[-1][-1]).replace(" ", "") in _GEOGRAPHY
    metadata["label_columns"] = [0, len(paths) - 1] if bilingual else [0]
    subgroup = None
    for r, label in labels.items():
        if r == body[-1] and label in _TOTAL:
            if bilingual and search_key(cells[r][-1]) not in _TOTAL:
                return Hierarchy(issue="conflicting_total_labels")
            metadata["total_row"] = r
        elif group := _GROUP.match(label):
            ordinal = int(group[1])
            if ordinal != start + len(groups):
                return Hierarchy(issue="ambiguous_row_hierarchy")
            if bilingual:
                other = _GROUP.match(search_key(cells[r][-1]))
                if not other or int(other[1]) != ordinal:
                    return Hierarchy(issue="ambiguous_row_hierarchy")
            groups.append(r)
            subgroup = None
        elif groups and _SUBGROUP.match(label):
            if bilingual and not _SUBGROUP.match(search_key(cells[r][-1])):
                return Hierarchy(issue="ambiguous_row_hierarchy")
            result.ancestors[r] = [groups[-1]]
            subgroup = r
        elif groups and _DETAIL.match(label):
            if bilingual and not _DETAIL.match(search_key(cells[r][-1])):
                return Hierarchy(issue="ambiguous_row_hierarchy")
            result.ancestors[r] = [groups[-1]] + ([subgroup] if subgroup is not None else [])
        else:
            return Hierarchy(issue="ambiguous_row_hierarchy")

    metadata["last_group"] = start + len(groups) - 1
    if _RATE.search(" ".join(context)) or (prior and prior.get("non_additive")):
        metadata["non_additive"] = True
    if "total_row" not in metadata or metadata.get("non_additive"):
        return result
    previous = prior_parts(part, tables)
    total = metadata["total_row"]
    for c, path in enumerate(paths):
        if c == 0 or c in dimensions or (bilingual and c == len(paths) - 1) or not additive_column(path):
            continue
        raw = [cells[r][c] for r in groups]
        refs = []
        for earlier in previous:
            rows = earlier["hierarchy"]["group_rows"]
            raw.extend(earlier["cells"][r][c] for r in rows)
            refs.append({"table_id": earlier["id"], "page": earlier["page"], "operands": [[r, c] for r in rows]})
        actual = literal_number(cells[total][c])
        values = [v for s in raw if (v := literal_number(s)) is not None]
        if (
            actual is None
            or len(values) != len(raw)
            or any(s.strip().endswith(("%", "٪")) for s in [*raw, cells[total][c]])
        ):
            result.issue = "incomplete_hierarchy_total"
            continue
        result.checks.append(
            {
                "rule": "hierarchical_column_total",
                "target": [total, c],
                "operands": [[r, c] for r in groups],
                "prior_operands": refs,
                **sum_result(actual, values),
            }
        )
    return result
