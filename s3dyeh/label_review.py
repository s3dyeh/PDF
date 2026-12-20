"""Check for permutations of complete annual series between printed tables."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import combinations
from typing import Any

from .book import search_key

# Extraction tolerances and evidence requirements.
_MIN_REVIEW_SERIES_COUNT = 2
_MIN_LABEL_REVIEW_CELLS = 3
_MIN_DISTINCT_REVIEW_VALUES = 3
_MAX_REVIEW_SERIES_COUNT = 12


Record = dict[str, Any]


def label_conflicts(facts: list[Record]) -> list[Record]:
    """Report closed cycles of unique series, without choosing a preferred source."""
    rows = defaultdict(list)
    for f in facts:
        if "numeric_value" not in f or not f.get("year") or f.get("unit_kind") in (None, "percent"):
            continue
        name = f.get("subject_en") or f.get("subject_ar")
        if not name:
            continue
        key = search_key(re.sub(r"^\s*\d+\s*[.)]\s*", "", name))
        if not key or not any(c.isalpha() for c in key):
            continue
        unit = (f["unit_kind"], f.get("currency"), f.get("scale"), f.get("unit_en"))
        rows[f["table_id"], f["row"], key, unit, f.get("measure")].append(f)

    by_series = defaultdict(list)
    names = Counter()
    for (table, row, key, unit, measure), cells in rows.items():
        if len(cells) < _MIN_LABEL_REVIEW_CELLS:
            continue
        ordered = sorted(cells, key=lambda f: f["year"])
        periods = tuple(f["year"] for f in ordered)
        values = tuple(Decimal(f["numeric_value"]) for f in ordered)
        if len(set(periods)) != len(periods) or len(set(values)) < _MIN_DISTINCT_REVIEW_VALUES:
            continue
        scope = unit, measure, periods
        names[table, scope, key] += 1
        by_series[scope, values].append((table, row, key, ordered))

    matches = defaultdict(dict)
    for (scope, _), series in by_series.items():
        # Widely repeated series and duplicates within one table cannot
        # distinguish a permutation from a copied breakdown.
        if not _MIN_REVIEW_SERIES_COUNT <= len(series) <= _MAX_REVIEW_SERIES_COUNT:
            continue
        counts = Counter(t for t, *_ in series)
        unique = [s for s in series if counts[s[0]] == names[s[0], scope, s[2]] == 1]
        for left, right in combinations(sorted(unique, key=lambda s: (s[3][0]["source_page"], s[0])), 2):
            if left[2] != right[2]:
                matches[left[0], right[0], scope][left[2]] = (left, right)

    result = []
    for (first, second, (_, measure, years)), edges in matches.items():
        visited = set()
        for start in edges:
            node = start
            cycle = []
            while node in edges and node not in visited:
                visited.add(node)
                left, right = edges[node]
                a, b = left[3], right[3]
                node = right[2]
                cycle.append({
                    "left": [f["id"] for f in a],
                    "right": [f["id"] for f in b],
                    "left_label": a[0].get("subject_en") or a[0]["subject_ar"],
                    "right_label": b[0].get("subject_en") or b[0]["subject_ar"],
                    "values": [f["numeric_value"] for f in a],
                })
            if node == start and cycle:
                result.append({
                    "rule": "annual_label_permutation",
                    "requires_review": True,
                    "table_ids": [first, second],
                    "pages": [edges[start][i][3][0]["source_page"] for i in (0, 1)],
                    "years": list(years),
                    "measure": measure,
                    "unit": edges[start][0][3][0].get("unit_en"),
                    "cycle": cycle,
                })
    return result
