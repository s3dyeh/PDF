"""Independent point-level diagnostics. Nothing in this module releases evidence."""

from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal
from typing import Any

import pymupdf

from s3dyeh.statistical_checks import literal_number

Record = dict[str, Any]


def label(value: str) -> str:
    return " ".join(re.findall("[a-z0-9]+", value.casefold()))


def _series(name: str, current: str) -> bool:
    key = label(current)
    return key == label(name) or (name == "Bank Lending" and key in {"bank lending m n r o", "total bank lending"})


def model_values(rows: list[list[str]], case: Record) -> dict[tuple[str, str], str]:
    """Require a unique year/category and legend. Do not optimize permutations against answers."""
    if len(rows) < 2 or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        return {}
    hits = {}
    for name in case["series"]:
        columns = [i for i, col in enumerate(rows[0]) if i and _series(name, col)]
        if len(case["series"]) == 1 and len(rows[0]) == 2:
            columns = [1]
        if len(columns) != 1:
            continue
        for key in case["categories"]:
            matching = [r for r in rows[1:] if label(r[0]) == label(key)]
            if len(matching) == 1 and literal_number(matching[0][columns[0]]) is not None:
                hits[name, key] = matching[0][columns[0]]
    return hits


def native_values(chart: Record, case: Record) -> dict[tuple[str, str], tuple[str, str]]:
    result = {}
    for name in case["series"]:
        lines = [s for s in chart["series"] if any(_series(name, v) for v in s["label"].split("/"))]
        if len(case["series"]) == 1 and len(chart["series"]) == 1:
            lines = chart["series"]
        if len(lines) != 1:
            continue
        line = lines[0]
        for key in case["categories"]:
            pos = [i for i, k in enumerate(chart["categories"]) if label(key) == label(k)]
            if len(pos) != 1:
                continue
            i = pos[0]
            for field in ("values", "estimates"):
                values = line.get(field, [])
                if i < len(values) and str(values[i]).strip():
                    result[name, key] = (str(values[i]), "estimate" if field == "estimates" else line["method"])
                    break
    return result


def score(case: Record, chart: Record, rows: list[list[str]]) -> dict:
    native = native_values(chart, case)
    predicted = model_values(rows, case)
    checks = []
    for name, values in case["series"].items():
        for category, value in zip(case["categories"], values, strict=True):
            key = (name, category)
            expected = Decimal(value)
            native_value, method = native.get(key, ("", None))
            check = dict(legend=name, category=category, reference=value, kind=case["kind"], basic_method=method)
            for target, raw in (("basic", native_value), ("deplot", predicted.get(key, ""))):
                v = literal_number(raw)
                check[target] = dict(
                    value=raw,
                    matched=v == expected,
                    within_one_percent=v is not None and abs(v - expected) <= abs(expected) / 100,
                    within_five_percent=v is not None and abs(v - expected) <= abs(expected) / 20,
                    available=v is not None,
                    delta=str(v - expected) if v is not None else None,
                )
            checks.append(check)
    return {"points": checks, "sources": case["source_pages"], "units": case["unit"]}


def counts(cases: list[Record]) -> dict:
    points = [p for case in cases for p in case["points"]]
    counts = {}
    groups = {k: [p for p in points if p["kind"] == k] for k in ("printed", "table", "related_total")}
    # Isolate chart-only comparisons from Basic's direct reuse of source cells.
    groups["geometry"] = [p for p in groups["table"] if p["basic_method"] == "estimate"]
    groups["paired_geometry"] = [p for p in groups["geometry"] if p["basic"]["available"] and p["deplot"]["available"]]
    for kind, subset in groups.items():
        counts[kind] = {"reference_points": len(subset), "native_methods": Counter(p["basic_method"] for p in subset)}
        for target in ("basic", "deplot"):
            counts[kind][target] = dict(
                available=sum(p[target]["available"] for p in subset),
                exact=sum(p[target]["matched"] for p in subset),
                within_one_percent=sum(p[target]["within_one_percent"] for p in subset),
                within_five_percent=sum(p[target]["within_five_percent"] for p in subset),
            )
    return counts


def source_matches(groups: list, expected: list, objects: dict, regions: dict) -> bool:
    """Match every operand, ambiguous hit and abstention to its physical origin."""
    if [[list(hit[1:]) for hit in group] for group in groups] != expected:
        return False
    for group in expected:
        for locator in [
            v for hit in group for v in (hit[:2] if len(hit) == 4 and isinstance(hit[1], str) else hit[:1])
        ]:
            if locator not in regions:
                return False
            obj = objects.get(locator, {})
            if not obj.get("bbox") or obj.get("page") != int(locator.split(":")[1]):
                return False
            box = pymupdf.Rect(obj["bbox"])
            pinned = pymupdf.Rect(regions[locator])
            overlap = (box & pinned).get_area()
            if not overlap or overlap < 0.95 * (box.get_area() + pinned.get_area() - overlap):
                return False
    return True
