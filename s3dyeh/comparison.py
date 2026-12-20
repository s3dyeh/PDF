"""Exact, dimension-preserving comparisons over a live or serialized evidence document."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, localcontext
from typing import Any

from . import defaults
from .digits import normalize_digits
from .resources import message

# Extraction tolerances and evidence requirements.
_MIN_COMPARISON_ROWS = 2


Record = dict[str, Any]


def compare(
    evidence: Record,
    measure_id: str,
    *,
    by: str,
    filters: dict[str, Any] | None = None,
    baseline: str | int | None = None,
) -> list[Record]:
    """Vary one dimension within every matching slice. Filters accept member IDs or exact labels."""
    a = evidence["analytics"]
    metric = next((m for m in a["measures"] if m["id"] == measure_id), None)
    if not metric:
        raise ValueError(message("error.unknown_measure"))
    axes = {d["id"]: d for d in a["dimensions"] if d["id"] in metric["dimension_ids"]}
    members = {m["id"]: m for m in a["dimension_members"] if m["dimension_id"] in axes}

    def dimension(name: str) -> str:
        matches = [i for i, d in axes.items() if name == i or normalize_digits(name) == normalize_digits(d["label"])]
        if len(matches) != 1:
            raise ValueError(message("error.unknown_or_ambiguous_dimension_name", name=name))
        return matches[0]

    def resolve(dim: str, value: str | int) -> str:
        label = normalize_digits(str(value))
        matches = [
            i
            for i, m in members.items()
            if m["dimension_id"] == dim and (
                value == i or any(label == normalize_digits(s) for s in (m["label"], *m.get("aliases", [])))
            )
        ]
        if len(matches) != 1:
            raise ValueError(message("error.unknown_or_ambiguous_member_value", value=value))
        return matches[0]

    axis = dimension(by)
    selection = {}
    for name, items in (filters or {}).items():
        dim = dimension(name)
        if dim in selection:
            raise ValueError(message("error.repeated_dimension_filter"))
        selection[dim] = {resolve(dim, v) for v in (items if isinstance(items, (list, tuple)) else [items])}
    base = resolve(axis, baseline) if baseline is not None else None
    if base and axis in selection and base not in selection[axis]:
        raise ValueError(message("error.baseline_excluded_by_filters"))
    eligible = {p["id"] for p in evidence["passages"] if not p.get("requires_review")}
    facts = {f["id"]: f for f in evidence["table_facts"] if f["passage_id"] in eligible}
    groups = defaultdict(list)
    for offset in a["measure_index"][measure_id]:
        obs = a["observations"][offset]
        coords = obs["dimensions"]
        if (
            obs["measure_id"] != measure_id
            or set(coords) != set(axes)
            or any(members.get(mid, {}).get("dimension_id") != dim for dim, mid in coords.items())
        ):
            raise ValueError(message("error.inconsistent_observation_index"))
        if any(coords[d] not in allowed for d, allowed in selection.items()):
            continue
        f = facts.get(obs["fact_id"])
        if not f or obs.get("issue"):
            continue
        if f.get("numeric_value") != obs["value"]:
            raise ValueError(message("error.observation_differs_from_its_source_fact"))
        member = members[coords[axis]]
        fixed = tuple((d, coords[d]) for d in axes if d != axis)
        groups[fixed, member["level"]].append(
            dict(
                member_id=member["id"],
                label=member["label"],
                value=obs["value"],
                fact_id=f["id"],
                citation=f["citation"],
                source_page=f["source_page"],
                table_id=f["table_id"],
                row=f["row"],
                column=f["column"],
                **({"data_status": f["data_status"]} if "data_status" in f else {}),
            )
        )
    output = []
    with localcontext() as ctx:
        ctx.prec = defaults.DECIMAL_PRECISION
        for (fixed, level), rows in groups.items():
            rows.sort(key=lambda r: r["label"])
            if len(rows) < _MIN_COMPARISON_ROWS:
                continue
            if len({r["member_id"] for r in rows}) != len(rows):
                raise ValueError(message("error.multiple_values_for_one_coordinate"))
            reference = next((r for r in rows if r["member_id"] == base), None)
            if base and not reference:
                continue
            ranks = {v: i + 1 for i, v in enumerate(sorted({Decimal(r["value"]) for r in rows}, reverse=True))}
            for row in rows:
                v = Decimal(row["value"])
                row["rank"] = ranks[v]
                if reference:
                    start = Decimal(reference["value"])
                    delta = v - start
                    if metric["unit"].get("unit_kind") == "percent":
                        row["percentage_points"] = format(delta, "f")
                    else:
                        row["difference"] = format(delta, "f")
                        row["percent_change"] = format(delta * defaults.PERCENT / start, ".6f") if start > 0 else None
            output.append(
                dict(
                    measure_id=measure_id,
                    measure_label=metric["label"],
                    by=axis,
                    axis_label=axes[axis]["label"],
                    fixed=dict(fixed),
                    context=[{"dimension": axes[d]["label"], "member": members[mid]["label"]} for d, mid in fixed],
                    level=level,
                    baseline=base,
                    unit=metric["unit"],
                    rows=rows,
                )
            )
    return output
