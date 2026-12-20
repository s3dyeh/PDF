"""Table-local retrieval profiles over released evidence, keyed to the existing graph."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from typing import Any

from . import defaults
from .relations import CALCULATION_EDGES

# Extraction tolerances and evidence requirements.
_MIN_COMPARISON_METADATA_ROWS = 2


Record = dict[str, Any]


def _comparisons(
    observations: list[Record],
    dimensions: dict[str, Record],
    members: dict[str, Record],
    metrics: dict[str, Record],
    facts: dict[str, Record],
) -> list[Record]:
    """Find witnessed comparisons in this physical part, without materializing pairs."""
    groups = defaultdict(list)
    for obs in observations:
        coords = obs["dimensions"]
        for axis, mid in coords.items():
            fixed = tuple(sorted((k, v) for k, v in coords.items() if k != axis))
            groups[obs["measure_id"], axis, members[mid]["level"], fixed].append(obs)

    profiles = {}
    for (metric, axis, level, fixed), rows in groups.items():
        if len(rows) < _MIN_COMPARISON_METADATA_ROWS or len({o["dimensions"][axis] for o in rows}) != len(rows):
            continue
        entry = profiles.setdefault(
            (metric, axis),
            {
                "measure_id": metric,
                "by": axis,
                "fixed_dimensions": [k for k, _ in fixed],
                "group_count": 0,
                "example": {},
            },
        )
        entry["group_count"] += 1
        # Keep one representative example rather than expanding all possible pairs.
        if len(rows) <= entry["example"].get("size", 0):
            continue
        if dimensions[axis]["kind"] == "time":
            rows.sort(key=lambda o: members[o["dimensions"][axis]]["label"])
            pair = rows[-2:]
            if dimensions[axis]["origin"] == "period:year":
                # A partial row may have a gap between the last two published values.
                # Prefer a witnessed adjacent pair and retain gaps as raw points only.
                dates = [int(members[o["dimensions"][axis]]["label"]) for o in rows]
                for end in range(len(rows) - 1, 0, -1):
                    if dates[end] == dates[end - 1] + 1:
                        pair = rows[end - 1 : end + 1]
                        break
        else:
            pair = rows[:2]
        points = []
        for obs in pair:
            f = facts[obs["fact_id"]]
            points.append(
                {
                    "member": members[obs["dimensions"][axis]]["label"],
                    "value": f["value"],
                    "row": f["row"],
                    "column": f["column"],
                    "data_status": f.get("data_status"),
                }
            )
        entry["example"] = {
            "fact_ids": [o["fact_id"] for o in pair],
            "fixed": dict(fixed),
            "level": level,
            "size": len(rows),
            "points": points,
        }
        if dimensions[axis]["kind"] == "time" and (
            dimensions[axis]["origin"] != "period:year" or int(points[1]["member"]) == int(points[0]["member"]) + 1
        ):
            with localcontext() as ctx:
                ctx.prec = defaults.DECIMAL_PRECISION
                delta = Decimal(pair[1]["value"]) - Decimal(pair[0]["value"])
            field = "percentage_points" if metrics[metric]["unit"].get("unit_kind") == "percent" else "difference"
            entry["example"][field] = format(delta, "f")
    return list(profiles.values())


def table_profiles(data: Record) -> dict[str, Record]:
    """Use existing IDs so JSON, directory exports and Markdown refer to the same cells."""
    analytics = data.get("analytics", {})
    dimensions = {d["id"]: d for d in analytics.get("dimensions", [])}
    members = {m["id"]: m for m in analytics.get("dimension_members", [])}
    metrics = {m["id"]: m for m in analytics.get("measures", [])}
    datasets = {tid: d for d in analytics.get("datasets", []) for tid in d["table_ids"]}
    tables = {t["id"]: t for t in data["tables"]}
    released = {p["id"]: p for p in data["passages"] if not p.get("requires_review")}
    facts = {f["id"]: f for f in data["table_facts"] if f["passage_id"] in released}
    observations = defaultdict(list)
    for o in analytics.get("observations", []):
        f = facts.get(o["fact_id"])
        if f and not o.get("issue") and f.get("numeric_value") == o["value"]:
            observations[f["table_id"]].append(o)

    entity_ids = defaultdict(list)
    for entity in data.get("semantic", {}).get("entities", []):
        for mid in entity["member_candidates"]:
            if (
                mid in members
                and members[mid]["level"] >= 0
                and dimensions[members[mid]["dimension_id"]]["kind"] != "time"
            ):
                entity_ids[mid].append(entity["id"])
    contexts = defaultdict(dict)
    notes = defaultdict(dict)
    figures = defaultdict(dict)
    equations = defaultdict(dict)
    eligible_figures = {
        f["id"] for f in data["figures"] if not f.get("requires_review") and f.get("passage_id") in released
    }
    for edge in data.get("knowledge_graph", {}).get("edges", []):
        src, rel, dst = edge["source"], edge["type"], edge["target"]
        if rel == "has_context":
            contexts[src][dst] = None
        elif rel == "derived_from" and src in eligible_figures:
            figures[dst][src] = None
        elif rel == "supported_by" and src in facts and edge["passage_id"] in released:
            notes[facts[src]["table_id"]][edge["passage_id"]] = None
        elif rel in CALCULATION_EDGES:
            if src in facts:
                tid = facts[src]["table_id"]
                check = equations[tid].setdefault(
                    (src, edge["check_index"]),
                    {
                        "target_id": src,
                        "check_index": edge["check_index"],
                        "rule": edge["rule"],
                        "status": edge["status"],
                        "operands": [],
                    },
                )
                check["operands"].append({"relation": rel, "fact_id": dst})

    result = {}
    ordinal = Counter()
    for tid, t in tables.items():
        ordinal[t["page"]] += 1
        ref = f"T{t['page']}.{ordinal[t['page']]}"
        rows = [released[pid] for pid in t["passage_ids"] if pid in released]
        if not rows:
            result[tid] = {"ref": ref, "status": "withheld"}
            continue
        ds = datasets.get(tid)
        parts = (
            [k for k in ds["table_ids"] if k in tables and any(pid in released for pid in tables[k]["passage_ids"])]
            if ds
            else [tid]
        )
        obs = observations[tid]
        axes = defaultdict(dict)
        measures = defaultdict(list)
        for o in obs:
            measures[o["measure_id"]].append(o["fact_id"])
            for axis, mid in o["dimensions"].items():
                axes[axis][mid] = None
        facets = []
        for axis, ids in axes.items():
            dim = dimensions[axis]
            values = list(ids)
            if dim["kind"] == "time":
                values.sort(key=lambda i: members[i]["label"])
            facets.append(
                {
                    "dimension_id": axis,
                    "label": dim["label"],
                    "kind": dim["kind"],
                    "member_ids": values,
                    "labels": [members[mid]["label"] for mid in values],
                }
            )
        links = [v for v in equations[tid].values() if all(item["fact_id"] in facts for item in v["operands"])]
        result[tid] = {
            "ref": ref,
            "status": "partial" if t.get("requires_review") else "released",
            "dataset_id": ds["id"] if ds else None,
            "title": ds["label"] if ds else " / ".join(t.get("section_path", [])),
            "columns": t.get("column_paths", []),
            "dataset_table_ids": parts,
            "dataset_pages": list(dict.fromkeys(tables[k]["source_page"] for k in parts)),
            "row_count": len(rows),
            "observation_count": len(obs),
            "dimensions": facets,
            "measures": [
                {"measure_id": k, "header": metrics[k]["header"], "unit": metrics[k]["unit"], "fact_ids": ids}
                for k, ids in measures.items()
            ],
            "entity_ids": list(
                dict.fromkeys(eid for values in axes.values() for mid in values for eid in entity_ids[mid])
            ),
            "comparisons": _comparisons(obs, dimensions, members, metrics, facts),
            "relations": {
                "context_chunk_ids": list(contexts[tid]),
                "figure_ids": list(figures[tid]),
                "note_passage_ids": list(notes[tid]),
                "calculations": links,
                "member_parents": [
                    {"child": mid, "parent": members[mid]["parent_id"]}
                    for ids in axes.values()
                    for mid in ids
                    if "parent_id" in members[mid]
                ],
            },
        }
    # A common label is a navigation hint, never evidence for merging datasets.
    by_entity = defaultdict(list)
    for tid, profile in result.items():
        for eid in profile.get("entity_ids", []):
            by_entity[eid].append(tid)
    for tid, profile in result.items():
        if profile["status"] == "withheld":
            continue
        matches = defaultdict(list)
        for eid in profile["entity_ids"]:
            for target in by_entity[eid]:
                if target not in profile["dataset_table_ids"]:
                    matches[target].append(eid)
        profile["relations"]["shared_labels"] = [
            {"table_id": other, "entity_ids": ids} for other, ids in matches.items()
        ]
    return result
