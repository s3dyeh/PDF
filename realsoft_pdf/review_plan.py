"""Minimum set cover for the first inspection of inconsistent statistical tables."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from heapq import heapify, heappop, heappush
from typing import Any

from . import defaults
from .resources import message
from .statistical_checks import check_positions

Record = dict[str, Any]
Cell = tuple[str, int, int]


def _components(options: list[set[int]], covers: dict[int, set[int]]) -> Iterator[set[int]]:
    """Equations with no shared cells can be optimized independently."""
    seen = set()
    for start in range(len(options)):
        if start in seen:
            continue
        pending = [start]
        seen.add(start)
        group = set()
        cells = set()
        while pending:
            i = pending.pop()
            group.add(i)
            for cell in options[i] - cells:
                cells.add(cell)
                pending.extend(covers[cell] - seen)
                seen.update(covers[cell])
        yield group


def _greedy(group: set[int], options: list[set[int]], covers: dict[int, set[int]]) -> list[int]:
    """Build a feasible incumbent. Refresh stale coverage counts only at the heap head."""
    cells = {cell for i in group for cell in options[i]}
    heap = [(-len(covers[cell]), cell) for cell in cells]
    heapify(heap)
    remaining = group.copy()
    chosen = []
    while remaining:
        priority, cell = heappop(heap)
        count = len(covers[cell] & remaining)
        if count == -priority:
            chosen.append(cell)
            remaining.difference_update(covers[cell])
        elif count:
            heappush(heap, (-count, cell))
    return chosen


def _solve(options: list[set[int]], covers: dict[int, set[int]], max_nodes: int) -> tuple[list[int], int, int]:
    """Branch on one uncovered equation. Disjoint equations need distinct cells."""
    result = []
    nodes = lower = 0
    for group in _components(options, covers):
        best = _greedy(group, options, covers)
        order = sorted(group, key=lambda i: (len(options[i]), i))

        def bound(remaining: set[int]) -> int:
            used = set()
            count = 0
            for i in order:
                if i in remaining and used.isdisjoint(options[i]):
                    used.update(options[i])
                    count += 1
            return count

        floor = bound(group)
        # Bound depth and per-node work even for a single giant connected table.
        if floor == len(best) or len(group) > defaults.REVIEW_COMPONENT_LIMIT or nodes == max_nodes:
            lower += floor
            result.extend(best)
            continue
        stack: list[tuple[set[int], list[int]]] = [(group, [])]
        while stack and nodes < max_nodes and len(best) > floor:
            remaining, chosen = stack.pop()
            nodes += 1
            if len(chosen) + bound(remaining) >= len(best):
                continue
            pivot = next(i for i in order if i in remaining)
            # Equal residual coverage represents the same subproblem.
            branches = {}
            for cell in sorted(options[pivot]):
                branches.setdefault(frozenset(covers[cell] & remaining), cell)
            for hit, cell in sorted(branches.items(), key=lambda pair: (-len(pair[0]), pair[1]), reverse=True):
                if hit == remaining:
                    best = [*chosen, cell]
                elif len(chosen) + 1 < len(best):
                    stack.append((remaining - hit, [*chosen, cell]))
        # An exhausted search proves optimality, even if the packing bound was loose.
        lower += floor if stack else len(best)
        result.extend(best)
    return result, lower, nodes


def plan_statistical_review(evidence: Record, *, max_nodes: int = defaults.REVIEW_SEARCH_NODES) -> Record:
    """Cover every failed equation with as few physical cells as possible.

    Each selected cell is a starting point for inspection, never a diagnosis.
    Operate on the original checks, ignoring mirrored links on earlier pages.
    """
    if type(max_nodes) is not int or max_nodes < 0:
        raise ValueError(message("error.invalid_review_nodes"))
    tables = {t["id"]: t for t in evidence["tables"]}
    conflicts = []
    candidates: list[set[Cell]] = []
    targets: set[Cell] = set()
    for tid, table in tables.items():
        for index, check in enumerate(table["checks"]):
            if check["status"] != "mismatch":
                continue
            conflicts.append({"table_id": tid, "check_index": index, "rule": check["rule"]})
            row, column = check["target"]
            targets.add((tid, row, column))
            cells = {(tid, r, c) for r, c in check_positions(check)}
            prior = check.get("prior_operands", [])
            if not prior and check.get("previous_operands"):
                prior = [{"table_id": check["previous_table_id"], "operands": check["previous_operands"]}]
            for ref in prior:
                cells.update((ref["table_id"], r, c) for r, c in ref["operands"])
            candidates.append(cells)

    # Break ties by printed targets first, then by physical source order.
    order = {tid: i for i, tid in enumerate(tables)}
    positions = sorted(
        {key for cells in candidates for key in cells},
        key=lambda k: (k not in targets, order[k[0]], k[1], k[2]),
    )
    ids = {key: i for i, key in enumerate(positions)}
    options = []
    covers: dict[int, set[int]] = defaultdict(set)
    for i, cells in enumerate(candidates):
        options.append({ids[key] for key in cells})
        for cell in options[-1]:
            covers[cell].add(i)

    selected, lower, nodes = _solve(options, covers, max_nodes)
    review = []
    for cell in sorted(selected, key=lambda c: (-len(covers[c]), c)):
        tid, row, column = positions[cell]
        table = tables[tid]
        review.append(
            {
                "table_id": tid,
                "page": table["page"],
                "locator": table["locator"],
                "row": row,
                "column": column,
                "checks": [conflicts[i] for i in sorted(covers[cell])],
            }
        )
    return {
        "model": "minimum_set_cover",
        "status": "optimal" if lower == len(review) else "feasible",
        "mismatches": len(conflicts),
        "candidate_cells": len(ids),
        "selected_cells": len(review),
        "lower_bound": lower,
        "search_nodes": nodes,
        "cells": review,
    }
