"""Exact minimum-cost assignment of printed words to a ruled rectangle."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache
from itertools import chain
from typing import TYPE_CHECKING

# Extraction tolerances and evidence requirements.
_MIN_TRAILING_ROW_LINES = 2
_PAIRED_ROW_LINE_COUNT = 2
_MAX_NORMALIZED_CELL_CENTER_DISTANCE = 0.58
_MIN_WORD_SLOT_INTERSECTION_RATIO = 0.30
_ADJACENT_LABEL_LINE_GAP_EM = 1.6
_MAX_JOINED_LABEL_HEIGHT_EM = 2.2
_MAX_PAIRED_NUMERIC_BASELINE_SPREAD_EM = 0.85
_MAX_LABEL_CENTER_DISTANCE_EM = 0.9
_EXTRA_LABEL_LINE_COST = 0.15


if TYPE_CHECKING:
    from .tables import _PositionedWord

Slot = tuple[int, int]
_MAX_COMPONENT = 14
_MIN_MARGIN = 0.04


def _axis(center: float, edges: list[float], extent: tuple[float, float] | None) -> dict[int, float]:
    """A nearby slot is possible only if the ink actually straddles its boundary."""
    here = bisect_right(edges, center) - 1
    if not 0 <= here < len(edges) - 1:
        return {}
    costs = {}
    for j in range(max(0, here - 1), min(len(edges) - 1, here + 2)):
        a, b = edges[j : j + 2]
        if b <= a:
            return {}
        distance = abs(center - (a + b) / 2) / (b - a)
        if here != j:
            if not extent or distance > _MAX_NORMALIZED_CELL_CENTER_DISTANCE:
                continue
            low, high = extent
            if high <= low or min(b, high) - max(a, low) < _MIN_WORD_SLOT_INTERSECTION_RATIO * (high - low):
                continue
        costs[j] = distance**2
    return costs


def _component(costs: list[dict[Slot, float]]) -> list[Slot] | None:
    """Keep the two cheapest distinct matchings to reject ties and near ties."""
    if len(costs) > _MAX_COMPONENT:
        return None
    slots = sorted(set(chain.from_iterable(costs)))
    if len(slots) < len(costs) or len(slots) > _MAX_COMPONENT + 2:
        return None
    bits = {key: 1 << i for i, key in enumerate(slots)}

    @lru_cache(None)
    def solve(i: int, used: int) -> tuple[tuple[float, tuple[Slot, ...]], ...]:
        if i == len(costs):
            return ((0.0, ()),)
        choices = [
            (cost + rest, (slot, *path))
            for slot, cost in costs[i].items()
            if not used & bits[slot]
            for rest, path in solve(i + 1, used | bits[slot])
        ]
        return tuple(sorted(choices)[:2])

    best = solve(0, 0)
    if not best or (len(best) > 1 and best[1][0] - best[0][0] < _MIN_MARGIN):
        return None
    return list(best[0][1])


def assign_cells(words: list[_PositionedWord], xs: list[float], ys: list[float]) -> dict[Slot, str] | None:
    """Use every word once, at most one word per cell. Empty slots remain empty."""
    costs = []
    owners: dict[Slot, list[int]] = defaultdict(list)
    for i, w in enumerate(words):
        box = w.bounds
        cols = _axis(w.x, xs, (box[0], box[2]) if box else None)
        rows = _axis(w.y, ys, (box[1], box[3]) if box else None)
        choices = {(r, c): y + x for r, y in rows.items() for c, x in cols.items()}
        if not choices:
            return None
        costs.append(choices)
        for slot in choices:
            owners[slot].append(i)

    # Only words competing for a common cell need a joint optimization.
    result = {}
    seen = set()
    for i in range(len(words)):
        if i in seen:
            continue
        group = [i]
        seen.add(i)
        for j in group:
            for slot in costs[j]:
                for other in owners.pop(slot, []):
                    if other not in seen:
                        seen.add(other)
                        group.append(other)
        if len(group) == len(costs[i]) == 1:
            result[next(iter(costs[i]))] = words[i].text
            continue
        assigned = _component([costs[j] for j in group])
        if assigned is None:
            return None
        for j, slot in zip(group, assigned, strict=True):
            result[slot] = words[j].text
    return result


def row_groups(
    lines: list[tuple[float, list[str]]], em: float, bands: list[int],
    styles: list[tuple[str, str]] | None = None,
) -> list[tuple[int, int]] | None:
    """Shortest path through baselines between two printed label columns.

    An arc consumes contiguous lines exactly once. Each measure has capacity
    one per row. Both label columns must be present, possibly on wrapped lines.
    Keep the runner-up path so an ambiguous wrap cannot shift a measurement.
    """
    if not lines or em <= 0:
        return None
    # Repeated lower-case continuations in a column of capitalized labels
    # can trail a top-aligned number instead of straddling its baseline.
    trailing = {
        i
        for i, (_, row) in enumerate(lines)
        if i
        and row[0][:1].islower()
        and row[-1]
        and not any(row[1:-1])
        and lines[i - 1][1][0][:1].isupper()
        and any(lines[i - 1][1][1:-1])
        and bands[i - 1] == bands[i]
        and lines[i][0] - lines[i - 1][0] <= _ADJACENT_LABEL_LINE_GAP_EM * em
    }
    if len(trailing) < _MIN_TRAILING_ROW_LINES:
        trailing.clear()
    # Entries are (total cost, predecessor boundary, predecessor rank).
    paths: list[list[tuple[float, int, int]]] = [[(0.0, 0, 0)]]
    for end in range(1, len(lines) + 1):
        choices = []
        occupied: set[int] = set()
        left, right, numeric = [], [], []
        paired = 0
        for start in range(end - 1, max(-1, end - 6), -1):
            y, row = lines[start]
            if bands[start] != bands[end - 1] or lines[end - 1][0] - y > _MAX_JOINED_LABEL_HEIGHT_EM * em:
                break
            cols = {i for i, value in enumerate(row[1:-1]) if value}
            if not occupied.isdisjoint(cols):
                break
            occupied.update(cols)
            if cols:
                numeric.append(y)
            if row[0]:
                left.append(y)
            if row[-1]:
                right.append(y)
            paired += int(bool(row[0] and row[-1]))
            if paired > _PAIRED_ROW_LINE_COUNT or (numeric and numeric[0] - numeric[-1] > _MAX_PAIRED_NUMERIC_BASELINE_SPREAD_EM * em):
                break
            if not left or not right or not paths[start]:
                continue
            # Compare the middle of each wrapped label with the measured baseline.
            a, b = (left[0] + left[-1]) / 2, (right[0] + right[-1]) / 2
            center = (numeric[0] + numeric[-1]) / 2 if numeric else (a + b) / 2
            if start in trailing:
                continue
            if paired == _PAIRED_ROW_LINE_COUNT and end - 1 not in trailing and not (numeric and y < center < lines[end - 1][0]):
                continue
            if max(abs(a - center), abs(b - center)) > _MAX_LABEL_CENTER_DISTANCE_EM * em:
                continue
            cost = ((a - center) / em) ** 2 + ((b - center) / em) ** 2
            cost += 2 * ((a - b) / em) ** 2 + _EXTRA_LABEL_LINE_COST * (len(left) + len(right) - 2)
            if styles and (len(left) > 1 or len(right) > 1):
                # Wrapped lines usually keep the same face. Penalize a style
                # change only within a single label, never between languages.
                for side in zip(*styles[start:end], strict=True):
                    if len(set(side) - {""}) > 1:
                        cost += 1.0
            for rank, (prefix, _, _) in enumerate(paths[start]):
                choices.append((prefix + cost, start, rank))
        paths.append(sorted(choices)[:2])
    best = paths[-1]
    if not best or (len(best) > 1 and best[1][0] - best[0][0] < _MIN_MARGIN):
        return None
    groups = []
    end, rank = len(lines), 0
    while end:
        _, start, rank = paths[end][rank]
        groups.append((start, end))
        end = start
    return groups[::-1]
