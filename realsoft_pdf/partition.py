"""Minimum-cost ordered segmentation over indivisible evidence units."""

from collections.abc import Sequence
from itertools import accumulate

from .resources import message


def optimal_ranges(sizes: Sequence[int], budget: int, affinity: Sequence[int] = ()) -> list[tuple[int, int]]:
    """Return disjoint half-open ranges covering every unit exactly once.

    A path from boundary 0 to n selects contiguous segments. Each arc costs
    one chunk plus squared unused capacity, plus the cost of breaking links
    at its left boundary. One indivisible oversize unit may travel alone.
    """
    if len(affinity) not in (0, len(sizes) - 1):
        raise ValueError(message("error.each_internal_boundary_needs_one_affinity"))
    if not sizes:
        return []
    capacity = max(1, budget)
    scale = capacity * capacity
    prefix = list(accumulate(sizes, initial=0))
    if prefix[-1] <= capacity:
        return [(0, len(sizes))]
    costs = [0]
    previous = [0]
    for end in range(1, len(prefix)):
        best = None
        for start in range(end - 1, -1, -1):
            slack = capacity - (prefix[end] - prefix[start])
            if slack < 0 and start != end - 1:
                break
            cut = affinity[start - 1] if affinity and start else 0
            candidate = (costs[start] + (1 + cut) * scale + max(0, slack) ** 2, start)
            if best is None or candidate < best:
                best = candidate
        assert best is not None
        costs.append(best[0])
        previous.append(best[1])
    return recover_ranges(previous)


def recover_ranges(previous: Sequence[int]) -> list[tuple[int, int]]:
    """Trace the minimizing predecessor chain shared by both partition solvers."""
    ranges = []
    end = len(previous) - 1
    while end:
        start = previous[end]
        ranges.append((start, end))
        end = start
    return ranges[::-1]
