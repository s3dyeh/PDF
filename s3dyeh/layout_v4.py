"""PP-DocLayoutV4 ONNX decoding adapted from OmniDoc's Apache-2.0 implementation.

Copyright 2026 OmniDoc (https://omnidoc.top). Reading-order decoding follows
PaddleX (Copyright PaddlePaddle Authors). See the bundled layout license and notice.
"""

from collections import defaultdict

import numpy as np

from .resources import message

# Extraction tolerances and evidence requirements.
_LAYOUT_OUTPUT_TENSOR_COUNT = 6
_LAYOUT_DECODED_TENSOR_COUNT = 5  # rows, counts, queries, relative, successor
_LAYOUT_DETECTION_TENSOR_RANK = 2
_LAYOUT_DETECTION_ROW_WIDTH = 10  # class, score, and four xy vertices
_LAYOUT_QUERY_TENSOR_RANK = 2
_LAYOUT_RELATION_TENSOR_RANK = 3
_IOU_EPSILON = 1e-9
_SAME_CLASS_NMS_IOU = 0.6
_CROSS_CLASS_NMS_IOU = 0.98
_MODEL_REFERENCE_SIDE_PIXELS = 800
_LANDSCAPE_LARGE_IMAGE_AREA_RATIO = 0.82
_PORTRAIT_LARGE_IMAGE_AREA_RATIO = 0.93



def _acyclic_edges(count: int, edges: dict[tuple[int, int], float]) -> list[tuple[int, int]]:
    """Discard the weakest successor relation in each cycle."""
    edges = dict(edges)
    while True:
        graph: dict[int, list[int]] = defaultdict(list)
        for i, j in edges:
            graph[i].append(j)
        seen, active = set(), set()

        def find_cycle(node: int, path: list[int]) -> list[int] | None:
            seen.add(node)
            active.add(node)
            path.append(node)
            for child in graph[node]:
                if child not in seen:
                    if cycle := find_cycle(child, path):
                        return cycle
                elif child in active:
                    return path[path.index(child):]
            path.pop()
            active.remove(node)
            return None

        cycle = None
        for node in range(count):
            if node not in seen and (cycle := find_cycle(node, [])):
                break
        if not cycle:
            return list(edges)
        weakest = min(zip(cycle, cycle[1:] + cycle[:1], strict=True), key=edges.__getitem__)
        del edges[weakest]


def _reading_order(relative: np.ndarray, successor: np.ndarray) -> np.ndarray:
    count = relative.shape[0]
    if count <= 1:
        return np.zeros(count, np.int64)
    candidates = successor > 0
    np.fill_diagonal(candidates, False)
    dag = _acyclic_edges(count, {(int(i), int(j)): float(successor[i, j]) for i, j in zip(*np.nonzero(candidates))})
    parent = list(range(count))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for i, j in dag:
        parent[find(i)] = find(j)
    components: dict[int, list[int]] = defaultdict(list)
    for node in range(count):
        components[find(node)].append(node)
    a = np.exp(-np.abs(relative))
    scores = np.where(relative >= 0, 1 / (1 + a), a / (1 + a))
    np.fill_diagonal(scores, 0)
    votes = scores.sum(0)
    sequences = []
    for component in components.values():
        members = set(component)
        indegree = dict.fromkeys(component, 0)
        graph: dict[int, list[int]] = defaultdict(list)
        for i, j in dag:
            if i in members and j in members:
                graph[i].append(j)
                indegree[j] += 1
        ready = sorted(node for node in component if indegree[node] == 0)
        sequence = []
        while ready:
            best = max(ready, key=lambda node: (sum(scores[node, other] for other in ready if other != node), -node))
            ready.remove(best)
            sequence.append(best)
            for child in graph[best]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
        sequences.append((float(np.mean(votes[component])), sequence))
    positions = np.zeros(count, np.int64)
    for rank, node in enumerate(node for _, sequence in sorted(sequences, key=lambda item: item[0]) for node in sequence):
        positions[node] = rank
    return positions


def _nms(classes: np.ndarray, scores: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    indices = list(np.argsort(-scores))
    keep = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while indices:
        i = indices.pop(0)
        keep.append(i)
        if not indices:
            break
        other = boxes[indices]
        lo = np.maximum(boxes[i, :2], other[:, :2])
        hi = np.minimum(boxes[i, 2:], other[:, 2:])
        overlap = np.clip(hi - lo, 0, None).prod(axis=1)
        iou = overlap / (areas[i] + areas[indices] - overlap + _IOU_EPSILON)
        indices = [j for j, value in zip(indices, iou, strict=True) if value <= (_SAME_CLASS_NMS_IOU if classes[j] == classes[i] else _CROSS_CLASS_NMS_IOU)]
    return np.array(keep, np.int64)


def decode_regions(
    outputs: list[np.ndarray], labels: list[str], width: int, height: int, threshold: float
) -> list[tuple[str, float, tuple[int, int, int, int]]]:
    """Decode one page's quadrilaterals, relation logits and duplicate boxes."""
    if len(outputs) != _LAYOUT_OUTPUT_TENSOR_COUNT:
        raise ValueError(message("error.invalid_layout_detector_output"))
    rows, counts, queries, relative, successor = outputs[:_LAYOUT_DECODED_TENSOR_COUNT]
    if (
        rows.ndim != _LAYOUT_DETECTION_TENSOR_RANK or rows.shape[1] != _LAYOUT_DETECTION_ROW_WIDTH or counts.size != 1 or int(counts[0]) != len(rows)
        or queries.ndim != _LAYOUT_QUERY_TENSOR_RANK or queries.shape[0] != 1 or len(rows) > queries.shape[1]
        or relative.shape != successor.shape or relative.ndim != _LAYOUT_RELATION_TENSOR_RANK or relative.shape[0] != 1
        or relative.shape[1] != relative.shape[2]
    ):
        raise ValueError(message("error.invalid_layout_detector_output"))
    selected = np.flatnonzero(np.isfinite(rows).all(axis=1) & (rows[:, 1] > threshold)
                              & (rows[:, 0] >= 0) & (rows[:, 0] < len(labels)))
    if not len(selected):
        return []
    rows = rows[selected]
    query_ids = queries[0, selected]
    unique, inverse = np.unique(query_ids, return_inverse=True)
    if unique.min() < 0 or unique.max() >= relative.shape[1]:
        raise ValueError(message("error.invalid_layout_detector_output"))
    order = _reading_order(relative[0][np.ix_(unique, unique)], successor[0][np.ix_(unique, unique)])[inverse]
    classes = rows[:, 0].astype(np.int64)
    scores = rows[:, 1]
    # The V4 model predicts in source-pixel space; its reference decoder uses
    # the half-pixel offset from the fixed 800 x 800 model canvas.
    corners = rows[:, 2:10].reshape(-1, 4, 2) + np.array([0.5 * width / _MODEL_REFERENCE_SIDE_PIXELS, 0.5 * height / _MODEL_REFERENCE_SIDE_PIXELS], np.float32)
    boxes = np.concatenate([corners.min(1), corners.max(1)], axis=1)
    keep = _nms(classes, scores, boxes)
    if len(keep) > 1 and "image" in labels:
        image_class = labels.index("image")
        areas = (boxes[keep, 2] - boxes[keep, 0]) * (boxes[keep, 3] - boxes[keep, 1])
        large_images = (classes[keep] == image_class) & (areas > (_LANDSCAPE_LARGE_IMAGE_AREA_RATIO if width > height else _PORTRAIT_LARGE_IMAGE_AREA_RATIO) * width * height)
        if not large_images.all():
            keep = keep[~large_images]
    regions = []
    for i in keep[np.argsort(order[keep], kind="stable")]:
        x0, y0, x1, y1 = (int(round(v)) for v in boxes[i])
        regions.append((labels[classes[i]], float(scores[i]), (max(0, x0), max(0, y0), min(width, x1), min(height, y1))))
    return regions
