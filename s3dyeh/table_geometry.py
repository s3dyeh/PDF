"""Refine Table Transformer detections with observed PDF rules and numeric baselines."""

from __future__ import annotations

from collections import Counter, defaultdict
import re
from typing import Any

import numpy as np

# Extraction tolerances and evidence requirements.
_MIN_SOURCE_ROW_NUMERALS = 2
_MIN_BASELINE_DISTINCT_COLUMNS = 2
_MIN_BASELINE_GROUP_WORDS = 2
_MIN_MERGED_COMPONENT_CELLS = 2
_MIN_GRID_BOUNDARIES = 3
_RULE_COVERAGE_TOLERANCE = 0.004
_NUMERICAL_EPSILON = 1e-9
_DUPLICATE_STRIP_MIN_OVERLAP = 0.55
_DUPLICATE_BOX_MIN_IOU = 0.75
_SPAN_MIN_STRIP_COVERAGE = 0.5
_HEADER_DIVIDER_MIN_COVERAGE = 0.22
_MIN_PRINTED_COLUMN_DIVIDERS = 2
_MIN_ALLOWED_COLUMN_COUNT_DELTA = 2
_MAX_COLUMN_COUNT_DELTA_RATIO = 0.3
_MIN_GRID_CELL_SPAN = 0.003
_NUMERIC_INK_EDGE_MARGIN = 0.001
_MIN_NUMBERS_PER_SUPPORTED_COLUMN = 3
_MIN_SUPPORTED_NUMERIC_COLUMNS = 2
_MAX_UNSUPPORTED_NUMERIC_COLUMNS = 3
_MIN_SUPPORTED_NUMERIC_COLUMN_FRACTION = 0.5
_HEADER_EXTENSION_EDGE_TOLERANCE = 0.003
_MIN_BASELINE_TOLERANCE = 0.0015
_NUMERIC_BASELINE_EM_TOLERANCE = 0.45
_MIN_MATCHING_HEADER_EXTENSION_ROWS = 3
_RANGE_CONNECTOR_MAX_GAP = .008
_SIGNED_RANGE_MAX_GAP = .006
_NUMERIC_LABEL_MAX_GAP = 0.006
_MIN_SOURCE_COLUMN_ROWS = 4
_MIN_SOURCE_COLUMN_ROW_AGREEMENT = 0.58
_MIN_INTER_NUMERIC_GAP = 0.002
_MIN_STUB_BOUNDARY_ROWS = 3
_MIN_STUB_BOUNDARY_ROW_FRACTION = 0.45
_MAX_NUMBER_CROSSINGS_BEFORE_REJECTING_EDGE = 3
_NATIVE_ROW_EM_TOLERANCE = 0.38
_MIN_NATIVE_NUMERIC_BASELINES = 3
_TEXT_ROW_CLUSTER_PITCH_RATIO = 0.42
_TEXT_ROW_MIN_DISTANCE_RATIO = 0.63
_TEXT_ROW_PAGE_EDGE_PITCH_MARGIN = 0.2
_MIN_UNMERGED_DIVIDER_COVERAGE = 0.25
_PRINTED_RULE_CLUSTER_TOLERANCE = 0.0025
_FULL_WIDTH_RULE_MIN_COVERAGE = 0.72
_DARK_RULE_TOP_TOLERANCE = 0.008
_MIN_HEADER_HEIGHT = 0.01
_DARK_RULE_TEXT_BAND_DELTA = 3
_PARTIAL_WIDTH_RULE_MIN_COVERAGE = 0.14
_HEADER_RULE_SNAP_PITCH_RATIO = 0.6
_BODY_DIVIDER_MIN_COVERAGE = 0.55
_MIN_MODEL_GRID_COLUMNS = 3
_HEADER_RULE_EDGE_MARGIN = 0.005
_MIN_NATIVE_BODY_ROW_RATIO = 0.65
_MAX_NATIVE_BODY_ROW_RATIO = 1.6
_MIN_MODEL_BODY_ROW_RATIO = 0.8
_MAX_MODEL_BODY_ROW_RATIO = 1.2
_BODY_RULE_SNAP_PITCH_RATIO = 0.28
_MIN_BODY_SEPARATOR_COVERAGE = 0.45
_MIN_SUPPORTED_BODY_SEPARATOR_FRACTION = 0.65
_MIN_MERGED_CELL_GRID_IOU = 0.45


# Class identifiers from the Table Transformer model contract.
TABLE_CLASS = 0
COLUMN_CLASS = 1
ROW_CLASS = 2
COLUMN_HEADER_CLASS = 3
PROJECTED_ROW_HEADER_CLASS = 4
SPANNING_CELL_CLASS = 5


Detection = tuple[np.ndarray, np.ndarray, np.ndarray]
Rule = tuple[float, float, float]
Rules = list[tuple[float, list[tuple[float, float]]]]


def clusters(values: list[float], tolerance: float) -> list[list[float]]:
    groups = []
    for value in sorted(values):
        if not groups or value - groups[-1][0] > tolerance:
            groups.append([])
        groups[-1].append(value)
    return groups


def union_length(intervals: list[tuple[float, float]], lo: float, hi: float) -> float:
    total = 0.0
    end = lo
    for a, b in sorted(intervals):
        a, b = max(a, lo), min(b, hi)
        if b > max(a, end):
            total += b - max(a, end)
            end = b
    return total


def rule_groups(rules: list[Rule], tolerance: float) -> Rules:
    groups = []
    for rule in sorted(rules):
        if not groups or rule[0] - groups[-1][0][0] > tolerance:
            groups.append([])
        groups[-1].append(rule)
    return [
        (float(np.median([a for a, _, _ in g])), [(b, c) for _, b, c in g])
        for g in groups
    ]


def rule_coverage(
    groups: Rules, coordinate: float, lo: float, hi: float, tolerance: float = _RULE_COVERAGE_TOLERANCE
) -> float:
    return union_length(
        [
            interval
            for p, intervals in groups
            if abs(p - coordinate) <= tolerance
            for interval in intervals
        ],
        lo,
        hi,
    ) / max(hi - lo, _NUMERICAL_EPSILON)


def predicted_edges(boxes: np.ndarray, axis: int, lo: float, hi: float) -> list[float]:
    if not len(boxes):
        return [lo, hi]
    b = boxes[np.argsort(boxes[:, axis] + boxes[:, axis + 2])]
    return [
        lo,
        *[(a[axis + 2] + z[axis]) / 2 for a, z in zip(b[:-1], b[1:], strict=True)],
        hi,
    ]


def box_iou(a: Any, b: Any) -> float:
    a, b = np.asarray(a), np.asarray(b)
    intersection = np.prod(
        np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    )
    return float(
        intersection
        / max(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection, _NUMERICAL_EPSILON)
    )


def suppress_duplicates(detection: Detection) -> Detection:
    labels, boxes, scores = detection
    kept = []
    for category in np.unique(labels):
        candidates = np.flatnonzero(labels == category)
        selected = []
        for i in candidates[np.argsort(scores[candidates])[::-1]]:
            box = boxes[i]
            previous = boxes[selected]
            if category in (COLUMN_CLASS, ROW_CLASS):
                axis = 0 if category == COLUMN_CLASS else 1
                overlap = np.maximum(
                    0,
                    np.minimum(box[axis + 2], previous[:, axis + 2])
                    - np.maximum(box[axis], previous[:, axis]),
                )
                smaller = np.minimum(
                    box[axis + 2] - box[axis], previous[:, axis + 2] - previous[:, axis]
                )
                duplicate = np.any(overlap / np.maximum(smaller, _NUMERICAL_EPSILON) > _DUPLICATE_STRIP_MIN_OVERLAP)
            else:
                duplicate = any(box_iou(box, prior) > _DUPLICATE_BOX_MIN_IOU for prior in previous)
            if not duplicate:
                selected.append(i)
        kept.extend(selected)
    return labels[kept], boxes[kept], scores[kept]


def disjoint_spans(detection: Detection) -> Detection:
    """Keep the highest-confidence set of physically compatible merged cells."""
    labels, boxes, scores = detection
    rows, columns = boxes[labels == ROW_CLASS], boxes[labels == COLUMN_CLASS]
    if not len(rows) or not len(columns):
        return detection
    rows = rows[np.argsort(rows[:, 1] + rows[:, 3])]
    columns = columns[np.argsort(columns[:, 0] + columns[:, 2])]

    def covered(strips: np.ndarray, axis: int, lo: float, hi: float) -> np.ndarray:
        overlap = np.maximum(
            0, np.minimum(strips[:, axis + 2], hi) - np.maximum(strips[:, axis], lo)
        )
        return np.flatnonzero(
            overlap >= _SPAN_MIN_STRIP_COVERAGE * np.maximum(strips[:, axis + 2] - strips[:, axis], _NUMERICAL_EPSILON)
        )

    kept = set(np.flatnonzero(~np.isin(labels, (PROJECTED_ROW_HEADER_CLASS, SPANNING_CELL_CLASS))))
    occupied = set()
    for index in np.argsort(scores)[::-1]:
        if labels[index] not in (PROJECTED_ROW_HEADER_CLASS, SPANNING_CELL_CLASS):
            continue
        box = boxes[index]
        rr, cc = covered(rows, 1, box[1], box[3]), covered(columns, 0, box[0], box[2])
        if (
            len(rr) * len(cc) <= 1
            or rr[-1] - rr[0] + 1 != len(rr)
            or cc[-1] - cc[0] + 1 != len(cc)
        ):
            continue
        if labels[index] == PROJECTED_ROW_HEADER_CLASS and (len(rr) != 1 or len(cc) != len(columns)):
            continue
        cells = {(r, c) for r in rr for c in cc}
        if not cells & occupied:
            kept.add(index)
            occupied.update(cells)
    indices = sorted(kept)
    return labels[indices], boxes[indices], scores[indices]


def header_column_edges(
    vertical: Rules,
    predicted: np.ndarray,
    words: list[dict[str, Any]],
    region: list[float],
    header_bottom: float,
) -> list[float]:
    """Extend printed header dividers into an unruled numeric body when ink supports them."""
    x0, y0, x1, y1 = region
    if not y0 < header_bottom < y1:
        return []
    candidates = [
        p
        for p, segments in vertical
        if x0 + _RULE_COVERAGE_TOLERANCE < p < x1 - _RULE_COVERAGE_TOLERANCE
        and union_length(segments, y0, header_bottom) >= _HEADER_DIVIDER_MIN_COVERAGE * (header_bottom - y0)
    ]
    if len(candidates) < _MIN_PRINTED_COLUMN_DIVIDERS or abs(len(candidates) + 1 - len(predicted)) > max(
        _MIN_ALLOWED_COLUMN_COUNT_DELTA, _MAX_COLUMN_COUNT_DELTA_RATIO * len(predicted)
    ):
        return []
    edges = [x0, *candidates, x1]
    return edges if numeric_column_support(edges, words, header_bottom, y1) else []


def numeric_column_support(
    edges: list[float], words: list[dict[str, Any]], top: float, bottom: float
) -> bool:
    if min(np.diff(edges)) < _MIN_GRID_CELL_SPAN:
        return False
    # Reject a divider through independently printed values and require repeated
    # numeric evidence in most columns, including small tables with label stubs.
    numeric = [
        w
        for w in words
        if w["numeric"] and top < w["y"] < bottom and edges[0] < w["x"] < edges[-1]
    ]
    counts = np.zeros(len(edges) - 1, dtype=int)
    for w in numeric:
        if any(w["box"][0] + _NUMERIC_INK_EDGE_MARGIN < p < w["box"][2] - _NUMERIC_INK_EDGE_MARGIN for p in edges[1:-1]):
            return False
        counts[np.searchsorted(edges, w["x"]) - 1] += 1
    support = sum(counts >= _MIN_NUMBERS_PER_SUPPORTED_COLUMN)
    return support >= max(_MIN_SUPPORTED_NUMERIC_COLUMNS, len(counts) - _MAX_UNSUPPORTED_NUMERIC_COLUMNS) and support >= _MIN_SUPPORTED_NUMERIC_COLUMN_FRACTION * len(counts)


def supported_header_extension(
    body_edges: list[float], header_edges: list[float], words: list[dict[str, Any]], top: float, bottom: float
) -> bool:
    """Verify that an added divider separates independent numbers on repeated rows."""
    if not all(any(abs(edge - other) < _HEADER_EXTENSION_EDGE_TOLERANCE for other in header_edges) for edge in body_edges):
        return False
    numeric = [w for w in words if w["numeric"] and top < w["y"] < bottom]
    if not numeric:
        return False
    tolerance = max(_MIN_BASELINE_TOLERANCE, _NUMERIC_BASELINE_EM_TOLERANCE * float(np.median([w["box"][3] - w["box"][1] for w in numeric])))
    added = [i for i, edge in enumerate(header_edges[1:-1], 1)
             if all(abs(edge - existing) >= _HEADER_EXTENSION_EDGE_TOLERANCE for existing in body_edges)]
    for i in added:
        left = clusters([w["y"] for w in numeric if header_edges[i - 1] < w["x"] < header_edges[i]], tolerance)
        right = clusters([w["y"] for w in numeric if header_edges[i] < w["x"] < header_edges[i + 1]], tolerance)
        right_centers = [float(np.median(group)) for group in right]
        matches = sum(any(abs(float(np.median(group)) - center) <= tolerance for center in right_centers) for group in left)
        if matches < _MIN_MATCHING_HEADER_EXTENSION_ROWS:
            return False
    return bool(added)


def source_column_edges(
    edges: list[float], words: list[dict[str, Any]], top: float, bottom: float
) -> list[float]:
    """Resolve recurring numeric columns when a visual strip contains separate values."""
    eligible = [
        w for w in words if top < w["y"] < bottom and edges[0] < w["x"] < edges[-1]
    ]
    if not eligible:
        return edges
    tolerance = max(
        _MIN_BASELINE_TOLERANCE, _NUMERIC_BASELINE_EM_TOLERANCE * float(np.median([w["box"][3] - w["box"][1] for w in eligible]))
    )
    groups = []
    for word in sorted(eligible, key=lambda w: w["y"]):
        if not groups or word["y"] - groups[-1][0]["y"] > tolerance:
            groups.append([])
        groups[-1].append(word)
    rows = []
    for group in groups:
        ordered = sorted(group, key=lambda word: word["x"])
        range_parts = set()
        for i in range(len(ordered) - 2):
            left, connector, right = ordered[i:i + 3]
            if (left["numeric"] and right["numeric"] and connector.get("text", "") in {"/", "-", "–", "—", "−"}
                    and connector["box"][0] - left["box"][2] < _RANGE_CONNECTOR_MAX_GAP and right["box"][0] - connector["box"][2] < _RANGE_CONNECTOR_MAX_GAP):
                range_parts.update((id(left), id(right)))
        for left, right in zip(ordered[:-1], ordered[1:], strict=True):
            label = right.get("text", "")
            if (left["numeric"] and right["numeric"] and label.startswith(("-", "−"))
                    and left.get("text", "").isdigit() and label[1:].isdigit()
                    and right["box"][0] - left["box"][2] < _SIGNED_RANGE_MAX_GAP):
                range_parts.update((id(left), id(right)))
        numeric = []
        for word in group:
            if not word["numeric"] or id(word) in range_parts:
                continue
            # Numeric prefixes in nearby text labels are not a data column.
            if any(
                any(ch.isalpha() for ch in other.get("text", ""))
                and max(
                    other["box"][0] - word["box"][2],
                    word["box"][0] - other["box"][2],
                    0,
                )
                < _NUMERIC_LABEL_MAX_GAP
                for other in group
            ):
                continue
            numeric.append(word)
        if len(numeric) >= _MIN_SOURCE_ROW_NUMERALS:
            rows.append((sorted(numeric, key=lambda w: w["x"]), group))
    if len(rows) < _MIN_SOURCE_COLUMN_ROWS:
        return edges
    count, support = Counter(len(r) for r, _ in rows).most_common(1)[0]
    if support < max(_MIN_SOURCE_COLUMN_ROWS, _MIN_SOURCE_COLUMN_ROW_AGREEMENT * len(rows)):
        return edges
    complete = [(r, g) for r, g in rows if len(r) == count]
    gaps = []
    for c in range(count - 1):
        lo = max(r[c]["box"][2] for r, _ in complete)
        hi = min(r[c + 1]["box"][0] for r, _ in complete)
        if hi - lo < _MIN_INTER_NUMERIC_GAP:
            return edges
        gaps.append((lo, hi))
    # Printed stub labels may occupy a strip that the neural model fused with
    # the first or last numeric column. Establish the boundary from repeated
    # independent text and numeric ink on the same baselines.
    for side in (0, -1):
        label_gaps = []
        for values, group in complete:
            number = values[side]
            labels = [
                w
                for w in group
                if any(ch.isalpha() for ch in w.get("text", ""))
                and (
                    w["box"][2] < number["box"][0]
                    if side == 0
                    else w["box"][0] > number["box"][2]
                )
            ]
            if labels:
                label_gaps.append(
                    (max(w["box"][2] for w in labels), number["box"][0])
                    if side == 0
                    else (number["box"][2], min(w["box"][0] for w in labels))
                )
        if len(label_gaps) >= max(_MIN_STUB_BOUNDARY_ROWS, _MIN_STUB_BOUNDARY_ROW_FRACTION * len(complete)):
            lo = max(a for a, _ in label_gaps)
            hi = min(b for _, b in label_gaps)
            if hi - lo >= _MIN_GRID_CELL_SPAN:
                gaps.append((lo, hi))
    candidate = list(edges)
    for lo, hi in gaps:
        if not any(lo - _NUMERIC_INK_EDGE_MARGIN <= edge <= hi + _NUMERIC_INK_EDGE_MARGIN for edge in candidate):
            candidate.append((lo + hi) / 2)
    # A visual boundary cutting through a recurring printed number cannot
    # represent a physical column separator.
    numeric = [w for row, _ in complete for w in row]
    candidate = [
        edge
        for edge in sorted(candidate)
        if edge in (edges[0], edges[-1])
        or sum(w["box"][0] + _NUMERIC_INK_EDGE_MARGIN < edge < w["box"][2] - _NUMERIC_INK_EDGE_MARGIN for w in numeric) < _MAX_NUMBER_CROSSINGS_BEFORE_REJECTING_EDGE
    ]
    if len(candidate) < _MIN_GRID_BOUNDARIES or min(np.diff(candidate)) < _MIN_GRID_CELL_SPAN:
        return edges
    if any(
        len({int(np.searchsorted(candidate, w["x"]) - 1) for w in row}) != len(row)
        for row, _ in complete
    ):
        return edges
    return candidate


def native_baselines(
    words: list[dict[str, Any]],
    top: float,
    bottom: float,
    columns: list[float],
    *,
    strict_text_bands: bool = False,
) -> list[float]:
    eligible = [w for w in words if top < w["y"] < bottom]
    if not eligible:
        return []
    em = float(np.median([w["box"][3] - w["box"][1] for w in eligible]))
    tol = max(_MIN_BASELINE_TOLERANCE, _NATIVE_ROW_EM_TOLERANCE * em)
    groups = []
    for word in sorted(eligible, key=lambda w: w["y"]):
        if not groups or word["y"] - groups[-1][0]["y"] > tol:
            groups.append([])
        groups[-1].append(word)
    numeric = []
    text = []
    for group in groups:
        distinct = {
            int(np.searchsorted(columns, w["x"]) - 1) for w in group if w["numeric"]
        }
        numeric_words = [w for w in group if w["numeric"]]
        if len(distinct) >= _MIN_BASELINE_DISTINCT_COLUMNS:
            numeric.append(float(np.median([w["y"] for w in numeric_words])))
        elif len(group) >= _MIN_BASELINE_GROUP_WORDS and (
            not strict_text_bands
            or len({int(np.searchsorted(columns, w["x"]) - 1) for w in group}) >= _MIN_BASELINE_DISTINCT_COLUMNS
        ):
            text.append(float(np.median([w["y"] for w in group])))
    if len(numeric) < _MIN_NATIVE_NUMERIC_BASELINES:
        return []
    gaps = np.diff(numeric)
    typical = float(np.median(gaps))
    # Add text-only section/group bands in genuine gaps between numeric rows.
    extras = []
    for group in clusters(text, max(tol, typical * _TEXT_ROW_CLUSTER_PITCH_RATIO)):
        center = float(np.mean(group))
        if (
            min(abs(center - v) for v in numeric) > _TEXT_ROW_MIN_DISTANCE_RATIO * typical
            and top + typical * _TEXT_ROW_PAGE_EDGE_PITCH_MARGIN < center < bottom - typical * _TEXT_ROW_PAGE_EDGE_PITCH_MARGIN
        ):
            extras.append(center)
    return sorted(numeric + extras)


def snap_cuts(cuts: list[float], rules: list[float], tolerance: float) -> list[float]:
    return [
        min(rules, key=lambda v: abs(v - c))
        if rules and min(abs(v - c) for v in rules) <= tolerance
        else c
        for c in cuts
    ]


def components(
    x: list[float],
    y: list[float],
    horizontal: Rules,
    vertical: Rules,
    first: int,
    stop: int,
) -> list[tuple[int, int, int, int]] | None:
    """Reconstruct rectangular cells from interruption of otherwise printed separators."""
    cols = len(x) - 1
    root = {(r, c): (r, c) for r in range(first, stop) for c in range(cols)}

    def find(cell: tuple[int, int]) -> tuple[int, int]:
        while root[cell] != cell:
            cell = root[cell]
        return cell

    for r in range(first, stop):
        for c in range(cols):
            if (
                c + 1 < cols
                and rule_coverage(vertical, x[c + 1], y[r], y[r + 1]) < _MIN_UNMERGED_DIVIDER_COVERAGE
            ):
                root[find((r, c + 1))] = find((r, c))
            if (
                r + 1 < stop
                and rule_coverage(horizontal, y[r + 1], x[c], x[c + 1]) < _MIN_UNMERGED_DIVIDER_COVERAGE
            ):
                root[find((r + 1, c))] = find((r, c))
    groups = defaultdict(list)
    for cell in root:
        groups[find(cell)].append(cell)
    spans = []
    for cells in groups.values():
        if len(cells) < _MIN_MERGED_COMPONENT_CELLS:
            continue
        r, c = min(v[0] for v in cells), min(v[1] for v in cells)
        h, w = max(v[0] for v in cells) - r + 1, max(v[1] for v in cells) - c + 1
        if h * w != len(cells):
            return None
        spans.append((r, c, h, w))
    return spans


def conflicting_header_span(
    span: tuple[int, int, int, int],
    x: list[float],
    y: list[float],
    words: list[dict[str, Any]],
    vertical: Rules,
) -> bool:
    """A span cannot absorb separately printed header leaves through an empty band."""
    r, c, h, w = span
    if w < 2:
        return False
    ink = [word for word in words if word.get("text", "").strip()
           and x[c] < word["x"] < x[c+w] and y[r] < word["y"] < y[r+h]]
    if len(ink) < 2:
        return False
    em = float(np.median([word["box"][3]-word["box"][1] for word in ink]))
    tolerance = max(_MIN_BASELINE_TOLERANCE, min(.008, .35*em))
    groups = []
    for word in sorted(ink,key=lambda item:item["y"]):
        if not groups or word["y"]-groups[-1][0]["y"]>tolerance:
            groups.append([])
        groups[-1].append(word)
    for group in groups:
        slots = defaultdict(list)
        years = []
        for word in group:
            col = int(np.searchsorted(x,word["x"])-1)
            box = word["box"]
            if box[0] < x[col] - _NUMERIC_INK_EDGE_MARGIN or box[2] > x[col+1] + _NUMERIC_INK_EDGE_MARGIN:
                continue
            slots[col].append(word)
            text = re.sub(r"⁽[⁰¹²³⁴⁵⁶⁷⁸⁹]+⁾|[¹²³⁴⁵⁶⁷⁸⁹]+$", "", word["text"]).strip(" *")
            if re.fullmatch(r"\d{4}",text) and 1900<=int(text)<=2100 and abs(word["x"]-(x[col]+x[col+1])/2)<=.32*(x[col+1]-x[col]):
                years.append((col,int(text),word))
        # Separate, centered year labels on the same baseline establish
        # independent cells even when a shared unit strip has no dividers.
        if len({col for col,_,_ in years})>=2 and len({value for _,value,_ in years})>=2:
            years.sort(key=lambda item:item[2]["x"])
            if any(a[0]!=b[0] and a[1]!=b[1] and not any(
                a[2]["x"] < item["x"] < b[2]["x"] and item["text"].strip() in {"-", "–", "—", "/"}
                for item in group
            ) for a,b in zip(years,years[1:])):
                return True
        # Visible vertical rules crossing the printed label baseline also
        # distinguish neighboring textual headers, irrespective of their color.
        for col in range(c,c+w-1):
            if col not in slots or col+1 not in slots:
                continue
            band = [*slots[col],*slots[col+1]]
            lower=min(item["box"][1] for item in band)
            upper=max(item["box"][3] for item in band)
            if rule_coverage(vertical,x[col+1],lower,upper)>=.5:
                return True
    return False


def refined_detections(
    detection: Detection,
    geometry: dict[str, Any] | None,
    *,
    verified_spans: set[tuple[int, int, int, int]] | None = None,
    allow_header_grid: bool = False,
    allow_model_grid: bool = False,
    prefer_dark_rules: bool = False,
    refine_source_columns: bool = False,
) -> Detection:
    labels, boxes, scores = detection
    if (
        not geometry
        or not sum(labels == COLUMN_HEADER_CLASS)
        or not sum(labels == ROW_CLASS)
        or not sum(labels == COLUMN_CLASS)
    ):
        return detection
    x0, y0, x1, y1 = geometry["region"]
    width = x1 - x0
    horizontal = rule_groups(geometry["horizontal"], _PRINTED_RULE_CLUSTER_TOLERANCE)
    vertical = rule_groups(geometry["vertical"], _PRINTED_RULE_CLUSTER_TOLERANCE)
    printed_vertical = vertical
    header_box = boxes[labels == COLUMN_HEADER_CLASS][np.argmax(scores[labels == COLUMN_HEADER_CLASS])]
    header_bottom = header_box[3]
    predicted_rows = boxes[labels == ROW_CLASS]
    predicted_columns = boxes[labels == COLUMN_CLASS]
    typical = float(np.median(predicted_rows[:, 3] - predicted_rows[:, 1]))
    used_dark = strict_text_bands = False
    if prefer_dark_rules:
        dark_h = rule_groups(geometry.get("dark_horizontal", []), _PRINTED_RULE_CLUSTER_TOLERANCE)
        dark_v = rule_groups(geometry.get("dark_vertical", []), _PRINTED_RULE_CLUSTER_TOLERANCE)
        dark_full = [p for p, g in dark_h if union_length(g, x0, x1) >= _FULL_WIDTH_RULE_MIN_COVERAGE * width]
        if (
            len(dark_v) >= _MIN_PRINTED_COLUMN_DIVIDERS
            and any(abs(p - y0) <= _DARK_RULE_TOP_TOLERANCE for p in dark_full)
            and any(
                p > y0 + _MIN_HEADER_HEIGHT and abs(p - header_bottom) <= 1.0 * typical
                for p in dark_full
            )
        ):
            used_dark = True
            strict_text_bands = len(horizontal) > len(dark_h) + _DARK_RULE_TEXT_BAND_DELTA
            horizontal, vertical = dark_h, dark_v
    hrules = [
        p
        for p, g in horizontal
        if union_length(g, x0, x1) >= _PARTIAL_WIDTH_RULE_MIN_COVERAGE * width and y0 + _MIN_GRID_CELL_SPAN < p < y1 - _MIN_GRID_CELL_SPAN
    ]
    full_rules = [p for p, g in horizontal if union_length(g, x0, x1) >= _FULL_WIDTH_RULE_MIN_COVERAGE * width]
    near = [
        p
        for p in full_rules
        if abs(p - header_bottom) < (1.0 if used_dark else _HEADER_RULE_SNAP_PITCH_RATIO) * typical
        and p > y0 + _MIN_HEADER_HEIGHT
    ]
    if near:
        header_bottom = min(near, key=lambda p: abs(p - header_bottom))
    xs = [
        p
        for p, g in vertical
        if union_length(g, header_bottom, y1) >= _BODY_DIVIDER_MIN_COVERAGE * (y1 - header_bottom)
        and x0 + _MIN_GRID_CELL_SPAN < p < x1 - _MIN_GRID_CELL_SPAN
    ]
    use_x = len(xs) >= _MIN_PRINTED_COLUMN_DIVIDERS and abs(len(xs) + 1 - len(predicted_columns)) <= max(
        _MIN_ALLOWED_COLUMN_COUNT_DELTA, _MAX_COLUMN_COUNT_DELTA_RATIO * len(predicted_columns)
    )
    model_columns = False
    if use_x:
        x = [x0, *xs, x1]
        # A visible divider may stop below the column headings while the
        # numeric body continues without that rule. Prefer the printed edge
        # when it agrees with the model and repeated source values on both sides.
        if allow_header_grid and len(x) - 1 < len(predicted_columns):
            header_edges = header_column_edges(
                vertical, predicted_columns, geometry["words"], geometry["region"], header_bottom
            )
            if len(header_edges) == len(predicted_columns) + 1 and supported_header_extension(
                x, header_edges, geometry["words"], header_bottom, y1
            ):
                x = header_edges
                use_x = False  # The missing body rule cannot verify body merges.
    elif allow_header_grid:
        x = header_column_edges(
            vertical,
            predicted_columns,
            geometry["words"],
            geometry["region"],
            header_bottom,
        )
    else:
        x = []
    if not x and allow_model_grid and len(predicted_columns) >= _MIN_MODEL_GRID_COLUMNS:
        x = predicted_edges(predicted_columns, 0, x0, x1)
        if (
            not numeric_column_support(x, geometry["words"], header_bottom, y1)
            and not refine_source_columns
        ):
            return detection
        model_columns = True
    source_refined = False
    if refine_source_columns:
        initial = x or [x0, *xs, x1]
        repaired = source_column_edges(initial, geometry["words"], header_bottom, y1)
        if repaired != initial:
            x = repaired
            source_refined = True
        elif model_columns and not numeric_column_support(
            x, geometry["words"], header_bottom, y1
        ):
            return detection
    if not x:
        return detection
    header_rules = [p for p in hrules if y0 + _HEADER_RULE_EDGE_MARGIN < p < header_bottom - _HEADER_RULE_EDGE_MARGIN]
    original_header_rows = sum(
        (predicted_rows[:, 1] + predicted_rows[:, 3]) / 2 < header_bottom
    )
    header_rule_grid = (
        used_dark
        or bool(header_rules)
        and len(header_rules) + 1 <= max(2, original_header_rows + 1)
    )
    if header_rule_grid:
        hy = [y0, *header_rules, header_bottom]
    else:
        pr = predicted_rows[
            (predicted_rows[:, 1] + predicted_rows[:, 3]) / 2 < header_bottom
        ]
        hy = predicted_edges(pr, 1, y0, header_bottom)
    centers = native_baselines(
        geometry["words"], header_bottom, y1, x, strict_text_bands=strict_text_bands
    )
    original_body = len(predicted_rows) - original_header_rows
    if len(centers) < _MIN_NATIVE_NUMERIC_BASELINES or not _MIN_NATIVE_BODY_ROW_RATIO * max(1, original_body) <= len(
        centers
    ) <= _MAX_NATIVE_BODY_ROW_RATIO * max(1, original_body):
        return detection
    if (
        model_columns
        and not source_refined
        and not _MIN_MODEL_BODY_ROW_RATIO * original_body <= len(centers) <= _MAX_MODEL_BODY_ROW_RATIO * original_body
    ):
        return detection
    typical_body = float(np.median(np.diff(centers)))
    cuts = [(a + b) / 2 for a, b in zip(centers[:-1], centers[1:], strict=True)]
    cuts = snap_cuts(
        cuts, [p for p in hrules if p > header_bottom], _BODY_RULE_SNAP_PITCH_RATIO * typical_body
    )
    y = [*hy, *cuts, y1]
    if min(np.diff(x)) < _MIN_GRID_CELL_SPAN or min(np.diff(y)) < _MIN_GRID_CELL_SPAN:
        return detection
    headers = len(hy) - 1
    nr, nc = len(y) - 1, len(x) - 1

    def make_box(r: int, c: int, h: int, w: int) -> list[float]:
        return [x[c], y[r], x[c + w], y[r + h]]

    output = [(TABLE_CLASS, make_box(0, 0, nr, nc), 1.0)]
    output.extend((COLUMN_CLASS, make_box(0, c, nr, 1), 1.0) for c in range(nc))
    output.extend((ROW_CLASS, make_box(r, 0, 1, nc), 1.0) for r in range(nr))
    output.append((COLUMN_HEADER_CLASS, make_box(0, 0, headers, nc), float(max(scores[labels == COLUMN_HEADER_CLASS]))))
    spans = []
    header_spans = (
        components(x, y, horizontal, vertical, 0, headers)
        if header_rule_grid and not model_columns
        else None
    )
    if header_spans is not None:
        spans.extend((s, SPANNING_CELL_CLASS, 1.0, True) for s in header_spans)
    # A body rule grid can establish merges only when horizontal separators cover the numeric interior.
    body_cross = [
        rule_coverage(horizontal, p, x[1], x[-2]) for p in y[headers + 1 : -1]
    ]
    body_spans = (
        components(x, y, horizontal, vertical, headers, nr)
        if use_x
        and not source_refined
        and body_cross
        and np.mean(np.array(body_cross) > _MIN_BODY_SEPARATOR_COVERAGE) >= _MIN_SUPPORTED_BODY_SEPARATOR_FRACTION
        else None
    )
    if body_spans is not None:
        spans.extend(
            (s, PROJECTED_ROW_HEADER_CLASS if s[1] == 0 and s[2] == 1 and s[3] == nc else SPANNING_CELL_CLASS, 1.0, True)
            for s in body_spans
        )
    for i in np.argsort(scores)[::-1]:
        if labels[i] not in (PROJECTED_ROW_HEADER_CLASS, SPANNING_CELL_CLASS):
            continue
        b = boxes[i]
        r0, r1 = [int(np.argmin(np.abs(np.array(y) - v))) for v in (b[1], b[3])]
        c0, c1 = [int(np.argmin(np.abs(np.array(x) - v))) for v in (b[0], b[2])]
        if r0 >= r1 or c0 >= c1 or (r1 - r0) * (c1 - c0) <= 1:
            continue
        if (
            r0 < headers
            and header_spans is not None
            or r0 >= headers
            and body_spans is not None
        ):
            continue
        s = (r0, c0, r1 - r0, c1 - c0)
        if source_refined and r0 >= headers:
            data_slots = {
                (
                    int(np.searchsorted(y, w["y"]) - 1),
                    int(np.searchsorted(x, w["x"]) - 1),
                )
                for w in geometry["words"]
                if w["numeric"] and x[c0] < w["x"] < x[c1] and y[r0] < w["y"] < y[r1]
            }
            if len(data_slots) > 1:
                continue
        if box_iou(make_box(*s), b) > _MIN_MERGED_CELL_GRID_IOU:
            spans.append((s, int(labels[i]), float(scores[i]), False))
    occupied = set()
    for s, category, score, rule_verified in sorted(
        spans, key=lambda a: a[2], reverse=True
    ):
        r, c, h, w = s
        if r < headers and conflicting_header_span(s,x,y,geometry["words"],printed_vertical):
            continue
        area = {(rr, cc) for rr in range(r, r + h) for cc in range(c, c + w)}
        if not area & occupied:
            occupied.update(area)
            output.append((category, make_box(*s), score))
            if rule_verified and verified_spans is not None:
                verified_spans.add(s)
    return (
        np.array([a[0] for a in output]),
        np.array([a[1] for a in output], dtype=np.float32),
        np.array([a[2] for a in output]),
    )
