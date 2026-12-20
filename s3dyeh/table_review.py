"""Explicit two-pass table review. The caller controls the reader and all network access."""

from __future__ import annotations

import re
from collections.abc import Callable
from hashlib import sha256

import pymupdf

from .book import search_key
from .defaults import BBOX_COORDINATE_COUNT, COORDINATE_SCALE
from .statistical_checks import literal_number
from .table_completeness import _year_grid, inspect_table
from .tables import _display_words

# Extraction tolerances and evidence requirements.
_MIN_REVIEWED_TABLE_HEADERS = 2
_MIN_REVIEW_REGION_OVERLAP = 0.75


Rect = pymupdf.Rect


def _render(page: pymupdf.Page, box: Rect) -> bytes:
    scale = min(4, 1800 / max(box.width, box.height))
    return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box, alpha=False).tobytes("png")


def _key(text: str) -> str:
    return search_key(text).replace(" ", "")


def _check(plan: dict, data: dict, reference: list[list[str]] | None) -> str:
    headers = data["headers_left_to_right"]
    rows = data["rows_top_to_bottom"]
    if data["uncertain_cells"]:
        return "uncertain_cells"
    if len(headers) < _MIN_REVIEWED_TABLE_HEADERS or headers != plan["headers_left_to_right"] or not any(h.strip() for h in headers):
        return "header_mismatch"
    if not rows or len(rows) != plan["body_row_count"] or any(len(row) != len(headers) for row in rows):
        return "row_count_or_width_mismatch"
    for row, field in ((rows[0], "first_label"), (rows[-1], "last_label")):
        label = _key(plan[field])
        if not label or not any(label == _key(re.sub(r"^\d+\.\s*|\s*\(\d+\)$", "", cell)) for cell in row):
            return "row_label_mismatch"
    if reference is None:
        return ""
    if headers != reference[0] or len(rows) != len(reference) - 1:
        return "source_structure_mismatch"
    for row, printed in zip(rows, reference[1:], strict=True):
        if _key(row[1]) != _key(printed[1]):
            return "source_label_mismatch"
        for i in (0, 2):
            if literal_number(row[i]) != literal_number(printed[i]) or row[i].replace(",", "") != printed[i].replace(
                ",", ""
            ):
                return "source_number_mismatch"
    return ""


def review_table(
    page: pymupdf.Page,
    target: dict,
    *,
    locate: Callable[[bytes, tuple[int, int]], dict],
    transcribe: Callable[[bytes, dict], dict],
) -> dict:
    """Inspect one flagged table. locate sees the whole page, transcribe sees only the selected grid.

    The anchor is in thousandths of displayed page width and height from the top left.
    The result is a review record only. It never replaces source cells or enters the index.
    """
    if not target.get("requires_review") or target.get("role") != "table" or target.get("page") != page.number + 1:
        raise ValueError("Expected a flagged table from the specified PDF page")
    fragment = Rect(target["bbox"]) & page.rect
    if fragment.is_empty:
        raise ValueError("Expected a nonempty table fragment")
    words = _display_words(page, (0, 0))
    if target.get("cells") and set(target.get("review_reasons", ())) <= {
        "single_column_fragment",
        "ambiguous_headers",
        "no_data_rows",
    }:
        status, found = inspect_table(fragment, target["cells"], words)
        if status == "recovered" and found:
            return dict(
                locator=target["locator"],
                page=page.number + 1,
                status="candidate",
                requires_review=True,
                method="local",
                source_match="positioned_rows",
                image_bbox=list(found.bounds & page.rect),
                transcription={
                    "headers_left_to_right": found.rows[0],
                    "rows_top_to_bottom": found.rows[1:],
                    "uncertain_cells": [],
                },
            )
    w, h = page.rect.width, page.rect.height
    anchor = (round(500 * (fragment.x0 + fragment.x1) / w), round(500 * (fragment.y0 + fragment.y1) / h))
    plan = locate(_render(page, page.rect), anchor)
    result = dict(locator=target["locator"], page=page.number + 1, requires_review=True, layout=plan, status="rejected")
    if plan.get("is_table") is not True:
        return {**result, "reason": "not_a_table"}
    coords = plan.get("bbox_xyxy_1000")
    if not isinstance(coords, list) or len(coords) != BBOX_COORDINATE_COUNT or not all(type(n) is int and 0 <= n <= COORDINATE_SCALE for n in coords):
        return {**result, "reason": "invalid_bounds"}
    detected = Rect([a * b / COORDINATE_SCALE for a, b in zip(coords, [w, h, w, h], strict=True)])
    if detected.is_empty or not detected.contains(fragment.tl + (fragment.br - fragment.tl) * 0.5):
        return {**result, "reason": "wrong_region"}
    headers = plan.get("headers_left_to_right", [])
    if len(headers) < _MIN_REVIEWED_TABLE_HEADERS or not any(h.strip() for h in headers) or plan.get("body_row_count", 0) < 1:
        return {**result, "reason": "missing_structure"}
    grid = _year_grid(fragment, words)
    if grid:
        box, reference = grid
        if (box & detected).get_area() < _MIN_REVIEW_REGION_OVERLAP * max(box.get_area(), detected.get_area()):
            return {**result, "reason": "source_region_mismatch"}
        if reference[0] != plan["headers_left_to_right"] or len(reference) != plan["body_row_count"] + 1:
            return {**result, "reason": "source_structure_mismatch"}
    else:
        box, reference = detected + (-10, -12, 10, 12), None
    box &= page.rect
    image = _render(page, box)
    data = transcribe(image, plan)
    result.update(image_bbox=list(box), image_sha256=sha256(image).hexdigest(), transcription=data)
    error = _check(plan, data, reference)
    if error:
        return {**result, "reason": error}
    result.update(status="candidate", source_match="positioned_rows" if reference else "manual_review_needed")
    return result
