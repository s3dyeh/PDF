"""Select unresolved statistical regions and review them with whole-page context."""

from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pymupdf

from . import usage
from .book import search_key
from .defaults import (
    BBOX_COORDINATE_COUNT,
    COORDINATE_SCALE,
    PDF_ROTATION_QUARTER_TURN,
    PDF_ROTATION_THREE_QUARTER_TURN,
)
from .evidence_review import screen_suggestion
from .pdf import Page
from .statistical_checks import literal_number
from .vision import _cells, _latex

# Extraction tolerances and evidence requirements.
_MIN_EXCLUDED_TABLE_ROWS = 2
_MIN_REVIEWED_TABLE_ROWS = 2
_MIN_REVIEWED_TABLE_COLUMNS = 2
_MAX_HEADER_FRAGMENT_CELLS = 3
_COVER_MIN_WIDTH_RATIO = 0.85
_COVER_MIN_HEIGHT_RATIO = 0.35
_HEADER_MAX_BOTTOM_RATIO = 0.15
_HEADER_MAX_HEIGHT_RATIO = 0.11
_HEADER_MIN_WIDTH_RATIO = 0.65
_MIN_PROTECTED_BOX_CONTAINMENT = 0.9
_MIN_PARENT_BOX_CONTAINMENT = 0.72
_MAX_BANNER_HEIGHT_RATIO = 0.13
_MIN_BANNER_ASPECT_RATIO = 2.4
_BANNER_PARENT_SEARCH_HEIGHT_RATIO = 0.55
_MIN_PARENT_AREA_MULTIPLIER = 1.65
_MAX_PARENT_PAGE_AREA_RATIO = 0.48
_MIN_PARENT_CHILD_CONTAINMENT = 0.94
_MIN_PROTECTED_CONTENT_COVERAGE = 0.85
_MIN_EXISTING_TEXT_OVERLAP = 0.5
_MIN_IMAGE_PAGE_COVERAGE = 0.35
_ROTATION_MATRIX_AXIS_TOLERANCE = 0.05
_MAX_DETAIL_RENDER_SCALE = 5.0
_DETAIL_RENDER_EDGE_PIXELS = 4000
_MAX_PAGE_REVIEW_RENDER_SCALE = 2.4
_PAGE_REVIEW_RENDER_EDGE_PIXELS = 2600


if TYPE_CHECKING:
    from .vllm import VLLM

Record = dict[str, Any]
Rect = pymupdf.Rect
_REPORT_TITLE = re.compile(r"\b(?:تقرير|report)\b", re.IGNORECASE)
_EDITION = re.compile(r"\b(?:[إا]صدار|issue|edition)\b", re.IGNORECASE)
_YEAR = re.compile(r"\b(?:19|20)[0-9]{2}\b")
_NUMBER = re.compile(r"(?<!\w)\d+(?:[.,٬٫]\d+)*(?!\w)")


def _coverage(inner: Rect, outer: Rect) -> float:
    return (inner & outer).get_area() / inner.get_area() if not inner.is_empty else 0.0


def _cover(page: Page, box: Rect) -> bool:
    if page.page_idx or box.width < _COVER_MIN_WIDTH_RATIO * page.width or box.height < _COVER_MIN_HEIGHT_RATIO * page.height:
        return False
    text = search_key("\n".join(b.text for b in page.blocks if b.role != "page_number" and b.text))
    return bool(_REPORT_TITLE.search(text) and _EDITION.search(text) and _YEAR.search(text)
                and not any(not _YEAR.fullmatch(token) and token != "1" for token in _NUMBER.findall(text)))


def review_exclusions(page: Page, items: list[Record], charts: list[Record], tables: list[Record]) -> dict[str, tuple[str, str | None]]:
    """Find page decoration and duplicate fragments before making a network request."""
    skipped = {}
    area = page.width * page.height
    if area <= 0:
        return skipped
    chart_boxes = [(chart, Rect(chart["bbox"])) for chart in charts if chart.get("bbox")]
    table_boxes = [(table, Rect(table["bbox"])) for table in tables if table.get("bbox") and len(table.get("cells", [])) >= _MIN_EXCLUDED_TABLE_ROWS]
    for item in items:
        if not item.get("bbox"):
            skipped[item["locator"]] = ("missing_region", None)
            continue
        box = Rect(item["bbox"])
        if box.is_empty:
            skipped[item["locator"]] = ("missing_region", None)
            continue
        locator = item["locator"]
        if item["role"] == "table":
            cells = [cell.strip() for row in item.get("cells", []) for cell in row if cell.strip()]
            numbers = [cell for cell in cells if literal_number(cell) is not None]
            header_band = box.y1 <= _HEADER_MAX_BOTTOM_RATIO * page.height and box.height <= _HEADER_MAX_HEIGHT_RATIO * page.height and box.width >= _HEADER_MIN_WIDTH_RATIO * page.width
            if header_band and 0 < len(cells) <= _MAX_HEADER_FRAGMENT_CELLS and len(numbers) <= 1 and all(re.fullmatch(r"0\d", search_key(n)) for n in numbers):
                skipped[locator] = ("section_heading", None)
            continue
        if not item.get("chart_data", {}).get("series") and _cover(page, box):
            skipped[locator] = ("report_cover", None)
            continue
        if item.get("chart_data", {}).get("series"):
            continue
        for table, outer in table_boxes:
            if _coverage(box, outer) < _MIN_PROTECTED_BOX_CONTAINMENT:
                continue
            if _coverage(outer, box) >= _MIN_PARENT_BOX_CONTAINMENT:
                skipped[locator] = ("same_panel_as_table", table["locator"])
                break
            if box.height <= _MAX_BANNER_HEIGHT_RATIO * page.height and box.width >= _MIN_BANNER_ASPECT_RATIO * box.height and box.y0 < outer.y1 - _BANNER_PARENT_SEARCH_HEIGHT_RATIO * outer.height:
                skipped[locator] = ("table_heading_fragment", table["locator"])
                break
        if locator in skipped:
            continue
        parents = [(parent, outer) for parent, outer in chart_boxes if parent["locator"] != locator
                   and _MIN_PARENT_AREA_MULTIPLIER * box.get_area() <= outer.get_area() <= _MAX_PARENT_PAGE_AREA_RATIO * area and _coverage(box, outer) >= _MIN_PARENT_CHILD_CONTAINMENT]
        if parents:
            parent, _ = min(parents, key=lambda pair: pair[1].get_area())
            skipped[locator] = ("contained_chart_fragment", parent["locator"])
    # Follow at most one smaller-to-larger chain per step so the audit points at the reviewed panel.
    for locator, (reason, owner) in list(skipped.items()):
        while owner in skipped:
            owner = skipped[owner][1]
        skipped[locator] = (reason, owner)
    return skipped


def _normalized_box(box, width: float, height: float) -> list[int]:
    return [round(max(0, min(COORDINATE_SCALE, value * COORDINATE_SCALE / edge))) for value, edge in zip(box, (width, height) * 2, strict=True)]


def _text_target(page: Page, items: list[Record]) -> Record:
    protected = [b.bbox for b in page.blocks if b.bbox and (b.kind in {"table", "equation"} or b.role in {"chart", "map", "infographic"})]
    protected.extend(item["bbox"] for item in items if item.get("bbox"))
    local = [{"locator": b.locator, "bbox": b.bbox, "text": b.text} for b in page.blocks
             if b.bbox and b.kind not in {"table", "image", "equation"} and b.text.strip()]
    return {"locator": f"page:{page.page_idx + 1}:text-review", "role": "text", "page": page.page_idx + 1,
            "bbox": (0, 0, page.width, page.height), "existing_text": local, "protected_regions": protected}


def _request_target(id_: str, item: Record, width: float, height: float) -> Record:
    target = {"id": id_, "role": item["role"], "bbox": _normalized_box(item["bbox"], width, height)}
    if item["role"] == "text":
        target["existing_text"] = [{"text": b["text"], "bbox": _normalized_box(b["bbox"], width, height)}
                                   for b in item["existing_text"]]
        target["protected_regions"] = [_normalized_box(b, width, height) for b in item["protected_regions"]]
    return target


def _already_read(text: str, existing: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(search_key(text)) + r"(?!\w)", search_key(existing)))


def _text_review(item: Record, value: object, *, digest: str, model: str) -> Record:
    record = {"locator": item["locator"], "task": "text", "page": item["page"], "requires_review": True,
              "scope": "page", "image_sha256": digest, "model": model, "target_bbox": item["bbox"]}
    if not isinstance(value, dict) or value.get("status") not in {"complete", "partial", "not_data"}:
        return {**record, "status": "incomplete", "reason": "invalid_target_response"}
    uncertain, segments = value.get("uncertain"), value.get("segments")
    if not isinstance(uncertain, list) or not isinstance(segments, list):
        return {**record, "status": "incomplete", "reason": "invalid_target_response"}
    found = []
    invalid = 0
    for segment in segments:
        if not isinstance(segment, dict):
            invalid += 1
            continue
        text, bounds = segment.get("text"), segment.get("bbox")
        if (not isinstance(text, str) or not any(c.isalnum() for c in text) or not isinstance(bounds, list) or len(bounds) != BBOX_COORDINATE_COUNT
                or any(type(v) is not int or not 0 <= v <= COORDINATE_SCALE for v in bounds)
                or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]):
            invalid += 1
            continue
        box = Rect([v * edge / COORDINATE_SCALE for v, edge in zip(bounds, item["bbox"][2:] * 2, strict=True)])
        if any(_coverage(box, Rect(b)) >= _MIN_PROTECTED_CONTENT_COVERAGE for b in item["protected_regions"]):
            continue
        nearby = [b for b in item["existing_text"] if _coverage(box, Rect(b["bbox"])) >= _MIN_EXISTING_TEXT_OVERLAP
                  or _coverage(Rect(b["bbox"]), box) >= _MIN_EXISTING_TEXT_OVERLAP]
        if any(_already_read(text, b["text"]) for b in nearby):
            continue
        if any(search_key(text) == search_key(b["text"]) and _coverage(box, Rect(b["bbox"])) >= _MIN_EXISTING_TEXT_OVERLAP for b in found):
            continue
        found.append({"text": text.strip(), "bbox": tuple(box),
                      "relationship": "alternative_reading" if nearby else "new_text",
                      **({"local_locators": [b["locator"] for b in nearby]} if nearby else {})})
    partial = value["status"] == "partial" or uncertain or invalid
    if found:
        return {**record, "status": "partial" if partial else "candidate", "segments": found,
                "uncertain": uncertain, "invalid_segments": invalid}
    return {**record, "status": "incomplete" if partial else "skipped", "reason": "uncertain_text" if partial else "no_additional_text",
            "uncertain": uncertain, "invalid_segments": invalid}


def _review_row(item: Record, value: object, *, digest: str, model: str) -> Record:
    record = {"locator": item["locator"], "task": item["role"], "requires_review": True, "model": model,
              "scope": "page", "image_sha256": digest, "target_bbox": item["bbox"],
              ("table_id" if item["role"] == "table" else "figure_id"): item["id"]}
    if not isinstance(value, dict):
        return {**record, "status": "incomplete", "reason": "missing_target"}
    status = value.get("status")
    uncertain = value.get("uncertain")
    if status not in {"complete", "partial", "not_data"} or not isinstance(uncertain, list):
        return {**record, "status": "incomplete", "reason": "invalid_target_response"}
    if status == "not_data":
        return {**record, "status": "skipped", "reason": "no_data_in_target"}
    rows = _cells(value["rows"]) if isinstance(value.get("rows"), list) else []
    if len(rows) < _MIN_REVIEWED_TABLE_ROWS or len(rows[0]) < _MIN_REVIEWED_TABLE_COLUMNS:
        return {**record, "status": "incomplete", "reason": "no_rectangular_data_grid", "uncertain": uncertain}
    if item["role"] == "chart" and not any(literal_number(cell) is not None for row in rows[1:] for cell in row[1:]):
        return {**record, "status": "incomplete", "reason": "no_printed_observations", "uncertain": uncertain}
    original = item.get("cells") or item.get("visual_rows")
    comparison = "no_reference" if not original else "agrees" if original == rows else "differs"
    screened = screen_suggestion(item, {**record, "status": "candidate", "comparison": comparison, "cells": rows})
    if screened["status"] == "candidate" and (status == "partial" or uncertain):
        screened.update(status="partial", reason="uncertain_observations", uncertain=uncertain)
    return screened


def _rotate_box(box: list[int], rotation: int) -> list[int]:
    x0, y0, x1, y1 = box
    if rotation == PDF_ROTATION_QUARTER_TURN:
        return [COORDINATE_SCALE - y1, x0, COORDINATE_SCALE - y0, x1]
    if rotation == PDF_ROTATION_THREE_QUARTER_TURN:
        return [y0, COORDINATE_SCALE - x1, y1, COORDINATE_SCALE - x0]
    return box


def _retry_rotation(native: pymupdf.Page) -> int:
    """Orient a dominant sideways raster while retaining the entire physical page."""
    if native.rotation:
        return 0
    images = native.get_image_info()
    if not images:
        return 0
    image = max(images, key=lambda entry: (Rect(entry["bbox"]) & native.rect).get_area())
    if _coverage(native.rect, Rect(image["bbox"])) < _MIN_IMAGE_PAGE_COVERAGE:
        return 0
    a, b, c, d, _, _ = image["transform"]
    if b * c < 0 and abs(a) + abs(d) <= _ROTATION_MATRIX_AXIS_TOLERANCE * (abs(b) + abs(c)):
        return PDF_ROTATION_THREE_QUARTER_TURN if b > 0 else PDF_ROTATION_QUARTER_TURN
    return 0


def retry_text_page(native: pymupdf.Page, page: Page, previous: Record, reader: VLLM, *, rotation: int = 0) -> Record:
    """Reread unresolved text using a larger image of the entire physical page."""
    if rotation not in {0, PDF_ROTATION_QUARTER_TURN, PDF_ROTATION_THREE_QUARTER_TURN}:
        raise ValueError("Unsupported full-page retry rotation")
    item = _text_target(page, [])
    previous_segments = previous.get("segments", [])
    width, height = native.rect.width, native.rect.height
    prompt_item = {**item, "existing_text": [*item["existing_text"], *previous_segments]}
    target = _request_target("r1", prompt_item, width, height)
    target["previous_uncertainty"] = list(previous.get("uncertain", [])) or ["Incomplete transcription"]
    if rotation:
        for entry in target["existing_text"]:
            entry["bbox"] = _rotate_box(entry["bbox"], rotation)
        target["protected_regions"] = [_rotate_box(b, rotation) for b in target["protected_regions"]]
    zoom = min(_MAX_DETAIL_RENDER_SCALE, _DETAIL_RENDER_EDGE_PIXELS / max(width, height))
    image = native.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom).prerotate(rotation), colorspace=pymupdf.csRGB,
                              alpha=False).tobytes("png")
    digest = hashlib.sha256(image).hexdigest()
    try:
        response = usage.model_request("page", page.page_idx + 1, lambda: reader.review_page(image, [target]))
    except (OSError, RuntimeError, ValueError) as exc:
        return {**previous, "retry": {"status": "error", "error": type(exc).__name__, "image_sha256": digest}}
    value = response.get("r1")
    if rotation and isinstance(value, dict) and isinstance(value.get("segments"), list):
        for segment in value["segments"]:
            if isinstance(segment, dict) and isinstance(segment.get("bbox"), list) and len(segment["bbox"]) == BBOX_COORDINATE_COUNT and all(type(v) is int for v in segment["bbox"]):
                segment["bbox"] = _rotate_box(segment["bbox"], 360 - rotation)
    # Preserve earlier readings and keep their locators separate from local OCR.
    retry = _text_review(item, value, digest=digest, model=reader.model)
    added = [s for s in retry.get("segments", []) if not any(search_key(s["text"]) == search_key(p["text"])
             and _coverage(Rect(s["bbox"]), Rect(p["bbox"])) >= _MIN_EXISTING_TEXT_OVERLAP for p in previous_segments)]
    added = [{**s, "image_sha256": digest} for s in added]
    segments = [*previous_segments, *added]
    resolved = retry["status"] in {"candidate", "skipped"}
    return {**previous, "segments": segments, "status": "candidate" if resolved and segments else "skipped" if resolved else "partial" if segments else "incomplete",
            "uncertain": retry.get("uncertain", previous.get("uncertain", [])), "retry": retry,
            "retry_history": [*previous.get("retry_history", []), *([previous["retry"]] if "retry" in previous and not previous.get("retry_history") else []), retry]}


def review_page(native: pymupdf.Page, page: Page, items: list[Record], reader: VLLM, *, review_text: bool = False) -> tuple[Page, list[Record]]:
    """Send the full page once and attach findings only to the requested targets."""
    formulas = {b.locator: b for b in page.blocks if b.kind == "equation" and not b.text.strip() and b.bbox and b.data}
    all_items = [*items, *({"locator": locator, "role": "formula", "bbox": block.bbox} for locator, block in formulas.items())]
    if review_text:
        all_items.append(_text_target(page, items))
    if not all_items:
        return page, []
    pairs = {f"r{i}": item for i, item in enumerate(all_items, 1)}
    width, height = native.rect.width, native.rect.height
    targets = [_request_target(key, item, width, height) for key, item in pairs.items()]
    zoom = min(_MAX_PAGE_REVIEW_RENDER_SCALE, _PAGE_REVIEW_RENDER_EDGE_PIXELS / max(width, height))
    image = native.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False).tobytes("png")
    digest = hashlib.sha256(image).hexdigest()
    try:
        readings = usage.model_request("page", page.page_idx + 1, lambda: reader.review_page(image, targets))
    except (OSError, RuntimeError, ValueError) as exc:
        page.processing["vision_fallback_error"] = type(exc).__name__
        return page, [{"locator": item["locator"], "task": item["role"], "status": "error", "scope": "page",
                       "image_sha256": digest, "requires_review": True, "error": type(exc).__name__,
                       **({"page": item["page"]} if item["role"] == "text" else {})} for item in all_items]
    reviews = []
    formula_updates = {}
    for key, item in pairs.items():
        value = readings.get(key)
        if item["role"] == "text":
            review = _text_review(item, value, digest=digest, model=reader.model)
            if review["status"] in {"partial", "incomplete"}:
                review = retry_text_page(native, page, review, reader, rotation=_retry_rotation(native))
            reviews.append(review)
        elif item["role"] != "formula":
            reviews.append(_review_row(item, value, digest=digest, model=reader.model))
        elif isinstance(value, dict) and value.get("status") == "complete" and value.get("uncertain") == []:
            if text := _latex(value.get("latex")):
                formula_updates[item["locator"]] = text
    if formula_updates:
        blocks = [replace(b, text=formula_updates[b.locator]) if b.locator in formula_updates else b for b in page.blocks]
        page = replace(page, blocks=blocks, text="\n\n".join(b.text for b in blocks if b.text))
    return page, reviews
