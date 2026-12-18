"""Whole-page recovery for statistical infographics with incomplete native structure."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import replace
from difflib import SequenceMatcher
from typing import Any

import pymupdf

from . import usage
from .book import search_key
from .pdf import Block, Image, Page, Table
from .positioned_visual import PositionedVisual
from .statistical_checks import literal_number

Record = dict[str, Any]
Rect = pymupdf.Rect
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_NUMBER = re.compile(r"(?<!\d)[+-]?\s*\d+(?:,\d{3})*(?:\.\d+)?(?!\d)")


def _numeric(text: str):
    value = text.strip().lstrip("▲▼▬↑↓ ").strip().replace("- ", "-").replace("+ ", "+")
    return literal_number(value.strip("()"))


def visual_review_reason(native: pymupdf.Page, page: Page, visual: PositionedVisual) -> Record | None:
    """Identify graphic-heavy pages with printed observations outside reliable grids."""
    if page.status == "blank" or len(native.get_cdrawings()) < 25 or not 8 <= len(visual.spans) <= 180:
        return None
    grids = [Rect(t.bbox) for t in page.tables if t.bbox and t.cells and not t.requires_review
             and len(t.cells) > t.header_row_count and len(t.cells[0]) >= 2
             and sum(not value.strip() for row in t.cells for value in row) * 2 < sum(map(len, t.cells))]
    observations = [s for s in visual.spans if _numeric(s.text) is not None and not _YEAR.fullmatch(s.text)
                    and 0.12 * native.rect.height < s.y < 0.95 * native.rect.height]
    unbound = [s for s in observations if not any(b.contains(pymupdf.Point(s.x, s.y)) for b in grids)]
    if len(unbound) >= 2:
        return {"required": True, "reason": "unbound_graphical_observations", "native_numeric_spans": len(observations),
                "outside_reliable_tables": len(unbound)}
    return None


def _panel_valid(panel: Record) -> bool:
    box, headers, rows = panel.get("bbox"), panel.get("headers"), panel.get("rows")
    return (panel.get("kind") in {"cards", "table", "chart"} and isinstance(panel.get("title"), str)
            and bool(panel["title"].strip()) and isinstance(box, list) and len(box) == 4
            and all(type(v) is int and 0 <= v <= 1000 for v in box) and box[0] < box[2] and box[1] < box[3]
            and isinstance(headers, list) and len(headers) >= 2 and all(isinstance(v, str) and v.strip() for v in headers)
            and isinstance(rows, list) and bool(rows) and all(isinstance(row, list) and len(row) == len(headers)
                and all(isinstance(v, str) for v in row) for row in rows))


def _box(panel: Record, page: Rect) -> Rect:
    return Rect([v * edge / 1000 for v, edge in zip(panel["bbox"], (page.width, page.height) * 2, strict=True)])


def _tokens(text: str) -> set[str]:
    # Normalize Arabic letter variants and the common inverted lam-alef sequence
    # from subset fonts before testing independent local labels.
    text = search_key(text).translate(str.maketrans("أإآىة", "ااايه"))
    text = text.replace("اال", "الا")
    return {re.sub(r"^ال(?=[ء-ي]{3})", "", w) for w in re.findall(r"[^\W\d_]+", text) if len(w) > 2}


def _label_matches(expected: set[str], words: set[str]) -> bool:
    return bool(expected) and sum(any(a == b or min(len(a), len(b)) >= 4 and SequenceMatcher(None, a, b).ratio() >= 0.80
                                      for b in words) for a in expected) >= max(1, (len(expected) * 2 + 2) // 3)


def _verified_cards(panel: Record, local) -> bool:
    """Associate card labels and comparison values with their own positioned primary value."""
    if panel["headers"][:5] != ["المؤشر", "القيمة", "الوحدة", "الفترة", "المقارنة"]:
        return False
    anchors = []
    for label, value, *_ in panel["rows"]:
        number = _numeric(value)
        matches = [s for s in local if (_numeric(s.text) == number if number is not None else _label_matches(_tokens(value), _tokens(s.text)))]
        if len(matches) != 1:
            return False
        anchors.append(matches[0])
    if len({tuple(s.box) for s in anchors}) != len(anchors):
        return False
    for i, (label, value, unit, period, comparison) in enumerate(panel["rows"]):
        anchor = anchors[i]
        # Values in side-by-side cards share baselines; values in stacked cards
        # share x. Assign the text by its nearest primary value on both axes.
        members = [s for s in local if min(range(len(anchors)), key=lambda j: (1.5 * (s.x - anchors[j].x)) ** 2 + (s.y - anchors[j].y) ** 2) == i]
        joined = " ".join(s.text for s in members)
        if not _label_matches(_tokens(label), _tokens(joined)):
            return False
        if unit == "%" and "%" not in joined and "٪" not in joined:
            return False
        if unit and unit != "%" and not _label_matches(_tokens(unit), _tokens(joined)):
            return False
        numbers = {_numeric(v) for v in _NUMBER.findall(joined)}
        expected = {_numeric(v) for v in _NUMBER.findall(period + " " + comparison)}
        if not expected <= numbers:
            return False
    return True


def verified_native_grid(native: pymupdf.Page, panel: Record, spans) -> bool:
    """Only release regular rows independently matched to positioned native labels and values."""
    box = _box(panel, native.rect) + (-8, -8, 8, 8)
    local = [s for s in spans if box.contains(pymupdf.Point(s.x, s.y))]
    if panel["kind"] == "cards":
        return _verified_cards(panel, local)
    previous_y = -1.0
    for row in panel["rows"]:
        numbers = [_numeric(cell) for cell in row if _numeric(cell) is not None]
        labels = _tokens(" ".join(cell for cell in row if _numeric(cell) is None))
        if not numbers or not labels:
            return False
        candidates = [s for s in local if _numeric(s.text) == numbers[0] and s.y > previous_y]
        matches = []
        for anchor in candidates:
            band = [s for s in local if abs(s.y - anchor.y) <= max(12, anchor.size)]
            values = [_numeric(s.text) for s in band]
            words = _tokens(" ".join(s.text for s in band))
            if all(values.count(v) >= numbers.count(v) for v in set(numbers)) and len(labels & words) >= max(1, (len(labels) + 1) // 2):
                matches.append(anchor)
        if len(matches) != 1:
            return False
        previous_y = matches[0].y
    return True


def _verified_existing_table(native: pymupdf.Page, page: Page, panel: Record) -> bool:
    if panel["kind"] != "table":
        return False
    box = _box(panel, native.rect)
    expected = panel["rows"]
    for table in page.tables:
        if not table.bbox or table.requires_review or (Rect(table.bbox) & box).get_area() < 0.75 * Rect(table.bbox).get_area():
            continue
        raw = table.cells[table.header_row_count:]
        if len(raw) != len(expected):
            continue
        for rows in (raw, [r[::-1] for r in raw]):
            if all(len(a) == len(b) and all((_numeric(x) == _numeric(y)) if _numeric(x) is not None or _numeric(y) is not None
                                           else search_key(x) == search_key(y) for x, y in zip(a, b, strict=True))
                   for a, b in zip(rows, expected, strict=True)):
                return True
    return False


def _native_panel_values(native: pymupdf.Page, panel: Record, spans) -> bool:
    """Independently confirm the printed observations, even when axis labels are outlines."""
    box = _box(panel, native.rect) + (-8, -8, 8, 8)
    available = Counter(_numeric(s.text) for s in spans if box.contains(pymupdf.Point(s.x, s.y)) and _numeric(s.text) is not None)
    expected = Counter(_numeric(cell) for row in panel["rows"] for header, cell in zip(panel["headers"], row, strict=True)
                       if header not in {"الترتيب", "Rank", "السنة", "الفترة"} and _numeric(cell) is not None)
    return bool(expected) and expected <= available


def _same_panel(a: Record, b: Record, page: Rect) -> bool:
    if b.get("kind") != a["kind"] or len(a["headers"]) != len(b["headers"]) or len(a["rows"]) != len(b["rows"]):
        return False
    first, second = _box(a, page), _box(b, page)
    if (first & second).get_area() < 0.75 * min(first.get_area(), second.get_area()):
        return False
    def key(row):
        return tuple(str(number) if (number := _numeric(value)) is not None else search_key(value) for value in row)
    return Counter(map(key, a["rows"])) == Counter(map(key, b["rows"]))


def request_visual_page(native: pymupdf.Page, page: Page, reader) -> Record:
    """Call the configured consumer's reader once with the complete page, retaining the response."""
    zoom = min(2.5, 2600 / max(native.rect.width, native.rect.height))
    image = native.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False).tobytes("png")
    record = {"locator": f"page:{page.page_idx + 1}:visual-page-review", "task": "visual_page", "page": page.page_idx + 1,
              "scope": "page", "model": reader.model, "image_sha256": hashlib.sha256(image).hexdigest(), "requires_review": True}
    cover = native.parent[0].get_text() if native.parent else ""
    years = set(re.findall(r"(?:بيانات\s*((?:19|20)\d{2})|((?:19|20)\d{2})\s*بيانات)", cover))
    if len(years) == 1:
        record["reference_year"] = int(next(v for v in next(iter(years)) if v))
    try:
        response = usage.visual_request("page", page.page_idx + 1, lambda: reader.review_visual_page(image))
    except (OSError, RuntimeError, ValueError) as exc:
        return {**record, "status": "incomplete", "reason": "request_failed", "error": type(exc).__name__}
    panels = response.get("panels", []) if isinstance(response, dict) else []
    if not isinstance(panels, list) or not panels or not all(isinstance(p, dict) and _panel_valid(p) for p in panels):
        return {**record, "status": "incomplete", "reason": "invalid_panel_grid", "result": response}
    return {**record, "status": "partial" if response.get("uncertain") else "candidate", "result": response}


def confirm_visual_panels(native: pymupdf.Page, page: Page, record: Record, reader) -> Record:
    """Retry only a page with native numbers but unresolved graphical labels or units."""
    if record.get("status") != "candidate":
        return record
    panels = record["result"]["panels"]
    spans = PositionedVisual(native).spans
    pending = [i for i, panel in enumerate(panels) if panel["kind"] in {"chart", "cards"}
               and not verified_native_grid(native, panel, spans) and _native_panel_values(native, panel, spans)]
    if not pending:
        return record
    confirmation = request_visual_page(native, page, reader)
    accepted = []
    if confirmation["status"] == "candidate":
        for i in pending:
            if sum(_same_panel(panels[i], candidate, native.rect) for candidate in confirmation["result"]["panels"]) == 1:
                accepted.append(i)
    return {**record, "panel_confirmation": confirmation, "confirmed_panels": accepted}


def _grid(panel: Record, page_headings: list[str], reference_year: int | None = None) -> tuple[list[list[str]], list[list[str]]]:
    headers = panel["headers"].copy()
    rows = [row.copy() for row in panel["rows"]]
    paths = [[h] for h in headers]
    periods = set(_YEAR.findall(panel["title"] + " " + " ".join(page_headings)))
    if not periods and reference_year:
        periods.add(str(reference_year))
    for c, header in enumerate(headers):
        if header in {"الفترة", "السنة", "Period", "Year"}:
            for row in rows:
                if re.fullmatch(r"(?:عام\s*)?(?:19|20)\d{2}\s*م?", row[c]):
                    row[c] = _YEAR.search(row[c])[0]
                elif panel["kind"] == "cards" and len(periods) == 1 and not _YEAR.search(row[c]):
                    period = next(iter(periods))
                    row[c] = f"{period} ({row[c]})" if row[c] else period
        if "نسبة التغير" in header and "%" not in header:
            headers[c] += " (%)"
            paths[c] = [headers[c]]
        if c and header not in {"الفترة", "السنة", "الترتيب", "Rank"} and len(periods) == 1 and panel["kind"] != "cards" and not _YEAR.findall(header):
            if all(_numeric(row[c]) is not None for row in rows):
                paths[c] = [next(iter(periods)), headers[c]]
        for row in rows:
            if _numeric(row[c]) is not None and (row[c][:1] in "▲▼▬↑↓" or re.match(r"^[+-]\s+\d", row[c])):
                row[c] = row[c].lstrip("▲▼▬↑↓ ").strip().replace("- ", "-").replace("+ ", "+")
            if panel["kind"] == "chart" and "عدد" in header and re.fullmatch(r"\([\d,]+\)", row[c]):
                row[c] = row[c][1:-1]
    return [headers, *rows], paths


def apply_visual_page(native: pymupdf.Page, page: Page, record: Record, *, approved: set[int] | None = None) -> tuple[Page, list[Record]]:
    """Show the reconstructed panels and keep original extraction plus complete visual provenance.

    Unverified model panels remain visible for review and are withheld from numeric indexing.
    A partial response cannot replace native data. Explicit approval is supplied by an
    independent page reviewer, never taken from the model response.
    """
    result = record.get("result", {})
    panels = result.get("panels", [])
    if record.get("status") != "candidate" or result.get("uncertain") or not panels or not all(_panel_valid(p) for p in panels):
        return page, [record]
    if approved is None:
        spans = PositionedVisual(native).spans
        approved = {i for i, panel in enumerate(panels) if verified_native_grid(native, panel, spans) or _verified_existing_table(native, page, panel)}
        approved.update(record.get("confirmed_panels", []))
        method = "positioned_native_row_verification"
    else:
        method = "independent_full_page_visual_reading"
    number = page.page_idx + 1
    prefix = f"page:{number}:visual-panel"
    headings = [s for s in result.get("headings", []) if isinstance(s, str) and s.strip()]
    blocks = [Block(number, f"{prefix}:heading:{i}", None, text, role="paragraph_title") for i, text in enumerate(headings, 1)]
    records = [{**record, "status": "verified" if len(approved) == len(panels) else "candidate", "approved_panels": sorted(approved),
                "original_blocks": [b.to_dict() for b in page.blocks], "original_text": page.text}]
    for i, panel in enumerate(panels):
        locator = f"{prefix}:{i + 1}"
        cells, paths = _grid(panel, headings, record.get("reference_year"))
        box = tuple(_box(panel, native.rect))
        blocks.append(Block(number, locator + ":title", None, panel["title"], role="caption"))
        blocks.append(Table(number, locator, box, "\n".join(" | ".join(row) for row in cells), cells, 1, paths,
                            f"page-{number:04d}-panel-{i+1:03d}.csv", requires_review=i not in approved))
        for j, note in enumerate(panel.get("notes", [])):
            if note.strip():
                blocks.append(Block(number, f"{locator}:note:{j}", None, note, role="footnote"))
        if i in approved:
            kind = "card" if panel["kind"] == "cards" else panel["kind"]
            panel_method = "repeated_full_page_review_with_native_values" if i in record.get("confirmed_panels", []) else method
            records.append({"locator": locator, "task": kind, "status": "verified", "model": record.get("model"),
                            "page": number, "scope": "page", "image_sha256": record.get("image_sha256"),
                            "verified_grid": {"locator": locator, "source_kind": kind, "method": panel_method, "cells": cells}})
    printed = page.printed_page
    for i, text in enumerate(result.get("text", [])):
        if text.strip().isdigit() and len(text.strip()) <= 3:
            printed = int(text.strip())
        elif text.strip():
            blocks.append(Block(number, f"{prefix}:text:{i}", None, text))
    # A single compressed source view preserves the visual context of the whole page.
    pix = native.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), colorspace=pymupdf.csRGB, alpha=False)
    blocks.append(Image(number, f"{prefix}:source", tuple(native.rect), "", f"page-{number:04d}-visual-source.jpg",
                        pix.width, pix.height, pix.tobytes("jpeg", jpg_quality=83), role="page_preview"))
    plan = {**page.processing, "visual_page_review": {**page.processing.get("visual_page_review", {}),
            "required": len(approved) != len(panels), "status": records[0]["status"], "panels": len(panels), "verified_panels": len(approved)}}
    return replace(page, blocks=blocks, text="\n\n".join(b.text for b in blocks if b.text), printed_page=printed, processing=plan), records
