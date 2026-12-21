"""Read unresolved table content in one source-page OCR request."""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from time import perf_counter

import pymupdf

from .digits import normalize_digits, numeric_literal, printed_numeric_ink
from .nuqta_cells import NuqtaCellReader, _number_key, _text_key
from .nuqta_page_reader import NuqtaRun, read_page
from .pdf import Page, Table
from .runtime import PdfRuntime

_REVIEW_TIMEOUT = 90
_MAX_TARGETS = 32


def _key(value: str) -> str:
    return _number_key(value) or _text_key(value)


def review_targets(table: Table, *, missing_only: bool = False) -> list[tuple[int, int]]:
    if not table.bbox or not table.cells:
        return []
    uncertain = {tuple(cell) for cell in table.ocr_unverified_cells}
    uncertain.update((r, c) for r, row in enumerate(table.cells) for c, value in enumerate(row) if "\ufffd" in value)
    covered = {(r + dr, c + dc) for r, c, h, w in table.cell_spans
               for dr in range(h) for dc in range(w) if dr or dc}
    return sorted((r, c) for r, c in uncertain - covered
                  if 0 <= r < len(table.cells) and 0 <= c < len(table.cells[r])
                  and (not missing_only or table.ocr_candidates.get(f"{r}:{c}", {}).get("missing_numeric_ink") and not table.cells[r][c])
                  and (table.cells[r][c].strip() or f"{r}:{c}" in table.ocr_candidates))


def needs_table_review(page: Page) -> bool:
    book = page.processing.get("arabic_book_ocr") or {}
    primary = page.processing.get("nuqta_primary") or {}
    if primary.get("mode") == "grouped_cells":
        return False
    return not (book.get("model") or book.get("model_error")) and any(review_targets(t, missing_only=primary) for t in page.tables)


def _anchors(table: Table, targets: list[tuple[int, int]]) -> dict[tuple[int, int], set[tuple[int, int]]]:
    uncertain = {tuple(cell) for cell in table.ocr_unverified_cells} | set(targets)
    known = [(r, c) for r, row in enumerate(table.cells) for c, value in enumerate(row)
             if (r, c) not in uncertain and "\ufffd" not in value and _number_key(value) is not None]
    if len(known) < 3:
        return {}
    result = {}
    for r, c in targets:
        row = sorted((p for p in known if p[0] == r), key=lambda p: abs(p[1] - c))[:1]
        col = sorted((p for p in known if p[1] == c), key=lambda p: abs(p[0] - r))[:1]
        nearest = sorted(known, key=lambda p: abs(p[0] - r) + abs(p[1] - c))
        selected = set(row + col)
        selected.update([p for p in nearest if p not in selected][:2 - len(selected)])
        result[r, c] = selected
    return result


def _response(raw: str, expected: list[str]) -> dict[str, str]:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    try:
        values = json.loads(text)
    except ValueError:
        return {}
    if not isinstance(values, list) or len(values) != len(expected) or not all(isinstance(value, str) for value in values):
        return {}
    return dict(zip(expected, (value.strip() for value in values), strict=True))


def _cell_id(table_id: str, position: tuple[int, int]) -> str:
    r, c = position
    return f"{table_id}R{r + 1}C{c + 1}"


def review_table_page(native: pymupdf.Page, page: Page, runtime: PdfRuntime, *, run: NuqtaRun | None = None) -> Page:
    """Use local grid positions and verified neighbours to match a single Nuqta reading."""
    if not runtime.nuqta_table_cells_enabled or not needs_table_review(page):
        return page
    started = perf_counter()
    plans = []
    remaining = _MAX_TARGETS
    primary = bool(page.processing.get("nuqta_primary"))
    eligible = sum(len(review_targets(table, missing_only=primary)) for table in page.tables)
    for table in sorted(page.tables, key=lambda t: (t.bbox[1], t.bbox[0]) if t.bbox else (0, 0)):
        targets = review_targets(table, missing_only=primary)
        # Prefer cells that contain independent local OCR candidates.
        targets.sort(key=lambda p: not bool(table.ocr_candidates.get(f"{p[0]}:{p[1]}", {}).get("values")))
        targets = targets[:remaining]
        anchors = _anchors(table, targets) if targets else {}
        if not anchors:
            continue
        plans.append((f"T{len(plans) + 1}", table, anchors))
        remaining -= len(targets)
    if not plans:
        return page
    bounds = pymupdf.Rect(plans[0][1].bbox)
    for _, table, _ in plans[1:]:
        bounds |= pymupdf.Rect(table.bbox)
    bounds = (bounds + (-2, -2, 2, 2)) & native.rect
    if bounds.is_empty:
        return page
    pixel_limit = 2_400_000 if primary else 1_500_000
    scale = min(4.0, math.sqrt(pixel_limit / bounds.get_area()))
    pixmap = native.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=bounds, alpha=False)
    if pixmap.width * pixmap.height > pixel_limit:
        scale *= math.sqrt(pixel_limit / (pixmap.width * pixmap.height)) * .999
        pixmap = native.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=bounds, alpha=False)
    image = pixmap.tobytes("png")
    specs = []
    expected = []
    for table_id, table, anchors in plans:
        positions = set(anchors) | set().union(*anchors.values())
        keys = [_cell_id(table_id, p) for p in sorted(positions)]
        expected.extend(keys)
        box = pymupdf.Rect(table.bbox)
        relative = [round(1000 * (box.x0 - bounds.x0) / bounds.width), round(1000 * (box.y0 - bounds.y0) / bounds.height),
                    round(1000 * (box.x1 - bounds.x0) / bounds.width), round(1000 * (box.y1 - bounds.y0) / bounds.height)]
        specs.append(f"{table_id}: box {relative}, {len(table.cells)} rows, {max(map(len, table.cells))} columns. Read {', '.join(keys)}.")
    prompt = ("Read these source tables directly from the image. The boxes are in 0-1000 image coordinates. "
              "Count physical rows from top to bottom, including headers, and columns from left to right, "
              "including merged slots. Identifiers use TnRrCc for the table number, physical row and physical column (one-based). "
              "Transcribe only the cells listed, preserving all printed digits, signs, decimals and text. "
              "Do not infer values. Return only one JSON array of transcription strings in exactly the order of the listed "
              "identifiers. Use an empty string for unreadable cells and never omit an entry.\n" + "\n".join(specs))
    max_tokens = min(2048, 64 + 20 * len(expected))
    reading_status = None
    if primary:
        reading = read_page(image, runtime, max_tokens, run=run, prompt=prompt,
                            validator=lambda text: bool(_response(text, expected)))
        raw = reading.text if reading.complete else ""
        calls, available, reading_status = reading.calls, not (run and run.blocked_reason), reading.reason
    else:
        reader = NuqtaCellReader(replace(runtime, arabic_book_timeout=min(runtime.arabic_book_timeout, _REVIEW_TIMEOUT)))
        raw = reader._read(image, prompt, max_tokens)
        calls, available = reader.calls, reader.available
    readings = _response(raw, expected)
    replacements = {}
    confirmed = proposed = 0
    for table_id, table, anchors in plans:
        matched = {p for p in set().union(*anchors.values())
                   if (v := readings.get(_cell_id(table_id, p))) and _key(v) == _key(table.cells[p[0]][p[1]])}
        cells = [row.copy() for row in table.cells]
        paths = [path.copy() for path in table.column_header_paths]
        values = dict(table.value_boxes)
        notes = dict(table.number_notes)
        unresolved = {tuple(cell) for cell in table.ocr_unverified_cells}
        checks = list(table.ocr_cross_checks)
        for (r, c), required in anchors.items():
            value = readings.get(_cell_id(table_id, (r, c)), "")
            if not value or len(required) < 2 or not required <= matched:
                continue
            old = cells[r][c]
            candidate = table.ocr_candidates.get(f"{r}:{c}", {})
            alternatives = [old, *candidate.get("values", [])]
            numeric = bool(candidate.get("missing_numeric_ink")) or any(_number_key(v) is not None for v in alternatives) or sum(
                _number_key(row[c]) is not None for row in table.cells[table.header_row_count:] if c < len(row)
            ) >= 2
            if numeric:
                if primary:
                    from .nuqta_primary import _numeric_note

                    if annotated := _numeric_note(value):
                        value, notes[f"{r}:{c}"] = annotated
                if _number_key(value) is None or not (candidate.get("bbox") or values.get(f"{r}:{c}")):
                    continue
                value = numeric_literal(printed_numeric_ink(normalize_digits(value)))
            corroborated = any(_key(v) == _key(value) for v in alternatives if v and "\ufffd" not in v)
            if corroborated:
                unresolved.discard((r, c))
                confirmed += 1
            else:
                unresolved.add((r, c))
                proposed += 1
            cells[r][c] = value
            if r >= table.header_row_count and numeric and candidate.get("bbox"):
                values[f"{r}:{c}"] = candidate["bbox"]
            elif r < table.header_row_count:
                span_width = next((w for rr, cc, _, w in table.cell_spans if (rr, cc) == (r, c)), 1)
                for column in range(c, min(c + span_width, len(paths))):
                    if old and old in paths[column]:
                        paths[column][paths[column].index(old)] = value
            checks.append({"row": r, "column": c, "original": old, "value": value,
                           "status": "nuqta_page_candidate" if corroborated else "nuqta_page_unverified"})
        if len(checks) > len(table.ocr_cross_checks):
            replacements[table.locator] = replace(table, cells=cells, column_header_paths=paths, value_boxes=values, number_notes=notes,
                                                  ocr_unverified_cells=[list(p) for p in sorted(unresolved)],
                                                  ocr_cross_checks=checks, requires_review=table.requires_review or bool(unresolved),
                                                  text="\n".join(" | ".join(row) for row in cells))
    blocks = [replacements.get(block.locator, block) for block in page.blocks]
    processing = {**page.processing, "nuqta_table_ocr": {"calls": calls, "confirmed_cells": confirmed,
                  "proposed_cells": proposed, "requested_cells": _MAX_TARGETS - remaining, "eligible_cells": eligible,
                  "available": bool(available), "elapsed_seconds": round(perf_counter() - started, 2),
                  "input_pixels": pixmap.width * pixmap.height,
                  "mode": "missing_numeric_cells" if primary else "source_page", **({"reading_status": reading_status} if reading_status else {})},
                  "ocr_calls": {**page.processing.get("ocr_calls", {}), "nuqta_table_page": calls}}
    return replace(page, blocks=blocks, text="\n\n".join(block.text for block in blocks if block.text), processing=processing)
