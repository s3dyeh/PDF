"""OCR batches containing source cell crops whose positions come from local geometry."""

from __future__ import annotations

import io
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from .digits import normalize_digits
from .historical_digits import glyph_components
from .nuqta_cells import _number_key
from .nuqta_page_reader import NuqtaRun, read_page
from .runtime import PdfRuntime
from .scanned_tables import _bands, _strokes

if TYPE_CHECKING:
    from .nuqta_primary import Grid


_PIXEL_LIMIT = 2_400_000
_ROW_WIDTH = 1760
_TOKEN_BUDGET = 3400
_ROW_GAP = 4
_LABEL_WIDTH = 60
_PADDING = 4


@dataclass
class SourceRow:
    key: str
    table: int | None
    row: int | None
    columns: tuple[int, ...]
    bounds: pymupdf.Rect
    crops: list[Image.Image]
    numeric: tuple[bool, ...] = ()


@dataclass
class BatchResult:
    rows: list[SourceRow]
    values: dict[str, list[str]]
    calls: int
    pixels: int
    cache_hits: int
    reason: str
    batches: list[dict]
    numeric_checks: list[dict]


def _crop(image: Image.Image, bounds: pymupdf.Rect, scale: float, origin: tuple[int, int]) -> Image.Image:
    x0, y0 = origin
    box = (max(0, math.floor(bounds.x0 * scale) - x0), max(0, math.floor(bounds.y0 * scale) - y0),
           min(image.width, math.ceil(bounds.x1 * scale) - x0), min(image.height, math.ceil(bounds.y1 * scale) - y0))
    return image.crop(box)


def source_rows(page: pymupdf.Page, grids: list[Grid | None], unresolved: list[pymupdf.Rect],
                table_bounds: list[pymupdf.Rect] | None = None) -> list[SourceRow]:
    """Render the source once, crop each occupied owner cell, and keep other text in physical order."""
    scale = min(4.0, 2200 / max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    origin = (pix.x, pix.y)
    rows: list[SourceRow] = []
    for table_index, grid in enumerate(grids):
        if grid is None:
            continue
        spans = {(r, c): (h, w) for r, c, h, w in grid.spans}
        covered = {(r + dr, c + dc) for (r, c), (h, w) in spans.items()
                   for dr in range(h) for dc in range(w) if dr or dc}
        for r in range(grid.shape[0]):
            columns, crops = [], []
            width = _LABEL_WIDTH
            row_bounds = pymupdf.Rect(grid.x[0], grid.y[r], grid.x[-1], grid.y[r + 1])
            for c in range(grid.shape[1]):
                if (r, c) in covered:
                    continue
                h, w = spans.get((r, c), (1, 1))
                ink = pymupdf.Rect()
                for rr in range(r, r + h):
                    for cc in range(c, c + w):
                        if bounds := grid.ink.get((rr, cc)):
                            ink |= pymupdf.Rect(bounds)
                if ink.is_empty:
                    continue
                cell = pymupdf.Rect(grid.x[c], grid.y[r], grid.x[c + w], grid.y[r + h])
                # Restore a narrow halo around the independently located ink, including faint glyph edges.
                crop = _crop(image, (ink + (-.7, -.7, .7, .7)) & cell, scale, origin)
                if crop.width and crop.height:
                    if crops and width + crop.width + 2 * _PADDING > _ROW_WIDTH:
                        rows.append(SourceRow("", table_index, r, tuple(columns), row_bounds, crops,
                                              tuple(c in grid.numeric and r not in grid.label_rows for c in columns)))
                        columns, crops, width = [], [], _LABEL_WIDTH
                    columns.append(c)
                    crops.append(crop)
                    width += crop.width + 2 * _PADDING
            if crops:
                rows.append(SourceRow("", table_index, r, tuple(columns), row_bounds, crops,
                                      tuple(c in grid.numeric and r not in grid.label_rows for c in columns)))

    # Remove table rectangles from the non-table reading. The whitespace bands retain captions,
    # units, group labels outside the physical numeric grid, and prose between the tables.
    masked = image.copy()
    draw = ImageDraw.Draw(masked)
    cuts = {0, image.height}
    excluded = []
    for i, grid in enumerate(grids):
        if grid is not None:
            bounds = table_bounds[i] if table_bounds else grid.bounds
            excluded.append(pymupdf.Rect(min(bounds.x0, grid.bounds.x0), grid.bounds.y0,
                                         max(bounds.x1, grid.bounds.x1), grid.bounds.y1))
    for box in unresolved:
        crop = _crop(image, box & page.rect, scale, origin)
        if crop.width and crop.height:
            rows.append(SourceRow("", None, None, (), box, [crop]))
        excluded.append(box)
    for bounds in excluded:
        box = (bounds + (-.8, -.8, .8, .8)) & page.rect
        x0, y0 = max(0, math.floor(box.x0 * scale) - pix.x), max(0, math.floor(box.y0 * scale) - pix.y)
        x1, y1 = min(image.width, math.ceil(box.x1 * scale) - pix.x), min(image.height, math.ceil(box.y1 * scale) - pix.y)
        if x0 < x1 and y0 < y1:
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill="white")
            cuts.update((y0, y1))
    gray = np.asarray(masked.convert("L"))
    ink = gray < 185
    rules = _strokes(ink, max(18, round(13 * scale)), vertical=True) | _strokes(ink, max(35, round(38 * scale)), vertical=False)
    pixels = np.asarray(masked).copy()
    pixels[rules] = 255
    masked = Image.fromarray(pixels)
    gray = np.asarray(masked.convert("L"))
    sorted_cuts = sorted(cuts)
    for top, bottom in zip(sorted_cuts, sorted_cuts[1:]):
        active = gray[top:bottom] < 205
        for a, b in _bands(active.sum(axis=1) >= max(3, round(scale)), gap=max(3, round(3 * scale)), minimum=3):
            ys, xs = np.where(active[a:b])
            if len(xs) < 20:
                continue
            x0, x1 = max(0, int(xs.min()) - 5), min(image.width, int(xs.max()) + 6)
            y0, y1 = max(top, top + a + int(ys.min()) - 5), min(bottom, top + a + int(ys.max()) + 6)
            if x1 - x0 < 6 or y1 - y0 < 6:
                continue
            bounds = pymupdf.Rect((x0 + pix.x) / scale, (y0 + pix.y) / scale,
                                   (x1 + pix.x) / scale, (y1 + pix.y) / scale)
            rows.append(SourceRow("", None, None, (), bounds, [masked.crop((x0, y0, x1, y1))]))

    rows.sort(key=lambda row: (row.bounds.y0, row.bounds.x0))
    for index, row in enumerate(rows, 1):
        row.key = f"R{index:03d}"
    return rows


def _row_image(row: SourceRow) -> Image.Image:
    # Synthetic row identifiers are outside source boxes. The model transcribes box contents alone.
    widths = [max(22, crop.width + 2 * _PADDING) for crop in row.crops]
    height = max(28, max(crop.height for crop in row.crops) + 2 * _PADDING)
    width = _LABEL_WIDTH + sum(widths) + 2
    image = Image.new("RGB", (width, height + 2), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    draw.text((5, max(3, (height - 18) // 2)), row.key, font=font, fill="black")
    x = _LABEL_WIDTH
    for crop, cell_width in zip(row.crops, widths, strict=True):
        draw.rectangle((x, 0, x + cell_width - 1, height), outline="#909090", width=1)
        image.paste(crop, (x + (cell_width - crop.width) // 2, (height - crop.height) // 2))
        x += cell_width
    factor = min(1., _ROW_WIDTH / image.width, math.sqrt(_PIXEL_LIMIT / (image.width * image.height)))
    if factor < 1:
        image = image.resize((max(1, int(image.width * factor)), max(1, int(image.height * factor))), Image.Resampling.LANCZOS)
    return image


def _token_estimate(row: SourceRow) -> int:
    return 8 + sum(4 + min(420, max(3, crop.width // 14) * max(1, crop.height // 40)) for crop in row.crops)


def _batches(rows: list[SourceRow]) -> list[list[tuple[SourceRow, Image.Image]]]:
    rendered = [(row, _row_image(row)) for row in rows]
    if not rendered:
        return []
    # Slightly compact a whole-page sheet to avoid another expensive multimodal prefill.
    full_width = max(image.width for _, image in rendered)
    full_height = sum(image.height for _, image in rendered) + _ROW_GAP * (len(rendered) - 1)
    factor = min(1., math.sqrt(_PIXEL_LIMIT / (full_width * full_height)) * .995)
    if factor >= .86 and sum(_token_estimate(row) for row in rows) <= _TOKEN_BUDGET:
        if factor < 1:
            rendered = [(row, image.resize((max(1, int(image.width * factor)), max(1, int(image.height * factor))),
                                           Image.Resampling.LANCZOS)) for row, image in rendered]
        if max(image.width for _, image in rendered) * (sum(image.height for _, image in rendered) + _ROW_GAP * (len(rendered) - 1)) <= _PIXEL_LIMIT:
            return [rendered]

    batches: list[list[tuple[SourceRow, Image.Image]]] = []
    current: list[tuple[SourceRow, Image.Image]] = []
    width = height = tokens = 0
    for row, image in rendered:
        estimate = _token_estimate(row)
        next_width = max(width, image.width)
        next_height = height + image.height + (_ROW_GAP if current else 0)
        if current and (next_width * next_height > _PIXEL_LIMIT or tokens + estimate > _TOKEN_BUDGET):
            batches.append(current)
            current, width, height, tokens = [], 0, 0, 0
        height += image.height + (_ROW_GAP if current else 0)
        width = max(width, image.width)
        tokens += estimate
        current.append((row, image))
    if current:
        batches.append(current)
    return batches


def _sheet(batch: list[tuple[SourceRow, Image.Image]]) -> tuple[bytes, int]:
    width = max(image.width for _, image in batch)
    height = sum(image.height for _, image in batch) + _ROW_GAP * (len(batch) - 1)
    sheet = Image.new("RGB", (width, height), "white")
    y = 0
    for _, image in batch:
        sheet.paste(image, (0, y))
        y += image.height + _ROW_GAP
    output = io.BytesIO()
    sheet.save(output, format="PNG")
    return output.getvalue(), width * height


def response_rows(raw: str, rows: list[SourceRow]) -> dict[str, list[str]]:
    """Read only complete, uniquely identified arrays with the exact number of source boxes."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    expected = {row.key: len(row.crops) for row in rows}
    if not text.startswith("{"):
        return {}
    decoder = json.JSONDecoder()
    found: dict[str, list[str]] = {}
    seen: set[str] = set()
    duplicates: set[str] = set()
    cursor = 1
    while cursor < len(text):
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        try:
            key, cursor = decoder.raw_decode(text, cursor)
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            if cursor >= len(text) or text[cursor] != ":":
                break
            cursor += 1
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            value, cursor = decoder.raw_decode(text, cursor)
        except ValueError:
            break
        if isinstance(key, str) and key in expected:
            if key in seen:
                duplicates.add(key)
            elif isinstance(value, list) and len(value) == expected[key] and all(isinstance(v, str) for v in value):
                found[key] = [v.strip() for v in value]
            seen.add(key)
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text) or text[cursor] != ",":
            break
        cursor += 1
    return {key: values for key, values in found.items() if key not in duplicates}


def _suspect_number(crop: Image.Image, value: str) -> bool:
    """Use ink component counts to spot possible lost digits, without recognizing them locally."""
    text = normalize_digits(value).strip()
    if not text:
        return crop.height >= 12 and crop.width >= 6
    if re.fullmatch(r"[.\s–−-]+", text):
        return False
    from .nuqta_primary import _numeric_note

    annotated = _numeric_note(text)
    if annotated:
        text = annotated[0]
    if _number_key(text) is None:
        return True
    if crop.width * crop.height > 18000:
        return False
    gray = np.asarray(crop.convert("L"))
    symbols = len(re.sub(r"\s", "", text))
    counts = []
    for threshold in (170, 190):
        components = glyph_components(gray, threshold)
        if not components:
            return False
        largest = max(component[4] for component in components)
        counts.append(sum(component[4] >= max(3, .05 * largest) for component in components))
    return min(counts) >= symbols + 2


def read_grouped(rows: list[SourceRow], runtime: PdfRuntime, run: NuqtaRun,
                 on_text: Callable[[int], None] | None = None) -> BatchResult:
    """Read each grouped sheet once; retry only rows missing from a malformed or incomplete response."""
    values: dict[str, list[str]] = {}
    calls = pixels = cache_hits = characters = 0
    details = []
    numeric_checks = []
    retry_cells: dict[str, tuple[SourceRow, list[int]]] = {}
    retried: set[str] = set()
    reason = "stop"
    for attempt in range(2):
        pending = [row for row in rows if row.key not in values]
        if attempt:
            for row in rows:
                if row.key not in values:
                    continue
                indices = [i for i, numeric in enumerate(row.numeric) if numeric and _suspect_number(row.crops[i], values[row.key][i])]
                if indices:
                    key = row.key + "V"
                    retry_cells[key] = (row, indices)
                    pending.append(SourceRow(key, row.table, row.row, tuple(row.columns[i] for i in indices), row.bounds,
                                             [row.crops[i] for i in indices], tuple(True for _ in indices)))
        if not pending or attempt and run.blocked_reason and not runtime.arabic_book_cache_dir:
            break
        for batch in _batches(pending):
            selected = [row for row, _ in batch]
            image, size = _sheet(batch)
            schema = {"type": "object", "properties": {
                row.key: {"type": "array", "items": {"type": "string"}, "minItems": len(row.crops), "maxItems": len(row.crops)}
                for row in selected}, "required": [row.key for row in selected], "additionalProperties": False}
            counts = ", ".join(f"{row.key}={len(row.crops)}" for row in selected)
            prompt = ("Transcribe each boxed fragment exactly as printed. Each row starts with a label R001, R002, etc. "
                      "For each label output a JSON array containing one string for every box, in physical LEFT TO RIGHT order. "
                      "Read Arabic normally inside each box; preserve every digit, decimal mark, sign, footnote and line break. "
                      "Copy all digits of long numbers. Use an empty string for unreadable ink; never infer missing values. "
                      "Output only a JSON object with the row labels as keys. Box counts: " + counts + ".")
            if attempt:
                prompt += " Check every box before advancing to the next row."
            max_tokens = min(3584, max(256, 64 + sum(_token_estimate(row) for row in selected)))
            def validator(raw: str) -> bool:
                return len(response_rows(raw, selected)) == len(selected)

            reading = read_page(image, runtime, max_tokens,
                                (lambda n: on_text(characters + n)) if on_text else None, run,
                                prompt=prompt, validator=validator, response_schema=schema)
            decoded = response_rows(reading.text, selected)
            for key, result in decoded.items():
                if key not in retry_cells:
                    values[key] = result
                    continue
                original, indices = retry_cells[key]
                retried.add(key)
                for index, new in zip(indices, result, strict=True):
                    previous = values[original.key][index]
                    if not _suspect_number(original.crops[index], new) and new:
                        values[original.key][index] = new
                        status = "grouped_numeric_reread"
                    else:
                        status = "grouped_numeric_uncertain"
                    numeric_checks.append({"table": original.table, "row": original.row, "column": original.columns[index],
                                           "original": previous, "value": values[original.key][index], "status": status})
            calls += reading.calls
            pixels += size if reading.calls else 0
            cache_hits += int(reading.cache_hit)
            characters += len(reading.text)
            reason = reading.reason
            details.append({"attempt": attempt + 1, "rows": len(selected), "boxes": sum(len(row.crops) for row in selected),
                            "read_rows": len(decoded), "pixels": size, "max_tokens": max_tokens, "calls": reading.calls,
                            "cache_hit": reading.cache_hit, "reading_status": reading.reason})
    for key, (row, indices) in retry_cells.items():
        if key not in retried:
            for index in indices:
                numeric_checks.append({"table": row.table, "row": row.row, "column": row.columns[index],
                                       "original": values[row.key][index], "status": "grouped_numeric_uncertain"})
    if len(values) != len(rows) and reason == "stop":
        reason = "incomplete_rows"
    return BatchResult(rows, values, calls, pixels, cache_hits, reason, details, numeric_checks)
