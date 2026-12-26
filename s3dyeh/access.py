"""Source-preserving pagination and bounded citation reads."""

from __future__ import annotations

import io
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf

from . import defaults
from .book import normalize_for_search
from .pdf import ParseResult, Table
from .resources import message

_MAX_PAGE_SLICES = 200
_TARGET_PAGE_ASPECT = 1.45
_PREVIEW_WIDTH = 640
_PREVIEW_HEIGHT = 32000
_LIGHT_PIXEL_THRESHOLD = 232
_BREAK_SEARCH_RADIUS = 0.14
_BREAK_DISTANCE_PENALTY = 0.015


def _cuts(page: pymupdf.Page) -> list[float]:
    w, h = page.rect.width, page.rect.height
    if h <= 3 * w or page.rotation:
        return [0, h]
    count = min(_MAX_PAGE_SLICES, round(h / (_TARGET_PAGE_ASPECT * w)))
    zoom = min(1, _PREVIEW_WIDTH / w, _PREVIEW_HEIGHT / h)
    sample = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY)
    ink = np.frombuffer(sample.samples, np.uint8).reshape(sample.height, sample.width)
    cost = np.mean(ink < _LIGHT_PIXEL_THRESHOLD, axis=1)
    cost = np.convolve(cost, np.ones(3), mode="same")
    step = sample.height / count
    cuts = [0.0]
    for i in range(1, count):
        target = round(i * step)
        radius = max(1, int(step * _BREAK_SEARCH_RADIUS))
        best = min(
            range(target - radius, target + radius),
            key=lambda y: cost[y] + abs(target - y) * _BREAK_DISTANCE_PENALTY / radius,
        )
        cuts.append(round(best / zoom, 2))
    return [*cuts, h]


def prepare_pages(source: Path, scratch: Path, split: bool) -> tuple[Path, tuple[tuple[int, float, float], ...]]:
    if source.suffix.lower() in {".webp", ".gif", ".tif", ".tiff", ".bmp", ".jpeg2000"}:
        from PIL import Image, ImageOps, ImageSequence

        with Image.open(source) as image, pymupdf.open() as output:
            for frame in ImageSequence.Iterator(image):
                buf = io.BytesIO()
                im = ImageOps.exif_transpose(frame).convert("RGB")
                im.save(buf, "PNG")
                output.new_page(
                    width=im.width * defaults.PDF_POINTS_PER_INCH / defaults.DEFAULT_IMAGE_DPI,
                    height=im.height * defaults.PDF_POINTS_PER_INCH / defaults.DEFAULT_IMAGE_DPI,
                ).insert_image(output[-1].rect, stream=buf.getvalue())
            source = scratch / "frames.pdf"
            output.save(source)
    with pymupdf.open(source) as doc:
        if doc.needs_pass:
            raise ValueError(message("error.encrypted_document"))
        if not doc.is_pdf:
            source = scratch / "converted.pdf"
            source.write_bytes(doc.convert_to_pdf())
    if not split:
        return source, ()
    with pymupdf.open(source) as doc, pymupdf.open() as out:
        spans = []
        for page in doc:
            cuts = _cuts(page)
            for start, stop in zip(cuts, cuts[1:]):
                spans.append((page.number + 1, start, stop))
        if len(spans) == len(doc):
            return source, ()
        for n, start, stop in spans:
            original = doc[n - 1]
            if start == 0 and stop == original.rect.height:
                out.insert_pdf(doc, from_page=n - 1, to_page=n - 1)
            else:
                page = out.new_page(width=original.rect.width, height=stop - start)
                if original.get_contents():
                    page.show_pdf_page(
                        page.rect, doc, n - 1, clip=pymupdf.Rect(0, start, page.rect.width, stop), keep_proportion=False
                    )
        source = scratch / "split.pdf"
        out.save(source, garbage=3, deflate=True)
        return source, tuple(spans)


def _select(result: ParseResult, locator: str) -> tuple[int, int | None]:
    match = re.fullmatch(r"(?:doc:([0-9a-f]+)/tier:(\w+)/)?page:(\d+)(?:/block:(\d+))?", locator)
    if match:
        doc, tier, n, i = match.groups()
        if doc and (doc != result.document_id or tier != result.tier):
            raise ValueError(message("error.citation_belongs_to_another_result"))
        page = next((p for p in result.pages if p.page_idx + 1 == int(n)), None)
        if page and (not i or 1 <= int(i) <= len(page.blocks)):
            return int(n), int(i) if i else None
    else:
        for page in result.pages:
            for i, block in enumerate(page.blocks, 1):
                if block.locator == locator:
                    return page.page_idx + 1, i
    raise ValueError(message("error.location_not_available_in_this_export"))


def window(
    result: ParseResult, page: int | None, locator: str, query: str, context: int, offset: int, limit: int
) -> dict[str, Any]:
    if offset < 0 or limit < 1 or context < 0 or sum(bool(x) for x in (page is not None, locator, query)) > 1:
        raise ValueError(message("error.invalid_selection_or_continuation"))
    number, index = _select(result, locator or f"page:{page}") if locator or page is not None else (None, None)
    key = normalize_for_search(query)
    prefix = f"doc:{result.document_id}/tier:{result.tier}/" if result.document_id else ""
    items = []
    pos = 0
    for p in result.pages:
        n = p.page_idx + 1
        if number and abs(n - number) > (0 if index else context):
            continue
        for i, b in enumerate(p.blocks, 1):
            if index and abs(i - index) > context:
                continue
            if query and (not key or key not in b.normalized_text):
                continue
            length = max(1, len(b.text))
            if pos >= offset + limit:
                return {"blocks": items, "next_offset": pos}
            if pos + length > offset:
                start = max(0, offset - pos)
                end = min(length, offset + limit - pos)
                item = {
                    "citation": prefix + f"page:{n}/block:{i}",
                    "page": n,
                    "locator": b.locator,
                    "kind": b.kind,
                    "role": b.role or b.kind,
                    "bbox": b.bbox,
                    "text": b.text[start:end],
                    "start": start,
                }
                if result.page_sources:
                    item["source_page"] = result.page_sources[n - 1][0]
                items.append(item)
                if end < length:
                    return {"blocks": items, "next_offset": pos + end}
            pos += length
    return {"blocks": items, "next_offset": None}


def crop(
    result: ParseResult, source: Path, locator: str, dpi: int, *, cell: tuple[int, int] | None = None,
) -> bytes:
    from tempfile import TemporaryDirectory

    from .engine import _pdf_lock

    if not defaults.MIN_CROP_DPI <= dpi <= defaults.MAX_CROP_DPI:
        raise ValueError(message("error.invalid_dpi", minimum=defaults.MIN_CROP_DPI, maximum=defaults.MAX_CROP_DPI))
    result.verify_source(source)
    n, i = _select(result, locator)
    p = next(p for p in result.pages if p.page_idx + 1 == n)
    block = p.blocks[i - 1] if i else None
    box = block.bbox if block else (0, 0, p.width, p.height)
    if cell is not None:
        row, column = cell
        box = block.value_boxes.get(f"{row}:{column}") if isinstance(block, Table) else None
    if not box or not p.width or result.parse_mode == "native":
        raise ValueError(message("error.page_has_no_source_geometry"))
    with _pdf_lock, TemporaryDirectory() as tmp:
        path, _ = prepare_pages(source, Path(tmp), False)
        with pymupdf.open(path) as pdf:
            origin, y, _ = result.page_sources[n - 1] if result.page_sources else (n, 0, 0)
            page = pdf[origin - 1]
            clip = (pymupdf.Rect(box) + (0, y, 0, y)) & page.rect
            if (
                clip.is_empty
                or math.ceil(clip.width * dpi / defaults.PDF_POINTS_PER_INCH)
                * math.ceil(clip.height * dpi / defaults.PDF_POINTS_PER_INCH)
                > defaults.MAX_CROP_PIXELS
            ):
                raise ValueError(message("error.invalid_or_oversized_crop"))
            return page.get_pixmap(clip=clip, dpi=dpi).tobytes("png")
