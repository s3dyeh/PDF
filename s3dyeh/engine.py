"""The PDF engine. Page references always refer to physical pages in the input."""

from __future__ import annotations

import asyncio
import hashlib
import re
from contextvars import ContextVar
from dataclasses import replace
from os import fstat
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from threading import RLock
from time import perf_counter
from typing import TYPE_CHECKING, Any, BinaryIO, Callable, Iterable, Iterator, Literal, Mapping

import pymupdf

from . import defaults, routing, usage
from .arabic_copy import _repair
from .book import mark_running_text, native_styles, search_key
from .charts import detect_plots, plot_regions
from .currencies import MENTION
from .documents import FORMATS, read_document
from .extract import _comparison_context, _display_box, _ordered, extract_pdf
from .layout import TILE_COUNT, Layout, Region, aligned_cells, match_region
from .nuqta_page_reader import NuqtaRun
from .pdf import Block, Formula, Image, Page, ParseResult, Table, _compose_figures, _crop, _figure, page_images
from .pipeline import extract_with_recovery
from .positioned_visual import PositionedVisual
from .qr import add_qr_codes
from .resources import VOCABULARY, YEAR_PATTERN, catalog, message
from .ruled_tables import recover_printed_page
from .runtime import LAYOUT_FILES, OCR_FILES, Nuqta, load_pdf_runtime, use_pdf_runtime
from .scan import discard_hidden_scan_ocr, upright
from .sideways import read_sideways
from .statistical_checks import year
from .table_completeness import validate_page
from .vision import RegionReader, _cells, _latex
from .visual import reconcile_pie_frames, verify_panels
from .visual_pages import visual_review_reason
from .vllm import VLLM

if TYPE_CHECKING:
    from .table_structure import TableStructureModel

# Extraction tolerances and evidence requirements.
_TABLE_UNIT_CAPTION_GAP_POINTS = 2
_MIN_EXTRACTED_TABLE_ROWS = 2
_MIN_EXTRACTED_TABLE_COLUMNS = 2
_MIN_RELIABLE_TEXT_LENGTH = 3
_MIN_LAYOUT_BLOCK_COUNT = 3
_NARROW_LAYOUT_BLOCK_FRACTION_DIVISOR = 3
_DUPLICATE_TEXT_BASELINE_TOLERANCE_POINTS = 6
_MIN_PROSE_WORDS = 3
_MIN_HEADER_TEXT_OVERLAP = 0.5
_CAPTION_HEADER_SEARCH_HEIGHT_RATIO = 0.15
_MAX_CAPTION_HEADER_OVERLAP_HEIGHT_RATIO = 0.015
_MAX_HEADER_CAPTION_CHARACTERS = 250


_MIN_REGION_COVERAGE = 0.65
_CONTAINED_AREA_RATIO = 0.8
_MIN_TABLE_SCORE = 0.7
_MIN_TABLE_OVERLAP = 0.5
_CHAPTER_TEXT_LIMIT = 400
_CHAPTER_DIGIT_LIMIT = 12
_MIN_REPLACEMENT_TABLE_SCORE = 0.8
_HEADER_HEIGHT_RATIO = 0.15
_MAX_SIMPLE_BLOCKS = 120
_MAX_SIMPLE_OVERLAP = 0.3
_NARROW_BLOCK_RATIO = 0.24
_MAX_SIMPLE_DRAWINGS = 10
_MAX_PARAGRAPH_GAP = 18
_MAX_LINE_OVERLAP = 8
_MAX_LINE_GAP = 5
_RIGHT_EDGE_TOLERANCE = 24
_LEFT_EDGE_TOLERANCE = 4
_TABLE_HEADER_FRACTION = 0.25
_TABLE_UNIT_LINE_LIMIT = 150
_PLOT_ROW_TOLERANCE = 0.20


def _add_statistic_cards(native: pymupdf.Page, page: Page, visual: PositionedVisual) -> None:
    labels = catalog("ar")
    headers = [labels["evidence.indicator_bilingual"], labels["evidence.value_bilingual"], labels["evidence.year_bilingual"]]
    cards = visual.cards()
    contexts: dict[tuple[int, ...], list[str]] = {}
    for index, (box, facts) in enumerate(cards, 1):
        years = tuple(sorted({int(f["period"]) for f in facts if f["period"].isdecimal()}))
        if years not in contexts:
            contexts[years] = _comparison_context(native, set(years), box.y0)
        context = contexts[years]
        if context:
            facts = [{**fact, "context": context} for fact in facts]
        else:
            context = facts[0].get("context", [])
        rows = [headers]
        for fact in facts:
            label = fact["label"]
            if (marker := fact.get("note_marker")) and not label.endswith(marker):
                label = f"{label} {marker}"
            value = fact["printed"]
            if fact.get("kind") == "reported_change":
                label += " · " + labels["evidence.change_bilingual"]
                value = fact["value"] + "%"
            elif (unit := fact.get("unit")) and not value.endswith(unit):
                value = f"{value} {unit}"
            rows.append([label, value, fact["period"]])
        figure = _figure(native, box, index)
        page.blocks.append(replace(
            figure,
            role="infographic",
            locator=f"page:{figure.page_number}:infographic:{index}",
            filename=f"page-{figure.page_number:04d}-infographic-{index:03d}.png",
            text="\n".join(context),
            visual_rows=rows,
            visual_facts=facts,
        ))


def _enrich_visual_regions(
    pdf: pymupdf.Document, pages: list[Page], *, native_text: bool, vision: RegionReader | None
) -> None:
    """Add visual evidence after text and table recovery has finished."""
    for page in pages:
        if page.status == "blank":
            continue
        native = pdf[page.page_idx]
        visual = PositionedVisual(native) if native_text else None
        for i, chart in enumerate(page.blocks):
            if not isinstance(chart, Image) or chart.role != "chart" or not chart.bbox:
                continue
            if chart.visual_rows or chart.chart_data.get("series"):
                continue
            if visual is not None:
                rows, printed = visual.chart(pymupdf.Rect(chart.bbox), chart.text)
                if rows:
                    page.blocks[i] = replace(chart, visual_rows=rows, chart_data=printed)
                    continue
            if vision is not None:
                rows = _cells(usage.recognize(vision, chart.data, "chart", page.page_idx + 1))
                if rows:
                    page.blocks[i] = replace(chart, visual_rows=rows)
        if visual is not None:
            _add_statistic_cards(native, page, visual)
            if reason := visual_review_reason(native, page, visual):
                page.processing["visual_page_review"] = reason
        if page.status == "needs_ocr" and _needs_source_snapshot(native, page):
            source = _figure(native, native.rect, 1)
            page.blocks.append(replace(
                source, role="source_page", locator=f"page:{source.page_number}:source-page",
                filename=f"page-{source.page_number:04d}-source.png",
            ))


def _needs_source_snapshot(native: pymupdf.Page, page: Page) -> bool:
    """Keep one composite when the saved images do not represent all visible ink."""
    images = [pymupdf.Rect(image.bbox) for image in page.images if image.data and image.bbox]
    if len(images) != 1:
        return True
    for kind, bbox in native.get_bboxlog():
        if kind == "ignore-text":
            continue
        box = pymupdf.Rect(bbox) * native.rotation_matrix & native.rect
        if not box.is_empty and (kind != "fill-image" or not images[0].contains(box)):
            return True
    return False


def analyze_pages(path: Path, modes: Mapping[int, str], models: Path) -> list[dict[str, Any]]:
    """Read selected pages for the recovery worker without re-entering the pipeline."""
    items = []
    reader = None
    with pymupdf.open(path) as doc:
        for number, mode in modes.items():
            page = doc[number - 1]
            if mode == "ocr":
                if reader is None:
                    from .ocr import ArabicOCR

                    reader = ArabicOCR(models)
                calls = {}
                with usage.measuring(calls):
                    sideways = read_sideways(page, reader)
                    if sideways is None:
                        with upright(page) as original:
                            for item in reader.lines(original):
                                items.append({**item, "page_idx": number - 1, "unrotated": True})
                    else:
                        items.extend({"page_idx": number - 1, "sideways_unit": unit} for unit in sideways)
                items.append({"page_idx": number - 1, "type": "ocr_usage", "calls": calls})
            else:
                flags = pymupdf.TEXTFLAGS_BLOCKS & ~pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE
                for block in page.get_text("blocks", flags=flags, sort=True):
                    if block[6] or not block[4].strip() or "\ufffd" in block[4]:
                        continue
                    rect = pymupdf.Rect(block[:4]) * page.rotation_matrix & page.rect
                    if rect.is_empty:
                        continue
                    scale = [page.rect.width, page.rect.height] * 2
                    bbox = [round(defaults.COORDINATE_SCALE * x / y) for x, y in zip(rect, scale, strict=True)]
                    items.append({"type": "text", "page_idx": number - 1, "bbox": bbox, "text": block[4].strip()})
    return items


def _figure_labels(blocks: list[Block], pictures: list[Image], regions: list[Region]) -> list[Block]:
    """Keep labels inside a detected figure searchable without duplicating them as paragraphs."""
    for i, picture in enumerate(pictures):
        box = pymupdf.Rect(picture.bbox)
        match = match_region(box, regions, "image")
        if match is None or regions[match].label not in {"image", "chart"}:
            continue
        if (box & regions[match].box).get_area() < box.get_area() * _MIN_REGION_COVERAGE:
            continue
        labels = []
        outside = []
        for block in blocks:
            rect = pymupdf.Rect(block.bbox) if block.bbox else pymupdf.Rect()
            if block.kind == "text" and (box & rect).get_area() > _CONTAINED_AREA_RATIO * rect.get_area():
                labels.append(block.text)
            else:
                outside.append(block)
        pictures[i] = replace(picture, text="\n".join(labels))
        blocks = outside
    return blocks


def _recover_grids(page: pymupdf.Page, blocks: list[Block], regions: list[Region], images: bool) -> list[Block]:
    """Use the layout model to bound a borderless or scanned grid missed by native extraction."""
    number = page.number + 1
    count = sum(isinstance(b, Table) for b in blocks)
    for region in regions:
        if region.label != "table" or region.score < _MIN_TABLE_SCORE:
            continue
        members = {}
        for i, block in enumerate(blocks):
            if not block.bbox:
                continue
            rect = pymupdf.Rect(block.bbox)
            common = (rect & region.box).get_area()
            if isinstance(block, Table) and common > 0:
                break
            if common > _CONTAINED_AREA_RATIO * rect.get_area():
                members[i] = (rect, block.text)
        else:
            cells = aligned_cells(list(members.values()))
            if cells is None:
                continue
            count += 1
            table = Table(
                number,
                f"page:{number}:grid:{count}",
                tuple(region.box),
                "\n".join(" | ".join(row) for row in cells),
                cells,
                1,
                [[v] for v in cells[0]],
                f"page-{number:04d}-table-{count:03d}.csv",
                _crop(page, region.box).tobytes("png") if images else b"",
            )
            index = min(members)
            blocks = [b for i, b in enumerate(blocks) if i not in members]
            blocks.insert(index, table)
    return blocks


def _prose_or_index(text: str) -> bool:
    """Keep chapter headings and statistical base years out of display math."""
    key = search_key(text)
    if re.fullmatch(r"\(?\s*" + YEAR_PATTERN + r"\s*=\s*100\s*\)?", key):
        return True
    if re.search(r"[=≈≠≤≥∫√∑∏∞×÷+^]", key):
        return False
    return len(re.findall(r"[\u0621-\u064a]{2,}|[a-z]{3,}", key)) >= _MIN_PROSE_WORDS


def _math_blocks(
    page: pymupdf.Page, blocks: list[Block], regions: list[Region], images: bool, vision: RegionReader | None
) -> list[Block]:
    n = page.number + 1
    formulas = []
    for region in regions:
        if region.label not in {"display_formula", "inline_formula"}:
            continue
        box = region.box
        if any(
            b.bbox and b.kind == "table" and (box & pymupdf.Rect(b.bbox)).get_area() > box.get_area() * _MIN_TABLE_OVERLAP
            for b in blocks
        ):
            continue
        members = [
            b
            for b in blocks
            if b.kind == "text"
            and b.bbox
            and (pymupdf.Rect(b.bbox) & box).get_area() > _CONTAINED_AREA_RATIO * pymupdf.Rect(b.bbox).get_area()
        ]
        if region.label == "inline_formula" and not members:
            continue
        candidate = " ".join(b.text for b in members) or page.get_text(clip=box * page.derotation_matrix)
        if _prose_or_index(candidate):
            continue
        data = _crop(page, box).tobytes("png") if images or vision else b""
        latex = _latex(usage.recognize(vision, data, "formula", page.number + 1)) if vision else ""
        if not latex and members:
            latex = " ".join(b.text for b in members)
        if not latex and not data:
            continue
        index = len(formulas) + 1
        formulas.append(
            Formula(
                n,
                f"page:{n}:equation:{index}",
                tuple(box),
                latex,
                f"page-{n:04d}-equation-{index:03d}.png",
                data if images else b"",
            )
        )
        blocks = [b for b in blocks if b not in members]
    if formulas:
        blocks = _ordered([(b.bbox, b.text, b) for b in blocks + formulas], page.rect.width)
    for i, b in enumerate(blocks):
        if (
            b.kind == "text"
            and not _prose_or_index(b.text)
            and re.fullmatch(r"[\w() +*/.π²³√^−-]{1,45}\s*[=≈≤≥]\s*[\w() +*/.π²³√^−-]{1,65}", b.text)
            and not re.search(r"[\u0600-\u06ff]|[A-Za-z]{5,}", b.text)
        ):
            blocks[i] = Formula(
                n, b.locator, b.bbox, b.text.replace("²", "^{2}").replace("³", "^{3}").replace("−", "-")
            )
    return blocks


def _unmatched_table_boxes(blocks: list[Block], regions: list[Region]) -> Iterator[pymupdf.Rect]:
    for region in regions:
        if region.label != "table" or region.score < _MIN_REPLACEMENT_TABLE_SCORE:
            continue
        box = region.box
        if not any(isinstance(b, Table) and b.bbox and (box & pymupdf.Rect(b.bbox)).get_area() > 0 for b in blocks):
            yield box


def _add_unread_table_previews(native: pymupdf.Page, page: Page, regions: list[Region]) -> None:
    """Add review-only crops after native block ordering and table reconstruction."""
    number = page.page_idx + 1
    table_number = len(page.tables)
    for box in _unmatched_table_boxes(page.blocks, regions):
        table_number += 1
        page.blocks.append(Table(
            number, f"page:{number}:unread-table:{table_number}", tuple(box), "", [], 1, [],
            f"page-{number:04d}-table-{table_number:03d}.csv", _crop(native, box).tobytes("png"),
            requires_review=True,
        ))


def _restore_positioned_table_context(blocks: list[Block], units: list[dict], height: float) -> list[Block]:
    """Keep printed captions and detached unit strips ahead of their reconstructed grid."""
    geometry = {u["locator"]: u["locatorJson"] for u in units if "positionedHeader" in u["locatorJson"]}
    if not geometry:
        return blocks
    blocks = blocks.copy()
    for table in [b for b in blocks if isinstance(b, Table) and b.locator in geometry]:
        meta = geometry[table.locator]
        header, body = pymupdf.Rect(meta["positionedHeader"]), pymupdf.Rect(meta["positionedBody"])
        years = {year(v) for row in table.cells[:table.header_row_count] for v in row if year(v)}
        context = []
        for b in blocks.copy():
            if b.kind != "text" or not b.bbox or not b.text.strip():
                continue
            box = pymupdf.Rect(b.bbox)
            if not header.x0 <= (box.x0 + box.x1) / 2 <= header.x1:
                continue
            if (b.role in {"", "text"} and year(b.text) in years and year(b.text) is not None
                    and (box & header).get_area() > _MIN_HEADER_TEXT_OVERLAP * box.get_area()):
                blocks.remove(b)
                continue
            is_caption = (b.role == "caption" and header.y0 - _CAPTION_HEADER_SEARCH_HEIGHT_RATIO * height <= box.y0 < header.y0
                          and box.y1 <= header.y0 + _MAX_CAPTION_HEADER_OVERLAP_HEIGHT_RATIO * height)
            is_unit = (body.y0 - header.y1 > _TABLE_UNIT_CAPTION_GAP_POINTS and header.y1 - _TABLE_UNIT_CAPTION_GAP_POINTS <= box.y0 < body.y0 and len(b.text) <= _MAX_HEADER_CAPTION_CHARACTERS
                       and b.role not in {"header", "footer", "page_number"})
            if is_caption or is_unit:
                # A nearby later panel can also have a caption. Respect the nearest following grid.
                if is_caption and any(isinstance(t, Table) and t is not table and t.bbox and box.y0 < t.bbox[1] < header.y0 for t in blocks):
                    continue
                blocks.remove(b)
                context.append(replace(b, role="unit") if is_unit else b)
        at = blocks.index(table)
        blocks[at:at] = sorted(context, key=lambda b: b.bbox[1])
    return blocks


def _page_result(
    page: pymupdf.Page,
    units: list[dict],
    status: str,
    images: bool,
    regions: list[Region],
    vision: RegionReader | None = None,
    formula_enable: bool = True,
) -> Page:
    number = page.number + 1
    blocks = []
    nuqta_page = any(u["extractionMethod"].startswith("s3dyeh-nuqta-") for u in units)
    turned = any(u["extractionMethod"].startswith("s3dyeh-sideways") for u in units)
    mixed = any(u["extractionMethod"] == "tesseract-region" for u in units)
    notes = {key for u in units for key in u["locatorJson"].get("noteBlockLocators", [])}
    table_number = 0
    for unit in units:
        metadata = unit["locatorJson"]
        if images and metadata.get("kind") == "chart":
            continue
        bbox = _display_box(unit, page.rotation_matrix)
        if bbox:
            visible = pymupdf.Rect(bbox) & page.rect
            bbox = tuple(visible) if not visible.is_empty else None
        fields = (number, unit["locator"], bbox, unit["textContent"])
        if "cells" in metadata:
            table_number += 1
            preview = b""
            if images and bbox:
                box = pymupdf.Rect(bbox) & page.rect
                if not box.is_empty:
                    angle = 0
                    if turned:
                        angle = (defaults.PDF_ROTATION_THREE_QUARTER_TURN if sum(s["dir"][1] for s in page.get_texttrace()) > 0
                                 else defaults.PDF_ROTATION_QUARTER_TURN)
                        # Glyph ink can extend beyond the nominal font bounds.
                        box = (box + (-9, -9, 9, 9)) & page.rect
                    preview = _crop(page, box, angle).tobytes("png")
            blocks.append(
                Table(
                    *fields,
                    metadata["cells"],
                    metadata.get("headerRowCount", 1),
                    metadata.get("columnHeaderPaths", []),
                    f"page-{number:04d}-table-{table_number:03d}.csv",
                    preview,
                    cell_spans=metadata.get("cellSpans", []),
                    original_text=unit.get("originalText"),
                    value_boxes=metadata.get("valueBoxes", {}),
                    number_notes=metadata.get("numberNotes", {}),
                    column_edges=metadata.get("columnEdges", []),
                    column_header_source=metadata.get("columnHeaderSource"),
                    requires_review=metadata.get("requiresReview", False),
                    ocr_unverified_cells=metadata.get("ocrUnverifiedCells", []),
                    ocr_candidates=metadata.get("ocrCandidates", {}),
                    ocr_cross_checks=metadata.get("ocrCrossChecks", []),
                )
            )
        else:
            role = "paragraph_title" if metadata.get("kind") == "paragraph_title" else ""
            blocks.append(
                Block(
                    *fields,
                    role="footnote" if unit["locator"] in notes else role,
                    original_text=unit.get("originalText"),
                )
            )
    if (
        status == "needs_ocr"
        and not blocks
        and all(r.label == "text" for r in regions)
        and not page.get_bboxlog()
        and not page.first_annot
        and not page.read_contents().strip()
    ):
        status = "blank"
    chapter = False
    if any(r.label == "chart" for r in regions) and not any(isinstance(b, Table) for b in blocks):
        key = search_key(" ".join(b.text for b in blocks))
        chapter = bool(len(key) < _CHAPTER_TEXT_LIMIT and len(re.findall(r"\d", key)) < _CHAPTER_DIGIT_LIMIT and re.search(VOCABULARY["chapter_pattern"], key))
        if chapter:
            regions = [r for r in regions if r.label not in {"chart", "image", "display_formula", "inline_formula"}]
            blocks = [
                replace(b, role="paragraph_title") if re.search(VOCABULARY["chapter_pattern"], search_key(b.text)) else b
                for b in blocks
            ]
    if regions and not turned and not nuqta_page:
        blocks = _recover_grids(page, blocks, regions, images)
        if vision is not None:
            for box in _unmatched_table_boxes(blocks, regions):
                crop = _crop(page, box).tobytes("png")
                rows = _cells(usage.recognize(vision, crop, "table", number))
                if len(rows) < _MIN_EXTRACTED_TABLE_ROWS or len(rows[0]) < _MIN_EXTRACTED_TABLE_COLUMNS:
                    continue
                table_number = sum(isinstance(b, Table) for b in blocks) + 1
                blocks.append(
                    Table(
                        number,
                        f"page:{number}:vision-table:{table_number}",
                        tuple(box),
                        "\n".join(" | ".join(row) for row in rows),
                        rows,
                        1,
                        [[v] for v in rows[0]],
                        f"page-{number:04d}-table-{table_number:03d}.csv",
                        crop if images else b"",
                        requires_review=True,
                    )
                )
    if formula_enable and not turned:
        blocks = _math_blocks(page, blocks, regions, images, vision)
    if images:
        pictures = [_figure(page, page.rect, 1)] if chapter else _compose_figures(page, page_images(page), regions)
        if pictures:
            if not nuqta_page:
                blocks = _figure_labels(blocks, pictures, regions)
            if turned or nuqta_page:
                blocks.extend(pictures)
            else:
                blocks = _ordered([(b.bbox, b.text, b) for b in blocks + pictures], page.rect.width)
    if regions:
        matches = []
        for i, block in enumerate(blocks):
            match = match_region(pymupdf.Rect(block.bbox), regions, block.kind) if block.bbox else None
            if match is None:
                continue
            label = regions[match].label
            if (
                label in {"header", "number"}
                and block.kind == "text"
                and re.match(r"^\d{1,3}\s*[-–]\s*\d{1,3}(?:\s|$)", block.text)
            ):
                label = "figure_title"
            # A lone line above an embedded scan can be its record number.
            # Let mark_running_text confirm repeated margins across pages.
            if (
                mixed
                and label in {"header", "footer", "number"}
                and block.kind == "text"
                and any(ch.isalpha() for ch in block.text)
            ):
                continue
            if label == "number" and any(c.isalpha() for c in block.text):
                label = "header" if regions[match].box.y0 < page.rect.height * _HEADER_HEIGHT_RATIO else "text"
            if label in {"chart", "seal"} and isinstance(block, Image):
                blocks[i] = replace(block, role=label)
            elif label == "figure_title" and block.kind == "text":
                blocks[i] = replace(block, role="caption")
            elif (
                label in {"doc_title", "paragraph_title", "header", "footer", "number"}
                and block.kind == "text"
                and not block.role
            ):
                blocks[i] = replace(block, role="page_number" if label == "number" else label)
            matches.append((i, match))
        # Order matched regions by the detector's reading order. Keep unmatched
        # blocks anchored to their geometric slots, including captions and notes.
        if not turned and not nuqta_page:
            matched = [blocks[i] for i, _ in sorted(matches, key=lambda pair: pair[1])]
            for (i, _), block in zip(matches, matched, strict=True):
                blocks[i] = block
            blocks = _ordered(
                [(b.bbox, b.text if b.kind == "text" else "", b) for b in blocks],
                page.rect.width,
                keep_model_order=True,
            )
    if not nuqta_page:
        blocks = _reading_flow(_restore_positioned_table_context(blocks, units, page.rect.height))
    text = "\n\n".join(b.text for b in blocks if b.text)
    context = next((u["locatorJson"] for u in units if "documentOutline" in u["locatorJson"]), {})
    return Page(
        page.number,
        text,
        status,
        blocks,
        page.rect.width,
        page.rect.height,
        context.get("printedPage"),
        tuple(entry["title"] for entry in context.get("documentOutline", [])),
    )


def _ranges(spec: str, total: int) -> list[tuple[int, int]]:
    if not spec.strip() or spec.strip().lower() == "all":
        return [(1, total)]
    ranges = []
    for value in spec.split(","):
        first, sep, last = value.strip().partition("-")

        def physical(token: str) -> int:
            token = token.strip().lower()
            return total + 1 - int(token[1:]) if token.startswith("r") else int(token)

        start = physical(first)
        end = physical(last) if sep else start
        if not 1 <= start <= end <= total:
            raise ValueError(message("error.page_range_outside_the_document"))
        ranges.append((start, end))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = merged[-1][0], max(merged[-1][1], end)
        else:
            merged.append((start, end))
    return merged


def _page_batches(pdf: pymupdf.Document, ranges: list[tuple[int, int]], batch_size: int, *,
                  interactive_ocr: bool, force_ocr: bool) -> Iterator[tuple[int, int]]:
    for first, last in ranges:
        start = first
        while start <= last:
            end = min(start + batch_size - 1, last)
            if interactive_ocr:
                for number in range(start, end + 1):
                    if force_ocr or not pdf[number - 1].get_text("words"):
                        end = max(start, number - 1)
                        break
            yield start, end
            start = end + 1


_pdf_lock = RLock()
_session: ContextVar[dict | None] = ContextVar("s3dyeh_session", default=None)
Source = str | Path | bytes | BinaryIO


def validate_tier(tier: str) -> None:
    if tier not in defaults.PARSING_TIERS:
        raise ValueError(message("error.invalid_tier", tiers=", ".join(defaults.PARSING_TIERS)))


def parse(
    path: Source,
    *,
    file_suffix: str = "",
    file_name: str = "",
    split_long_pages: bool = False,
    preserve_styles: bool = False,
    page_range: str = "",
    layout_pages: str = "",
    ocr_mode: Literal["auto", "txt", "ocr"] = "auto",
    tier: defaults.ParsingTier = defaults.DEFAULT_TIER,
    image_analysis: bool = True,
    formula_enable: bool = True,
    vllm: RegionReader | Literal[False] | None = None,
    nuqta: Nuqta | Literal[False] | None = None,
    batch_size: int = defaults.PARSER_BATCH_SIZE,
    config: Path | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    on_vision_progress: Callable[[int, int], None] | None = None,
    on_ocr_progress: Callable[[int, int], None] | None = None,
    auto_models: bool = True,
) -> ParseResult:
    """Return page text in reading order. Report completed and selected page counts."""
    validate_tier(tier)
    started = perf_counter()
    requested = tier
    if ocr_mode not in {"auto", "txt", "ocr"}:
        raise ValueError(message("error.invalid_ocr_mode"))
    if batch_size < 1:
        raise ValueError(message("error.batch_size_must_be_positive"))
    with TemporaryDirectory(prefix="s3dyeh-pages-") as scratch:
        suffix = file_suffix.lower().lstrip(".")
        if suffix and not re.fullmatch("[a-z0-9]{1,12}", suffix):
            raise ValueError(message("error.invalid_file_suffix"))
        input_name = path if isinstance(path, (str, Path)) else getattr(path, "name", "")
        name = file_name or (str(input_name) if isinstance(input_name, (str, Path)) else "")
        source_name = PureWindowsPath(name).name if name else None
        if isinstance(path, (str, Path)):
            source = Path(path)
        else:
            data = path if isinstance(path, bytes) else path.read()
            suffix = suffix or Path(source_name or "").suffix.lower().lstrip(".")
            if not suffix:
                if data.startswith(b"%PDF-"):
                    suffix = "pdf"
                elif data.startswith(b"PK"):
                    raise ValueError(message("error.specify_file_suffix_for_archives"))
                else:
                    from io import BytesIO

                    from PIL import Image as Raster

                    with Raster.open(BytesIO(data)) as image:
                        suffix = image.format.lower()
            if not re.fullmatch("[a-z0-9]{1,12}", suffix):
                raise ValueError(message("error.invalid_file_suffix"))
            source = Path(scratch) / ("input." + suffix)
            source.write_bytes(data)
        suffix = suffix or source.suffix.lower().lstrip(".")
        with source.open("rb") as stream:
            source_size = fstat(stream.fileno()).st_size
            identity = hashlib.file_digest(stream, "sha256").hexdigest()
        if suffix in FORMATS:
            pages = read_document(source, suffix, image_analysis)
            selected = [p for a, z in _ranges(page_range, len(pages)) for p in pages[a - 1 : z]]
            if on_progress:
                on_progress(len(selected), len(selected))
            selected = [replace(p, processing=routing.start(p.processing, tier)) for p in selected]
            result = ParseResult(selected, len(pages), tier, "native", suffix, identity,
                                 file_name=source_name, file_size_bytes=source_size)
            return replace(result, usage=usage.report(result, requested, started, []))
        wants_models = auto_models and (tier != "flash" or ocr_mode != "txt" or bool(layout_pages.strip()))
        needs_models = tier in {"standard", "advanced"} or ocr_mode == "ocr" or layout_pages.strip().lower() not in {"", "auto"}
        with _pdf_lock, use_pdf_runtime(config, auto_models=wants_models, require_models=needs_models,
                                        nuqta=nuqta), usage.model_calls() as calls:
            from .access import prepare_pages

            runtime = load_pdf_runtime()
            nuqta_run = NuqtaRun() if runtime.arabic_book_enabled and ocr_mode != "txt" else None
            original = source
            source, origins = prepare_pages(source, Path(scratch), split_long_pages)
            with pymupdf.open(source) as pdf:
                ignored = set()
                if ocr_mode != "txt":
                    selected = (n for first, last in _ranges(page_range, len(pdf)) for n in range(first, last + 1))
                    ignored = discard_hidden_scan_ocr(pdf, selected)
                    if ignored:
                        source = Path(scratch) / "scan-source.pdf"
                        pdf.save(source, garbage=1)
                result = _parse_pages(
                    source,
                    pdf,
                    page_range,
                    tier,
                    ocr_mode,
                    image_analysis,
                    formula_enable,
                    vllm,
                    batch_size,
                    layout_pages,
                    preserve_styles,
                    on_progress,
                    on_vision_progress,
                    identity,
                    on_ocr_progress,
                    nuqta_run=nuqta_run,
                )
                for page in result.pages:
                    if page.page_idx + 1 in ignored:
                        page.processing["embedded_ocr_ignored"] = True
                embedded = pdf.metadata or {}
                if source != original and suffix == "pdf":
                    with pymupdf.open(original) as original_pdf:
                        embedded = original_pdf.metadata or {}
                source_title = (embedded.get("title") or "").strip()
                source_properties = {
                    label: value for key, label in (
                        ("author", "author"), ("subject", "subject"), ("keywords", "keywords"),
                        ("creationDate", "created_at"), ("modDate", "modified_at"),
                    ) if (value := (embedded.get(key) or "").strip())
                }
            result = replace(
                result, file_suffix=suffix or "pdf", document_id=identity, page_sources=origins, source_title=source_title,
                file_name=source_name, file_size_bytes=source_size, source_properties=source_properties,
            )
            return replace(result, usage=usage.report(result, requested, started, calls))


def _needs_layout(page: pymupdf.Page, status: str, units: list[dict]) -> bool:
    """Use the visual pass when page geometry gives uncertain reading order."""
    if status == "blank":
        return False
    if status != "extracted" or not units or page.rotation or page.get_image_info():
        return True
    boxes = []
    for unit in units:
        locator = unit["locatorJson"]
        if locator.get("kind") == "chart" or "cells" in locator or not locator.get("bbox"):
            return True
        text = unit["textContent"]
        if any(ch in text for ch in "�∫∏∑√≈≠±") or len(text.strip()) < _MIN_RELIABLE_TEXT_LENGTH:
            return True
        box = pymupdf.Rect(locator["bbox"])
        if box.is_empty:
            return True
        boxes.append(box)
    if len(boxes) > _MAX_SIMPLE_BLOCKS:
        return True
    for i, b in enumerate(boxes):
        if any(min(b.y1, r.y1) - max(b.y0, r.y0) > _MAX_SIMPLE_OVERLAP * min(b.height, r.height) for r in boxes[:i]):
            return True
    if len(boxes) > _MIN_LAYOUT_BLOCK_COUNT and sum(b.width < _NARROW_BLOCK_RATIO * page.rect.width for b in boxes) > len(boxes) / _NARROW_LAYOUT_BLOCK_FRACTION_DIVISOR:
        return True
    return len(page.get_cdrawings()) > _MAX_SIMPLE_DRAWINGS


def _parse_pages(
    source: Path,
    pdf: pymupdf.Document,
    page_range: str,
    tier: str,
    ocr_mode: str,
    image_analysis: bool,
    formula_enable: bool,
    vllm: RegionReader | Literal[False] | None,
    batch_size: int,
    layout_pages: str,
    preserve_styles: bool = False,
    on_progress: Callable[[int, int], None] | None = None,
    on_vision_progress: Callable[[int, int], None] | None = None,
    document_id: str = "",
    on_ocr_progress: Callable[[int, int], None] | None = None,
    *,
    nuqta_run: NuqtaRun | None = None,
) -> ParseResult:
    pages = []
    plots = {}
    total = len(pdf)
    ranges = _ranges(page_range, total)
    selected_count = sum(last - first + 1 for first, last in ranges)
    if on_progress:
        on_progress(0, selected_count)
    if image_analysis and not pdf.needs_pass and pdf.xref_get_key(-1, "Encrypt")[0] == "null":
        for first, last in ranges:
            _repair(pdf, first, last - first + 1, for_reader=False)
    selection = layout_pages.strip().lower()
    auto = tier == "auto"
    automatic_layout = selection == "auto" or (not selection and (auto or tier == "flash" and ocr_mode == "auto"))
    base_regions: dict[int, list[Region]] = {}
    review_regions: dict[int, list[Region]] = {}
    structure_regions: dict[int, list[Region]] = {}
    layout = None
    layout_ranges = _ranges("" if automatic_layout else layout_pages, total)
    runtime = load_pdf_runtime()
    assets = runtime.local_model_dir
    cache = _session.get()
    models = cache if cache is not None else {}

    def table_structure_model() -> TableStructureModel:
        from .table_structure import TableStructureModel

        key = ("table_structure_v2", runtime)
        if key not in models:
            if runtime.arabic_book_enabled:
                from .nuqta_primary import _structure

                models[key] = _structure(runtime)
            else:
                models[key] = TableStructureModel(Path(runtime.table_structure_dir))
        return models[key]

    has_layout = bool(assets and all((Path(assets) / f).is_file() for f in LAYOUT_FILES))
    # Flash can use an OCR-only installation. Explicit layout requests still
    # require the model, and Basic validates the configured directory.
    needs_vision = tier in {"standard", "advanced"}
    layout_required = needs_vision or (tier == "basic" and bool(assets)) or (selection and not automatic_layout)
    if layout_required and not has_layout:
        raise ValueError(message("error.this_tier_requires_layout_onnx_and"))
    configured = vllm is None and runtime.vllm_enabled and image_analysis and tier != "flash"
    vision = vllm if vllm is not False and tier != "flash" and image_analysis else None
    review_only = configured or isinstance(vision, VLLM)
    page_context = (
        isinstance(vision, VLLM) and vision.page_context
        if vision is not None else configured and runtime.vllm_page_context is True
    )

    def get_reader() -> RegionReader:
        if vision is not None:
            return vision
        if not configured:
            raise ValueError(message("error.vllm_disabled"))
        return runtime.model_reader()

    if needs_vision and image_analysis and not review_only and vllm is not False:
        vision = get_reader()
    fallback = (auto or tier == "basic") and ocr_mode == "auto" and image_analysis
    reader_available = vision is not None or configured
    deferred = fallback and reader_available
    page_vision = None if auto or fallback or review_only else vision
    from .annual_series import prepare, recover_series

    prepared = {}

    def native_series(number: int) -> bool:
        found = prepare(pdf[number - 1])
        if not found:
            return False
        prepared[number] = found
        return True

    for start, end in _page_batches(pdf, ranges, batch_size,
                                    interactive_ocr=(on_progress is not None or runtime.arabic_book_enabled) and ocr_mode != "txt",
                                    force_ocr=ocr_mode == "ocr"):
        if ocr_mode == "ocr" and runtime.arabic_book_enabled:
            result = extract_with_recovery(source, start_page=start, max_pages=end - start + 1, force_nuqta=True,
                                           on_ocr_progress=on_ocr_progress, nuqta_run=nuqta_run)
        elif ocr_mode == "ocr":
            from .recovery import extract_local

            result = extract_local(source, list(range(start, end + 1)), force_ocr=True)
        elif ocr_mode == "auto":
            result = extract_with_recovery(
                source, start_page=start, max_pages=end - start + 1, retry_failed=page_context,
                native_series=native_series if not needs_vision else None,
                **({"nuqta_run": nuqta_run} if nuqta_run is not None else {}),
                **({"review_native_artwork": True} if nuqta_run is not None and reader_available and page_context else {}),
                **({"on_ocr_progress": on_ocr_progress} if on_ocr_progress else {}),
            )
        else:
            result = extract_pdf(source, start_page=start, max_pages=end - start + 1, allow_ocr=False)
        if not result["ok"]:
            raise ValueError(result["error"])
        processing = {entry["page"]: entry for entry in result.get("pageProcessing", [])}
        by_page: dict[int, list[dict]] = {}
        for unit in result["units"]:
            by_page.setdefault(unit["locatorJson"]["page"], []).append(unit)
        for row in result["coverage"]["pages"]:
            number = row["page"]
            page = pdf[number - 1]
            plan = routing.start(processing.get(number, {"route": "forced_ocr" if ocr_mode == "ocr" else "native"}), tier)
            blank = plan["route"] == "blank"
            status = "blank" if blank else row["status"]
            units = by_page.get(number, [])
            selected = not blank and any(a <= number <= b for a, b in layout_ranges)
            requested_layout = selected and (not automatic_layout or _needs_layout(page, status, units))
            use_layout = has_layout and requested_layout
            if auto:
                reason = routing.basic_reason(plan, status, use_layout)
                if reason:
                    routing.advance(plan, reason)
                if requested_layout and not has_layout:
                    plan["layout_unavailable"] = True
            regions = []
            if use_layout and assets:
                primary = plan.get("nuqta_primary")
                if primary:
                    regions = [Region(r["label"], pymupdf.Rect(r["bbox"]), r["score"]) for r in primary["layout_regions"]]
                else:
                    if ("layout", runtime) not in models:
                        if runtime.arabic_book_enabled and ocr_mode != "txt":
                            from .nuqta_primary import _layout

                            models["layout", runtime] = _layout(runtime)
                        else:
                            models["layout", runtime] = Layout(Path(assets))
                    layout = models["layout", runtime]
                    regions = layout.detailed(page) if tier == "advanced" else layout.regions(page)
                if auto and deferred:
                    base_regions[number] = regions
            if runtime.table_structure_dir and ocr_mode != "ocr":
                structure_regions[number] = regions
            plan["layout_calls"] = (int(plan["nuqta_primary"].get("layout_inferred", True)) if plan.get("nuqta_primary")
                                    else 1 + TILE_COUNT if tier == "advanced" else 1) if use_layout else 0
            analyze_images = image_analysis and not blank
            if analyze_images:
                plots[number] = detect_plots(page)
                regions = plot_regions(regions, plots[number])
            review_tables = deferred and (auto or status == "needs_ocr") or review_only and needs_vision
            if analyze_images and review_tables and not plan.get("nuqta_primary") and not any(u["extractionMethod"].startswith("s3dyeh-sideways") for u in units):
                review_regions[number] = regions
            pages.append(_page_result(page, units, status, analyze_images, regions,
                                      None if plan.get("nuqta_primary") else page_vision, formula_enable))
            pages[-1] = replace(pages[-1], processing={**plan, "layout": use_layout})
            if not runtime.arabic_book_enabled and assets and ocr_mode != "txt" and use_layout and all((Path(assets) / name).is_file() for name in OCR_FILES):
                from .scanned_tables import recover_scanned_tables

                structure = table_structure_model() if runtime.table_structure_dir else None
                pages[-1] = recover_scanned_tables(page, pages[-1], regions, Path(assets), analyze_images,
                                                  structure=structure)
            if preserve_styles:
                pages[-1] = native_styles(page, pages[-1])
            if analyze_images:
                verify_panels(page, pages[-1], pages[-2] if len(pages) > 1 else None)
            if on_progress:
                on_progress(len(pages), selected_count)
    for i, page in enumerate(pages):
        for j, chart in enumerate(page.blocks):
            if not isinstance(chart, Image) or chart.role != "chart" or not chart.bbox:
                continue
            tables = [
                t
                for adjacent in pages[max(0, i - 1) : i + 2]
                if abs(page.page_idx - adjacent.page_idx) <= 1
                for t in adjacent.tables
            ]
            matches = [
                plot
                for plot in plots.get(page.page_idx + 1, [])
                if (plot.box & pymupdf.Rect(chart.bbox)).get_area() > _CONTAINED_AREA_RATIO * plot.box.get_area()
            ]
            rows, sources, details = [], [], {}
            if len(matches) == 1:
                plot = matches[0]
                plot.reconcile(tables)
                rows, sources, details = plot.exact, plot.sources, plot.metadata()
            page.blocks[j] = replace(chart, visual_rows=rows, source_tables=sources, chart_data=details)
        reconcile_pie_frames(page)
    pages = mark_running_text(pages)
    if (not needs_vision or review_only or vllm is False) and ocr_mode != "ocr":
        # Figures may refer to a table on an adjacent page by its original locator.
        cited = frozenset(ref for p in pages for image in p.images for ref in image.source_tables)
        pages = [recover_printed_page(pdf[p.page_idx], p, image_analysis, cited=cited) for p in pages]
    if image_analysis:
        pages = [add_qr_codes(pdf[p.page_idx], p) for p in pages]
        _enrich_visual_regions(pdf, pages, native_text=ocr_mode != "ocr", vision=page_vision if tier != "advanced" else None)
        for page in pages:
            number = page.page_idx + 1
            if regions := review_regions.get(number):
                _add_unread_table_previews(pdf[number - 1], page, regions)
    # Check all extracted matrices before filtering for visual review.
    references = frozenset(ref for p in pages for image in p.images for ref in image.source_tables)
    if runtime.table_structure_dir and ocr_mode != "ocr" and any(p.status != "blank" and not p.processing.get("nuqta_primary") for p in pages):
        from .table_structure import recover_page

        structure = table_structure_model()
        pages = [recover_page(structure, pdf[p.page_idx], p, structure_regions.get(p.page_idx + 1, []),
                              image_analysis, cited=references) if p.status != "blank" and not p.processing.get("nuqta_primary") else p for p in pages]
    if runtime.nuqta_table_cells_enabled and ocr_mode != "txt" and not (nuqta_run and nuqta_run.blocked_reason):
        from .nuqta_table_review import needs_table_review, review_table_page

        selected = [i for i, page in enumerate(pages) if needs_table_review(page)
                    and (page.processing.get("nuqta_primary") or not (reader_available and page_context))]
        if selected and on_vision_progress:
            on_vision_progress(0, len(selected))
        for done, i in enumerate(selected, 1):
            if nuqta_run and nuqta_run.blocked_reason:
                break
            pages[i] = review_table_page(pdf[pages[i].page_idx], pages[i], runtime, run=nuqta_run)
            if on_vision_progress:
                on_vision_progress(done, len(selected))
    if any(table.column_edges for page in pages for table in page.tables):
        from .scanned_tables import reconcile_scanned_editions

        pages = reconcile_scanned_editions(pages)
    pages = [validate_page(pdf[p.page_idx], p, image_analysis, cited=references) for p in pages]
    if ocr_mode != "ocr" and not needs_vision:
        pages = [recover_series(pdf[p.page_idx], p, references, prepared.get(p.page_idx + 1)) for p in pages]
    if image_analysis and ocr_mode != "ocr" and tier != "flash":
        from .monthly_tables import recover_statistics
        from .periodic_layout import recover_periodic

        pages = [recover_statistics(pdf[p.page_idx], p) for p in pages]
        pages = [recover_periodic(pdf[p.page_idx], p, references) for p in pages]
    if image_analysis and ocr_mode != "ocr" and tier != "flash":
        from .contents import recover_contents
        from .review_resolution import repair_native_label_spans

        pages = [repair_native_label_spans(pdf[p.page_idx], recover_contents(pdf[p.page_idx], p)) for p in pages]
    result = ParseResult(pages, total, tier, ocr_mode, document_id=document_id)
    if not image_analysis:
        return result
    return routing.review_pages(
        result, pdf, layout, base_regions, get_reader, fallback=fallback, available=reader_available,
        review_only=review_only, page_context=page_context,
        on_progress=on_vision_progress,
    )


class DocumentParser:
    """Reuse the local layout model across files until close()."""

    def __init__(self, **options: Any) -> None:
        validate_tier(options.get("tier", defaults.DEFAULT_TIER))
        self._options = options
        self._models: dict | None = {}

    def parse(self, path: Source, **overrides: Any) -> ParseResult:
        with _pdf_lock:
            if self._models is None:
                raise RuntimeError(message("error.closed_document_parser"))
            token = _session.set(self._models)
            try:
                return parse(path, **{**self._options, **overrides})
            finally:
                _session.reset(token)

    def parse_batch(self, paths: Iterable[Source], **options: Any) -> list[ParseResult]:
        return [self.parse(source, **options) for source in paths]

    def close(self) -> None:
        with _pdf_lock:
            self._models = None
            self._options.clear()

    def __enter__(self) -> DocumentParser:
        if self._models is None:
            raise RuntimeError(message("error.closed_document_parser"))
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def parse_many(paths: Iterable[Source], **options: Any) -> Iterator[tuple[Source, ParseResult | Exception]]:
    """Process one document at a time and retain individual failures."""
    with DocumentParser(**options) as parser:
        for path in paths:
            try:
                result = parser.parse(path)
            except Exception as error:
                yield path, error
            else:
                yield path, result


async def parse_async(path: Source, **options: Any) -> ParseResult:
    """Run the same local parser without blocking the caller's event loop."""
    return await asyncio.to_thread(parse, path, **options)


def _joined_original(first: Block, second: Block) -> str | None:
    if first.original_text is None or second.original_text is None:
        return None
    return first.original_text.rstrip("\n") + "\n" + second.original_text


def _reading_flow(blocks: list[Block]) -> list[Block]:
    """Keep wrapped list items together and order parallel Arabic charts by row."""
    result: list[Block] = []
    for block in blocks:
        if block.kind == "text":
            # Some rotated notes store a terminal ya in the preceding text block.
            if (
                result
                and result[-1].kind == "text"
                and result[-1].bbox
                and block.bbox
                and abs(result[-1].bbox[3] - block.bbox[1]) < _MAX_PARAGRAPH_GAP
                and re.search(r"\d+ *- *ي$", result[-1].text)
                and re.match(r"^[ء-ي]{2,10}\n", block.text)
            ):
                prev = result.pop()
                block = replace(
                    block,
                    text=prev.text + "\n" + block.text,
                    original_text=_joined_original(prev, block),
                    bbox=tuple(pymupdf.Rect(prev.bbox) | pymupdf.Rect(block.bbox)),
                )
            text = re.sub(r"(?m)^(\d+) *- *ي\n([ء-ي]{2,10})$", r"\1 - \2ي", block.text)
            if re.search(r"(?m)^\d+- [A-Za-z]", text):
                text = re.sub(r"(?m)^-(\d+) (?=[ء-ي]{2,10}$)", r"\1 - ", text)
            if text != block.text:
                block = replace(block, text=text)
        if result and block.kind == "text" and not block.role and block.bbox:
            previous = result[-1]
            if (
                previous.kind == "text"
                and previous.bbox
                and previous.text.startswith(("• ", "▪ ", "● "))
                and not previous.text.endswith((".", "؟", "!", "؛"))
                and not block.text.startswith(("•", "▪", "●", "-"))
                and re.search(r"[\u0621-\u064a]", previous.text)
            ):
                a, b = previous.bbox, block.bbox
                if -_MAX_LINE_OVERLAP <= b[1] - a[3] <= _MAX_LINE_GAP and abs(b[2] - a[2]) <= _RIGHT_EDGE_TOLERANCE and b[0] >= a[0] - _LEFT_EDGE_TOLERANCE:
                    result[-1] = replace(
                        previous,
                        text=previous.text + " " + block.text,
                        original_text=_joined_original(previous, block),
                        bbox=tuple(pymupdf.Rect(a) | pymupdf.Rect(b)),
                    )
                    continue
        result.append(block)
    # Keep a matching pair of links together above any following images.
    for i, item in enumerate(result):
        if item.kind == "text" and item.bbox and re.fullmatch(r"(?:www\.|https?://)\S+", item.text):
            partner = next(
                (
                    j
                    for j, b in enumerate(result[:i])
                    if b.text == item.text and b.bbox and abs(item.bbox[1] - b.bbox[1]) < _DUPLICATE_TEXT_BASELINE_TOLERANCE_POINTS
                ),
                None,
            )
            if partner is not None and partner + 1 < i:
                result.insert(partner + 1, result.pop(i))
    # A short table reference can be tagged as a page number by the layout model.
    for i, b in enumerate(result):
        if b.role == "caption" and b.bbox and re.fullmatch(r"\d{1,3} *[-–] *\d{1,3}", b.text):
            first = next(
                (j for j in range(i) if result[j].bbox and result[j].bbox[1] > b.bbox[1] and result[j].kind == "text"),
                i,
            )
            if first < i:
                result.insert(first, result.pop(i))
    # A units line often lies inside the gap between a ruled header and the data.
    for i, (table, line) in enumerate(zip(result, result[1:])):
        if (
            isinstance(table, Table)
            and line.kind == "text"
            and line.bbox
            and table.bbox
            and table.bbox[1] <= line.bbox[1] < table.bbox[1] + _TABLE_HEADER_FRACTION * (table.bbox[3] - table.bbox[1])
            and len(line.text) < _TABLE_UNIT_LINE_LIMIT
            and (re.search(VOCABULARY["currency_pattern"], line.text, re.I) or MENTION.search(line.text))
        ):
            result[i], result[i + 1] = replace(line, role="unit"), table
    charts = [(i, b) for i, b in enumerate(result) if b.role == "chart" and b.bbox]
    if len(charts) > 1 and any(re.search(r"[\u0621-\u064a]", b.text) for _, b in charts):
        rows = []
        for _, item in sorted(charts, key=lambda pair: pair[1].bbox[1]):
            if not rows or item.bbox[1] - rows[-1][0].bbox[1] > _PLOT_ROW_TOLERANCE * (item.bbox[3] - item.bbox[1]):
                rows.append([])
            rows[-1].append(item)
        ordered = [item for row in rows for item in sorted(row, key=lambda b: -b.bbox[0])]
        for (i, _), item in zip(charts, ordered, strict=True):
            result[i] = item
    return result
