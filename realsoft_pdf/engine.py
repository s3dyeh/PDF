"""The PDF engine. Page references always refer to physical pages in the input."""

from __future__ import annotations

import asyncio
import hashlib
import re
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from typing import Any, BinaryIO, Callable, Iterable, Iterator, Literal, Mapping

import pymupdf

from .arabic_copy import _repair
from .book import mark_running_text, native_styles, search_key
from .charts import detect_plots, plot_regions
from .documents import FORMATS, read_document
from .extract import _display_box, _ordered, extract_pdf
from .layout import Layout, Region, aligned_cells, match_region
from .pdf import Block, Formula, Image, Page, ParseResult, Table, _compose_figures, _crop, _figure, page_images
from .pipeline import extract_pdf_document
from .runtime import load_pdf_runtime, use_pdf_runtime
from .scan import upright
from .sideways import read_sideways
from .vision import VisionReader, _cells
from .visual import reconcile_pie_frames, verify_panels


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
                sideways = read_sideways(page, reader)
                if sideways is None:
                    with upright(page) as original:
                        for item in reader.lines(original):
                            items.append({**item, "page_idx": number - 1, "unrotated": True})
                else:
                    items.extend({"page_idx": number - 1, "sideways_unit": unit} for unit in sideways)
            else:
                flags = pymupdf.TEXTFLAGS_BLOCKS & ~pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE
                for block in page.get_text("blocks", flags=flags, sort=True):
                    if block[6] or not block[4].strip() or "\ufffd" in block[4]:
                        continue
                    rect = pymupdf.Rect(block[:4]) * page.rotation_matrix & page.rect
                    if rect.is_empty:
                        continue
                    scale = [page.rect.width, page.rect.height] * 2
                    bbox = [round(1000 * x / y) for x, y in zip(rect, scale, strict=True)]
                    items.append({"type": "text", "page_idx": number - 1, "bbox": bbox, "text": block[4].strip()})
    return items


def _figure_labels(blocks: list[Block], pictures: list[Image], regions: list[Region]) -> list[Block]:
    """Keep labels inside a detected figure searchable without duplicating them as paragraphs."""
    for i, picture in enumerate(pictures):
        box = pymupdf.Rect(picture.bbox)
        match = match_region(box, regions, "image")
        if match is None or regions[match].label not in {"image", "chart"}:
            continue
        if (box & regions[match].box).get_area() < box.get_area() * 0.65:
            continue
        labels = []
        outside = []
        for block in blocks:
            rect = pymupdf.Rect(block.bbox) if block.bbox else pymupdf.Rect()
            if block.kind == "text" and (box & rect).get_area() > 0.8 * rect.get_area():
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
        if region.label != "table" or region.score < 0.7:
            continue
        members = {}
        for i, block in enumerate(blocks):
            if not block.bbox:
                continue
            rect = pymupdf.Rect(block.bbox)
            common = (rect & region.box).get_area()
            if isinstance(block, Table) and common > 0:
                break
            if common > 0.8 * rect.get_area():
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
    if re.fullmatch(r"\(?\s*(?:19|20)\d{2}\s*=\s*100\s*\)?", key):
        return True
    if re.search(r"[=≈≠≤≥∫√∑∏∞×÷+^]", key):
        return False
    return len(re.findall(r"[\u0621-\u064a]{2,}|[a-z]{3,}", key)) >= 3


def _math_blocks(
    page: pymupdf.Page, blocks: list[Block], regions: list[Region], images: bool, vision: VisionReader | None
) -> list[Block]:
    n = page.number + 1
    formulas = []
    for region in regions:
        if region.label not in {"display_formula", "inline_formula"}:
            continue
        box = region.box
        if any(
            b.bbox and b.kind == "table" and (box & pymupdf.Rect(b.bbox)).get_area() > box.get_area() * 0.5
            for b in blocks
        ):
            continue
        members = [
            b
            for b in blocks
            if b.kind == "text"
            and b.bbox
            and (pymupdf.Rect(b.bbox) & box).get_area() > 0.8 * pymupdf.Rect(b.bbox).get_area()
        ]
        if region.label == "inline_formula" and not members:
            continue
        candidate = " ".join(b.text for b in members) or page.get_text(clip=box * page.derotation_matrix)
        if _prose_or_index(candidate):
            continue
        data = _crop(page, box).tobytes("png") if images or vision else b""
        latex = vision.recognize(data, "formula") if vision else ""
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


def _page_result(
    page: pymupdf.Page,
    units: list[dict],
    status: str,
    images: bool,
    regions: list[Region],
    vision: VisionReader | None = None,
    formula_enable: bool = True,
) -> Page:
    number = page.number + 1
    blocks = []
    turned = any(u["extractionMethod"].startswith("realsoft-sideways") for u in units)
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
                        angle = 270 if sum(s["dir"][1] for s in page.get_texttrace()) > 0 else 90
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
        chapter = bool(len(key) < 400 and len(re.findall(r"\d", key)) < 12 and re.search(r"\b(?:chapter|الفصل)\b", key))
        if chapter:
            regions = [r for r in regions if r.label not in {"chart", "image", "display_formula", "inline_formula"}]
            blocks = [
                replace(b, role="paragraph_title") if re.search(r"\b(?:chapter|الفصل)\b", search_key(b.text)) else b
                for b in blocks
            ]
    if regions and not turned:
        blocks = _recover_grids(page, blocks, regions, images)
        if vision:
            for region in regions:
                if region.label != "table" or region.score < 0.8:
                    continue
                box = region.box
                if any(isinstance(b, Table) and b.bbox and (box & pymupdf.Rect(b.bbox)).get_area() > 0 for b in blocks):
                    continue
                crop = _crop(page, box).tobytes("png")
                rows = _cells(vision.recognize(crop, "table"))
                if len(rows) < 2 or len(rows[0]) < 2:
                    continue
                # Keep OCR candidates separate. No native source text is replaced.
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
            blocks = _figure_labels(blocks, pictures, regions)
            if turned:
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
                label = "header" if regions[match].box.y0 < page.rect.height * 0.15 else "text"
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
        if not turned:
            matched = [blocks[i] for i, _ in sorted(matches, key=lambda pair: pair[1])]
            for (i, _), block in zip(matches, matched, strict=True):
                blocks[i] = block
            blocks = _ordered(
                [(b.bbox, b.text if b.kind == "text" else "", b) for b in blocks],
                page.rect.width,
                keep_model_order=True,
            )
    blocks = _reading_flow(blocks)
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
            raise ValueError("Page range outside the document")
        ranges.append((start, end))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = merged[-1][0], max(merged[-1][1], end)
        else:
            merged.append((start, end))
    return merged


_pdf_lock = RLock()
_session: ContextVar[dict | None] = ContextVar("realsoft_session", default=None)
Source = str | Path | bytes | BinaryIO


def parse(
    path: Source,
    *,
    file_suffix: str = "",
    split_long_pages: bool = False,
    preserve_styles: bool = False,
    page_range: str = "",
    layout_pages: str = "",
    ocr_mode: Literal["auto", "txt", "ocr"] = "auto",
    tier: Literal["flash", "basic", "standard", "advanced"] = "flash",
    image_analysis: bool = True,
    formula_enable: bool = True,
    vision: VisionReader | None = None,
    batch_size: int = 20,
    config: Path | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    on_vision_progress: Callable[[int, int], None] | None = None,
) -> ParseResult:
    """Return page text in reading order. Report completed and selected page counts."""
    if tier not in {"flash", "basic", "standard", "advanced"} or ocr_mode not in {"auto", "txt", "ocr"}:
        raise ValueError("Use flash, basic, standard or advanced parsing with auto, txt or ocr mode")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    with TemporaryDirectory(prefix="realsoft-pages-") as scratch:
        suffix = file_suffix.lower().lstrip(".")
        if suffix and not re.fullmatch("[a-z0-9]{1,12}", suffix):
            raise ValueError("Invalid file suffix")
        if isinstance(path, (str, Path)):
            source = Path(path)
        else:
            data = path if isinstance(path, bytes) else path.read()
            suffix = suffix or Path(str(getattr(path, "name", ""))).suffix.lower().lstrip(".")
            if not suffix:
                if data.startswith(b"%PDF-"):
                    suffix = "pdf"
                elif data.startswith(b"PK"):
                    raise ValueError("Specify file_suffix for archives")
                else:
                    from io import BytesIO

                    from PIL import Image as Raster

                    with Raster.open(BytesIO(data)) as image:
                        suffix = image.format.lower()
            if not re.fullmatch("[a-z0-9]{1,12}", suffix):
                raise ValueError("Invalid file suffix")
            source = Path(scratch) / ("input." + suffix)
            source.write_bytes(data)
        suffix = suffix or source.suffix.lower().lstrip(".")
        with source.open("rb") as stream:
            identity = hashlib.file_digest(stream, "sha256").hexdigest()
        if suffix in FORMATS:
            pages = read_document(source, suffix, image_analysis)
            selected = [p for a, z in _ranges(page_range, len(pages)) for p in pages[a - 1 : z]]
            if on_progress:
                on_progress(len(selected), len(selected))
            return ParseResult(selected, len(pages), tier, "native", suffix, identity)
        with _pdf_lock, use_pdf_runtime(config):
            from .access import prepare_pages

            source, origins = prepare_pages(source, Path(scratch), split_long_pages)
            with pymupdf.open(source) as pdf:
                source_title = ((pdf.metadata or {}).get("title") or "").strip()
                result = _parse_pages(
                    source,
                    pdf,
                    page_range,
                    tier,
                    ocr_mode,
                    image_analysis,
                    formula_enable,
                    vision,
                    batch_size,
                    layout_pages,
                    preserve_styles,
                    on_progress,
                    on_vision_progress,
                    identity,
                )
            return replace(
                result, file_suffix=suffix or "pdf", document_id=identity, page_sources=origins, source_title=source_title
            )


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
        if any(ch in text for ch in "�∫∏∑√≈≠±") or len(text.strip()) < 3:
            return True
        box = pymupdf.Rect(locator["bbox"])
        if box.is_empty:
            return True
        boxes.append(box)
    if len(boxes) > 120:
        return True
    for i, b in enumerate(boxes):
        if any(min(b.y1, r.y1) - max(b.y0, r.y0) > 0.3 * min(b.height, r.height) for r in boxes[:i]):
            return True
    if len(boxes) > 3 and sum(b.width < 0.24 * page.rect.width for b in boxes) > len(boxes) / 3:
        return True
    return len(page.get_cdrawings()) > 10


def _parse_pages(
    source: Path,
    pdf: pymupdf.Document,
    page_range: str,
    tier: str,
    ocr_mode: str,
    image_analysis: bool,
    formula_enable: bool,
    vision: VisionReader | None,
    batch_size: int,
    layout_pages: str,
    preserve_styles: bool = False,
    on_progress: Callable[[int, int], None] | None = None,
    on_vision_progress: Callable[[int, int], None] | None = None,
    document_id: str = "",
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
    automatic_layout = layout_pages.strip().lower() == "auto" or (
        not layout_pages.strip() and tier == "flash" and ocr_mode == "auto"
    )
    layout_ranges = _ranges("" if automatic_layout else layout_pages, total)
    runtime = load_pdf_runtime()
    assets = runtime.local_model_dir
    cache = _session.get()
    models = cache if cache is not None else {}
    has_layout = bool(assets and all((Path(assets) / f).is_file() for f in ("layout.onnx", "layout.yml")))
    if tier in {"basic", "standard", "advanced"} and not has_layout:
        raise ValueError("This tier requires layout.onnx and layout.yml in local.modelDirectory")
    if tier in {"standard", "advanced"} and vision is None:
        if ("vision", runtime) not in models:
            models["vision", runtime] = VisionReader(Path(assets) / "vision", device=runtime.vision_device)
        vision = models["vision", runtime]
    for start, end in ((i, min(i + batch_size - 1, b)) for a, b in ranges for i in range(a, b + 1, batch_size)):
        if ocr_mode == "ocr":
            from .recovery import extract_local

            result = extract_local(source, list(range(start, end + 1)), force_ocr=True)
        elif ocr_mode == "auto":
            result = extract_pdf_document(source, start_page=start, max_pages=end - start + 1)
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
            plan = processing.get(number, {"route": "forced_ocr" if ocr_mode == "ocr" else "native"})
            use_layout = (
                has_layout
                and plan["route"] != "blank"
                and any(a <= number <= b for a, b in layout_ranges)
                and (not automatic_layout or _needs_layout(page, row["status"], by_page.get(number, [])))
            )
            regions = []
            if use_layout and assets:
                if ("layout", runtime) not in models:
                    models["layout", runtime] = Layout(Path(assets))
                layout = models["layout", runtime]
                regions = layout.detailed(page) if tier == "advanced" else layout.regions(page)
            if image_analysis:
                plots[number] = detect_plots(page)
                regions = plot_regions(regions, plots[number])
            pages.append(
                _page_result(
                    page, by_page.get(number, []), row["status"], image_analysis, regions, vision, formula_enable
                )
            )
            pages[-1] = replace(pages[-1], processing={**plan, "layout": use_layout})
            if preserve_styles:
                pages[-1] = native_styles(page, pages[-1])
            if image_analysis:
                verify_panels(page, pages[-1], pages[-2] if len(pages) > 1 else None)
            if on_progress:
                on_progress(len(pages), selected_count)
    for i, page in enumerate(pages):
        for j, chart in enumerate(page.blocks):
            if not isinstance(chart, Image) or chart.role != "chart":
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
                if (plot.box & pymupdf.Rect(chart.bbox)).get_area() > 0.8 * plot.box.get_area()
            ]
            rows, sources, details = [], [], {}
            if len(matches) == 1:
                plot = matches[0]
                plot.reconcile(tables)
                rows, sources, details = plot.exact, plot.sources, plot.metadata()
            if not rows and vision and tier != "advanced" and not details.get("series"):
                rows = _cells(vision.recognize(chart.data, "chart"))
            page.blocks[j] = replace(chart, visual_rows=rows, source_tables=sources, chart_data=details)
        reconcile_pie_frames(page)
    result = ParseResult(mark_running_text(pages), total, tier, ocr_mode, document_id=document_id)
    if tier == "advanced" and image_analysis and vision is not None:
        # Defer retries until cross-page tables, chart sources and arithmetic
        # have been checked. Avoid a second call for vision-only tables.
        evidence = result.pre_ingest(extract_sentences=False, extract_table_facts=False, build_index=False)
        locators = [
            t["locator"] for t in [*evidence.tables, *evidence.figures]
            if t.get("requires_review") and t["role"] in {"table", "chart"}
            and ":vision-table:" not in t["locator"]
        ]
        if locators:
            reviews = evidence.vision_candidates(vision, locators=locators, limit=len(locators),
                                                 on_progress=on_vision_progress)
            # Bind suggestions to the region, leaving navigation to the export.
            for review in reviews:
                review.pop("citation", None)
            result = replace(result, vision_reviews=tuple(reviews))
    return result


class DocumentParser:
    """Reuse local layout and visual models across files until close()."""

    def __init__(self, **options: Any) -> None:
        self._options = options
        self._models: dict | None = {}

    def parse(self, path: Source, **overrides: Any) -> ParseResult:
        with _pdf_lock:
            if self._models is None:
                raise RuntimeError("Closed document parser")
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
            raise RuntimeError("Closed document parser")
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
                and abs(result[-1].bbox[3] - block.bbox[1]) < 18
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
                if -8 <= b[1] - a[3] <= 5 and abs(b[2] - a[2]) <= 24 and b[0] >= a[0] - 4:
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
                    if b.text == item.text and b.bbox and abs(item.bbox[1] - b.bbox[1]) < 6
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
            and table.bbox[1] <= line.bbox[1] < table.bbox[1] + 0.25 * (table.bbox[3] - table.bbox[1])
            and len(line.text) < 150
            and re.search(r"\b(?:Mn\.|R\.\s*O\b|ر\.\s*ع\b|الوزن\b|الوحدة\b|Units?\b)", line.text, re.I)
        ):
            result[i], result[i + 1] = replace(line, role="unit"), table
    charts = [(i, b) for i, b in enumerate(result) if b.role == "chart" and b.bbox]
    if len(charts) > 1 and any(re.search(r"[\u0621-\u064a]", b.text) for _, b in charts):
        rows = []
        for _, item in sorted(charts, key=lambda pair: pair[1].bbox[1]):
            if not rows or item.bbox[1] - rows[-1][0].bbox[1] > 0.20 * (item.bbox[3] - item.bbox[1]):
                rows.append([])
            rows[-1].append(item)
        ordered = [item for row in rows for item in sorted(row, key=lambda b: -b.bbox[0])]
        for (i, _), item in zip(charts, ordered, strict=True):
            result[i] = item
    return result
