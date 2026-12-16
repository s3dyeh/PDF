"""Extract ordered PDF evidence with explicit page coverage."""

from __future__ import annotations

import re
import unicodedata
from contextlib import ExitStack
from importlib.metadata import version
from typing import TYPE_CHECKING, Literal

from . import scan
from .arabic_copy import extraction_source
from .book import column_divider
from .charts import chart_evidence
from .ligatures import restore_arabic_blocks
from .lists import (
    is_decorative_list_frame,
    link_pdf_list_items,
    tagged_list_items,
)
from .notes import attach_table_note_locators
from .outline import PdfDocumentOutline
from .rtl import restore_arabic_table_order
from .runtime import load_pdf_runtime
from .sideways import insert_sideways, read_sideways
from .tables import (
    Bounds,
    PdfGrid,
    StatisticalGrid,
    _display_words,
    align_native_merged_headers,
    align_statistical_bands,
    repair_statistical_grids,
)

OCR_MIN_DPI = scan.MIN_DPI
PARALLEL_COLUMN_MIN_BLOCKS = 2

if TYPE_CHECKING:
    from pathlib import Path

    from pdfplumber.page import Page as PlumberPage
    from pymupdf import Document, Matrix, Page

    from .lists import TaggedListItem

MAX_RENDERED_PAGE_BYTES = 1_200_000
MAX_RENDERED_PAGE_EDGE = scan.MAX_EDGE
MIN_SCAN_AREA_FRACTION = 0.60
MAX_SCAN_OVERLAY_CHARACTERS = 120
_ARABIC_PRESENTATION_FORMS = re.compile(r"[\ufb50-\ufdff\ufe80-\ufefc]+")
_GARBLED_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]")
_PDFPLUMBER_UNMAPPED_CID = re.compile(r"\(cid:[0-9]+\)")
PdfExtractionProfile = Literal["standard", "layout"]


def extract_pdf(
    path: Path,
    max_pages: int | None = None,
    start_page: int = 1,
    *,
    profile: PdfExtractionProfile = "layout",
    allow_ocr: bool = True,
) -> dict:
    import pymupdf

    with extraction_source(path, start_page, max_pages) as prepared, ExitStack() as stack:
        original = stack.enter_context(pymupdf.open(path)) if prepared != path else None
        return _extract_native(prepared, max_pages, start_page, profile, allow_ocr, original)


def _extract_native(
    path: Path,
    max_pages: int | None,
    start_page: int,
    profile: PdfExtractionProfile,
    allow_ocr: bool,
    original: Document | None = None,
) -> dict:
    try:
        from pypdf import PasswordType, PdfReader
    except ImportError as exc:
        raise RuntimeError("pypdfMissing") from exc

    parser_versions = {name: version(name) for name in ("pypdf", "pdfplumber", "pymupdf")}
    from . import __version__

    parser_versions["realsoft-pdf"] = __version__
    parser_versions["pdf-extraction-pipeline"] = "builtin-v1"
    parser_versions["pdf-arabic-reading-order"] = "positioned-bidi-runs-v3"
    parser_versions["pdf-vector-charts"] = "axes-and-sectors-v1"
    parser_versions["pdf-embedded-fonts"] = "embedded-unicode-and-outlines-v1"
    parser_versions["pdf-native-extraction"] = "pymupdf-strict-v2"
    parser_versions["pdf-arabic-ligatures"] = "cmap-and-native-clusters-v2"
    parser_versions["arabic-presentation-forms"] = "nfkc-v1"
    parser_versions["pdf-visible-page"] = "cropbox-v1"
    parser_versions["pdf-scan-coverage"] = "selective-regions-v3"
    parser_versions["pdf-table-headers"] = "merged-physical-columns-v2"
    parser_versions["pdf-table-arabic-order"] = "visual-glyphs-v2"
    parser_versions["pdf-table-unmapped-glyphs"] = "pdfplumber-cid-region-v1"
    parser_versions["pdf-statistical-table-alignment"] = "positioned-native-columns-v6"
    parser_versions["pdf-table-note-locators"] = "visual-nearest-grid-v2"
    parser_versions["pdf-native-lists"] = "tagged-block-geometry-v1"
    parser_versions["pdf-document-outline"] = "source-outline-folio-v1"
    parser_versions["pdf-encoding-quality"] = "garbled-text-coverage-v1"
    if profile == "layout":
        parser_versions["pdf-reading-order"] = "two-column-v2"
    runtime = load_pdf_runtime()
    tessdata = runtime.tessdata_dir
    ocr_revision = runtime.ocr_revision
    if tessdata and ocr_revision:
        parser_versions["tesseract-ara-eng"] = ocr_revision
    import pymupdf

    # Unmapped glyphs must stay visible to the coverage check as U+FFFD.
    native_block_flags = pymupdf.TEXTFLAGS_BLOCKS & ~pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE
    units: list[dict] = []
    outcomes: list[dict] = []
    processing: list[dict] = []
    with path.open("rb") as source, PdfReader(source) as reader, pymupdf.open(path) as document:
        if reader.is_encrypted and reader.decrypt("") == PasswordType.NOT_DECRYPTED:
            return {
                "ok": False,
                "error": "encryptedPdf",
                "units": [],
                "parserVersions": parser_versions,
                "needsVlmPages": [],
            }

        total_pages = len(reader.pages)
        if start_page < 1 or (max_pages is not None and max_pages < 1):
            return {"ok": False, "error": "invalidPageRange"}
        stop = total_pages if max_pages is None else min(total_pages, start_page + max_pages - 1)
        if start_page > total_pages:
            return {"ok": False, "error": "invalidPageRange"}

        outline = PdfDocumentOutline(document)
        tables, garbled_table_pages, table_coverage, tagged_lists = _extract_tables(
            path, range(start_page, stop + 1), document
        )
        pages = range(start_page - 1, stop)
        for index in pages:
            number = index + 1
            page_tables = tables.get(number, [])
            garbled_text = number in garbled_table_pages
            blocks = []
            page = None
            try:
                page = document.load_page(index)
                page_tables, chart_units = chart_evidence(page, tables)
                text_page = page.get_textpage(flags=native_block_flags)
                native_blocks = page.get_text("blocks", sort=True, textpage=text_page)
                # A font repair can change block segmentation. Retain the source
                # only for a one-to-one match by physical block number and box.
                source_blocks = native_blocks
                if original is not None:
                    try:
                        source_blocks = original[index].get_text("blocks", flags=native_block_flags)
                    except (RuntimeError, ValueError):
                        source_blocks = []
                originals = {(b[5], b[:4]): b[4] for b in source_blocks if b[6] == 0}
                arabic_blocks = restore_arabic_blocks(page, text_page, native_blocks)
                covered_tables = table_coverage.get(number, [])
                lines_by_block = {b["number"]: b["lines"] for b in text_page.extractDICT()["blocks"] if "lines" in b}
                turned = {
                    i
                    for i, lines in lines_by_block.items()
                    if lines and all(abs(line["dir"][1]) > 0.99 for line in lines)
                }
                sideways = read_sideways(page, None) if turned and len(turned) >= len(lines_by_block) * 0.5 else None
                if sideways is not None:
                    # Fragments of a turned grid must never be published as unrelated rows.
                    page_tables = []
                    covered_tables = []
                    garbled_text = not sideways
                for block_index, block in enumerate(native_blocks):
                    is_sideways = sideways is not None and block[5] in turned
                    if is_sideways and sideways:
                        continue
                    bounds = list(block[:4])
                    if block[6] != 0 or (
                        covered_tables
                        and _inside_table(list(pymupdf.Rect(bounds) * page.rotation_matrix), covered_tables)
                    ):
                        continue
                    repaired_lines = arabic_blocks.get(block[5])
                    original_text = originals.get((block[5], block[:4]))
                    text = "\n".join(v for v in repaired_lines if v.strip()) if repaired_lines else block[4]
                    method = "realsoft-rtl" if text.strip() != block[4].strip() else "pymupdf"
                    if page_tables and block[5] in lines_by_block:
                        text, reduced = _outside_table_lines(
                            text,
                            lines_by_block[block[5]],
                            page_tables,
                            page.rotation_matrix,
                            covered_tables,
                            repaired_lines,
                        )
                        if not text.strip():
                            continue
                        if reduced:
                            bounds = reduced
                            original_text = None
                    if _GARBLED_TEXT.search(text):
                        original_text = None
                        garbled_text = True
                        # A broken font map can substitute controls for visible glyphs.
                        # Keep readable lines without guessing the missing characters.
                        text = "\n".join("" if _GARBLED_TEXT.search(line) else line for line in text.split("\n"))
                    text = _flow_text(text)
                    if not _readable(text):
                        continue
                    lines = lines_by_block.get(block[5], [])
                    first, sep, tail = text.partition("\n")
                    if (
                        sep
                        and len(lines) > 1
                        and len(first) < 60
                        and re.search(r"[\u0621-\u064a]", first)
                        and not page.rotation
                        and not page_tables
                        and first[0] not in "•-"
                        and lines[0]["bbox"][2] - lines[0]["bbox"][0] < 0.65 * (bounds[2] - bounds[0])
                        and lines[1]["bbox"][1] > lines[0]["bbox"][1] + 5
                        and lines[0]["spans"][0].get("color") != lines[1]["spans"][0].get("color")
                    ):
                        heading = _unit(
                            f"pdf-block-{index}-{block_index}-title",
                            f"page:{number}:block:{block_index}:title",
                            first,
                            extraction_method=method,
                            page=number,
                            bounds=list(lines[0]["bbox"]),
                        )
                        heading["locatorJson"]["kind"] = "paragraph_title"
                        blocks.append(heading)
                        bounds[1] = lines[1]["bbox"][1]
                        text = tail
                        original_text = None
                    blocks.append(
                        _unit(
                            f"pdf-block-{index}-{block_index}",
                            f"page:{number}:sideways-part:{block_index}"
                            if is_sideways
                            else f"page:{number}:block:{block_index}",
                            text,
                            extraction_method=method,
                            page=number,
                            bounds=bounds,
                        )
                    )
                    if original_text and not is_sideways and re.search(r"[ء-ي]", text):
                        blocks[-1]["originalText"] = original_text
            except (RuntimeError, ValueError, IndexError) as exc:
                raise RuntimeError("pdfNativeExtractionFailed") from exc
            if page is not None:
                attach_table_note_locators(page_tables, blocks, page.rotation_matrix)
                link_pdf_list_items(blocks, tagged_lists.get(number, []), page.rotation_matrix)
            page_units = blocks + page_tables + chart_units
            needs_scan_ocr = not sideways and (
                not page_units or (page is not None and not page_tables and _has_scan_with_overlay(page, blocks))
            )
            status, report = _process_page(
                page,
                number,
                page_units,
                needs_scan_ocr,
                garbled_text,
                sideways is not None,
                allow_ocr,
                tessdata if ocr_revision else None,
            )
            processing.append(report)
            outline_context = outline.context_at(number)
            if outline_context:
                for unit in page_units + (sideways or []):
                    unit["locatorJson"].update(outline_context)
            for entry in outline.anchors_at(number):
                anchor = _unit(
                    f"pdf-outline-{number}-{entry.ordinal}",
                    entry.locator,
                    entry.title,
                    extraction_method="pdf-outline",
                    page=number,
                    bounds=list(entry.bounds) if entry.bounds is not None else None,
                )
                anchor["locatorJson"].update({"kind": entry.kind, "outlineDepth": entry.depth})
                page_units.append(anchor)
            if profile == "layout" and page is not None:
                page_units = _ordered(
                    [(_display_box(u, page.rotation_matrix), u["textContent"], u) for u in page_units], page.rect.width
                )
            else:
                page_units.sort(key=lambda unit: unit["locatorJson"].get("bbox", [0, 0])[:2][::-1])
            units.extend(insert_sideways(page_units, sideways or []))
            outcomes.append({"page": number, "status": status})
    return {
        "ok": True,
        "units": units,
        "parserVersions": parser_versions,
        "needsVlmPages": [item["page"] for item in outcomes if item["status"] == "needs_ocr"],
        "pageCount": len(outcomes),
        "pageProcessing": processing,
        "coverage": {"totalPages": total_pages, "pages": outcomes},
    }


def _process_page(
    page: Page,
    number: int,
    units: list[dict],
    needs_scan: bool,
    damaged: bool,
    sideways: bool,
    allow_ocr: bool,
    tessdata: str | None,
) -> tuple[str, dict]:
    from pymupdf import Rect

    status = "needs_ocr" if needs_scan or damaged else "extracted"
    report = {"page": number, "route": "native", "attempts": 0, "issues": []}
    if sideways:
        report["route"] = "sideways"
        return status, report
    if (
        not units
        and not damaged
        and not page.get_bboxlog()
        and not page.first_annot
        and not page.read_contents().strip()
    ):
        # Keep the legacy wire status. The Python Page API exposes blank.
        report["route"] = "blank"
        return status, report
    if damaged:
        report["route"] = "damaged_text"
    elif needs_scan:
        report["route"] = "overlay" if units else "scan"
    elif any("cells" in u["locatorJson"] for u in units):
        report["route"] = "table"
    elif any(u["locatorJson"].get("kind") == "chart" for u in units):
        report["route"] = "chart"
    if not allow_ocr:
        return status, report
    if not needs_scan and not damaged:
        occupied = []
        for unit in units:
            meta = unit["locatorJson"]
            if meta.get("bbox"):
                rect = Rect(meta["bbox"])
                occupied.append(rect * page.derotation_matrix if "cells" in meta else rect)
        panels = scan.text_panels(page, occupied)
        if not panels:
            return status, report
        report["route"] = "mixed"
        lines = scan.read_panels(page, panels, tessdata, report)
        for i, (text, box) in enumerate(lines):
            if not _readable(text):
                report["issues"].append("region_unreadable")
                continue
            units.append(
                _unit(
                    f"pdf-region-{number}-{i}",
                    f"page:{number}:region:{i}",
                    text,
                    extraction_method="tesseract-region",
                    page=number,
                    bounds=list(box),
                )
            )
        return ("needs_ocr" if report["issues"] else "ocr_extracted"), report
    if not needs_scan or not tessdata:
        return status, report

    native = {_text_identity(scan.space_arabic_digits(u["textContent"])) for u in units}
    bounds = [u["locatorJson"]["bbox"] for u in units if u["locatorJson"].get("bbox")]
    with scan.upright(page) as original:
        for dpi in scan.resolutions(original.rect):
            report["attempts"] += 1
            candidates = _ocr_blocks(original, number, tessdata, native_bounds=bounds, dpi=dpi)
            recovered = []
            for unit in candidates:
                text = scan.space_arabic_digits(unit["textContent"])
                if _text_identity(text) in native or not _readable(text):
                    continue
                box = Rect(unit["locatorJson"]["bbox"])
                if box.is_empty or (box & original.rect).get_area() < 0.95 * box.get_area():
                    continue
                unit["textContent"] = text
                recovered.append(unit)
            if recovered:
                units.extend(recovered)
                return ("needs_ocr" if damaged else "ocr_extracted"), report
    report["issues"].append("scan_empty" if report["attempts"] else "scan_too_large")
    return status, report


def _display_box(unit: dict, rotation: Matrix) -> tuple[float, ...] | None:
    from pymupdf import Rect

    metadata = unit["locatorJson"]
    bounds = metadata.get("bbox")
    if not bounds:
        return None
    # Table detection already uses the visible page. Native text and OCR do not.
    return tuple(bounds) if "cells" in metadata else tuple(Rect(bounds) * rotation)


def _ordered(items: list, width: float, *, keep_model_order: bool = False) -> list:
    """Read top to bottom, separating parallel columns between full-width items."""

    def key(item: tuple) -> tuple[float, float]:
        box = item[0]
        return (box[1], box[0]) if box else (0.0, 0.0)

    if not keep_model_order:
        items = sorted(items, key=key)
    middle = column_divider(width, ((box, text) for box, text, _ in items))
    ordered = []
    section = []

    def flush() -> None:
        if not section:
            return
        left = [x for x in section if x[0][2] <= middle]
        right = [x for x in section if x[0][0] >= middle]
        if min(len(left), len(right)) >= PARALLEL_COLUMN_MIN_BLOCKS:
            tops = [min(item[0][1] for item in column) for column in (left, right)]
            bottoms = [max(item[0][3] for item in column) for column in (left, right)]
            if min(bottoms) - max(tops) >= 0.5 * min(b - t for b, t in zip(bottoms, tops, strict=True)):

                def arabic_column(column: list) -> bool:
                    scripts = [unicodedata.bidirectional(c) for _, text, _ in column for c in text]
                    rtl = sum(d in {"AL", "R"} for d in scripts)
                    return rtl > 0 and rtl > scripts.count("L")

                if arabic_column(right) or arabic_column(left):
                    ordered.extend(sorted(right, key=key) + sorted(left, key=key))
                else:
                    ordered.extend(section if keep_model_order else left + right)
                section.clear()
                return
        ordered.extend(section)
        section.clear()

    for item in items:
        box = item[0]
        if box and (box[2] <= middle or box[0] >= middle):
            section.append(item)
        else:
            flush()
            ordered.append(item)
    flush()
    return [item[2] for item in ordered]


_YEAR = r"(?:19|20|١٩|٢٠|۱۹|۲۰)\d{2}"
_NOTE = r"(?:[(⁽][0-9٠-٩۰-۹⁰¹²³⁴⁵⁶⁷⁸⁹]{1,2}[)⁾]|[⁰¹²³⁴⁵⁶⁷⁸⁹]{1,2})"
_YEAR_NOTE = re.compile(rf"({_YEAR})\s*({_NOTE})|({_NOTE})\s*({_YEAR})")


def _table_text(text: str) -> str:
    """Keep a raised year note attached to its year in either writing direction."""
    text = _normalize_presentation_forms(text.strip())
    match = _YEAR_NOTE.fullmatch(text)
    if not match:
        return text
    year = match[1] or match[4]
    note = unicodedata.normalize("NFKC", match[2] or match[3]).strip("()")
    return year + "⁽" + "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[unicodedata.decimal(c)] for c in note) + "⁾"


def _flow_text(text: str) -> str:
    """Normalize line edges after matching source lines against table bounds."""
    text = "\n".join(line.strip() for line in text.splitlines()).strip()
    text = re.sub(r"(?m)^([•▪●])\s*", r"\1 ", text)
    text = re.sub(r"(?m)^([.،]?)([%٪])(\d+(?:[.٫]\d+)?)$", r"\3\2\1", text)
    text = re.sub(r"(?m)^\)([A-Z][A-Z.]{1,12})\($", r"(\1)", text)
    text = re.sub(r"(?m)^([12]) ([09]) (\d) (\d)$", r"\1\2\3\4", text)
    text = re.sub(r"(?m)^(\d+)\s*\n-\s*([^\n]+)", r"\1 - \2", text)
    text = re.sub(r"(?m)^\( +(?=[¹²³⁴⁵⁶⁷⁸⁹])", "(", text)
    text = re.sub(r"(?m)(?<=\S) +(،|,)(?= )", r"\1", text)
    text = _normalize_presentation_forms(text)
    text = re.sub(r"(?m)^\(([⁰¹²³⁴⁵⁶⁷⁸⁹]+) ([A-Za-z]+)\)(?= |$)", r"⁽\1⁾ \2", text)
    text = re.sub(r"(?m)^\(([⁰¹²³⁴⁵⁶⁷⁸⁹]+)\)(?= )", r"⁽\1⁾", text)
    if re.search(r"[ء-ي]", text):
        text = re.sub(r"(?<=[ء-غف-يً-ْ])ـ+(?=[ء-غف-يً-ْ])", "", text)
        text = re.sub(r"(?<=[ء-غف-ي])(?=[A-Za-z])|(?<=[A-Za-z])(?=[ء-غف-ي])", " ", text)
        text = re.sub(r"(?m)^\(\n([ء-ي ]+)\n\)$", r"(\1)", text)
        text = re.sub(r"(?<=[ء-ي]) *\n *(?=\([ء-ي ]+\))", " ", text)
        text = re.sub(
            r"(?m)^([ء-ي]{2,12})\n([A-Za-z]+:- [^\n]+)\n-:\n([ء-ي][^\n]+)\n(و[ء-ي][^\n]+)$", r"\1: \3 \4\n\2", text
        )
    return text


def _readable(text: str) -> bool:
    return not _GARBLED_TEXT.search(text) and any(char.isalnum() for char in text)


def _has_scan_with_overlay(page: Page, units: list[dict]) -> bool:
    from pymupdf import Rect

    # Headers, page numbers, or stamps can be native text on otherwise scanned pages.
    native_size = sum(len("".join(unit["textContent"].split())) for unit in units)
    if native_size > MAX_SCAN_OVERLAY_CHARACTERS:
        # Long running headers alone do not establish that the body is readable.
        height = page.cropbox.height
        if any(
            height * 0.12 < (b[1] + b[3]) / 2 < height * 0.88
            for unit in units
            if (b := unit["locatorJson"].get("bbox"))
        ):
            return False

    visible = Rect(0, 0, page.cropbox.width, page.cropbox.height)
    minimum_area = visible.get_area() * MIN_SCAN_AREA_FRACTION
    if minimum_area <= 0:
        return False
    try:
        return any((Rect(image["bbox"]) & visible).get_area() >= minimum_area for image in page.get_image_info())
    except (RuntimeError, ValueError):
        return False


def _text_identity(text: str) -> str:
    return " ".join(text.split()).casefold()


def _normalize_presentation_forms(text: str) -> str:
    return _ARABIC_PRESENTATION_FORMS.sub(lambda match: unicodedata.normalize("NFKC", match[0]), text)


def _ocr_blocks(
    page: Page, number: int, tessdata: str, *, native_bounds: list[list[float]], dpi: int = 200
) -> list[dict]:
    import pymupdf

    longest_edge = max(page.rect.width, page.rect.height)
    if longest_edge <= 0:
        return []
    dpi = min(dpi, int(MAX_RENDERED_PAGE_EDGE * 72 / longest_edge))
    if dpi < OCR_MIN_DPI:
        return []
    flags = pymupdf.TEXTFLAGS_BLOCKS & ~(
        pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE | pymupdf.TEXT_USE_GID_FOR_UNKNOWN_UNICODE
    )
    try:
        with ExitStack() as stack:
            scan = page
            if native_bounds and not any(page.annots(types=[pymupdf.PDF_ANNOT_REDACT])):
                # Native overlays can change how OCR segments the scanned words.
                # Strip only text on a temporary page, retaining images, vectors and page geometry.
                document = stack.enter_context(pymupdf.open())
                document.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
                scan = document[0]
                for bounds in native_bounds:
                    scan.add_redact_annot(bounds, fill=False, cross_out=False)
                scan.apply_redactions(
                    images=pymupdf.PDF_REDACT_IMAGE_NONE,
                    graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                    text=pymupdf.PDF_REDACT_TEXT_REMOVE,
                )
            textpage = scan.get_textpage_ocr(flags=flags, language="ara+eng", dpi=dpi, full=True, tessdata=tessdata)
            blocks = scan.get_text("blocks", textpage=textpage, sort=True)
    except (RuntimeError, ValueError, pymupdf.mupdf.FzErrorLibrary):
        return []
    return [
        _unit(
            f"pdf-ocr-{number}-{index}",
            f"page:{number}:ocr:{index}",
            text.strip(),
            extraction_method="tesseract",
            page=number,
            bounds=list(block[:4]),
        )
        for index, block in enumerate(blocks)
        if block[6] == 0 and _readable(text := str(block[4]))
    ]


def _inside_table(bounds: list[float], coverage: list[Bounds]) -> bool:
    left, top, right, bottom = bounds
    return any(x0 - 1 <= left and y0 - 1 <= top and x1 + 1 >= right and y1 + 1 >= bottom for x0, y0, x1, y1 in coverage)


def _join_continuations(units: list[dict], grids: list[PdfGrid]) -> list[dict]:
    """Join adjacent pieces only when both share the same vertically grouped body column."""
    if len(units) < 2:
        return units
    joined = []
    previous = None
    for unit in units:
        idx = int(unit["locator"].rsplit(":", 1)[1])
        grid = grids[idx] if idx < len(grids) and unit["extractionMethod"] == "pdfplumber" else None
        if previous is not None and grid is not None and _continues_body(previous, grid):
            last = joined[-1]
            offset = len(last["locatorJson"]["cells"])
            for row, col, height, width in unit["locatorJson"].get("cellSpans", []):
                last["locatorJson"].setdefault("cellSpans", []).append([row + offset, col, height, width])
            last["locatorJson"]["bbox"][3] = unit["locatorJson"]["bbox"][3]
            last["locatorJson"]["cells"].extend(unit["locatorJson"]["cells"])
            last["textContent"] += "\n" + unit["textContent"]
        else:
            joined.append(unit)
        previous = grid
    return joined


def _continues_body(first: PdfGrid, second: PdfGrid) -> bool:
    if min(len(first.row_cells), len(second.row_cells)) < 3 or not 0 <= second.bounds[1] - first.bounds[3] <= 4:
        return False
    first_row = first.row_cells[0]
    next_row = second.row_cells[0]
    if len(first_row) < 2 or len(first_row) != len(next_row) or first.cells[0] == second.cells[0]:
        return False
    if any(
        not a or not b or abs(a[0] - b[0]) > 1 or abs(a[2] - b[2]) > 1 for a, b in zip(first_row, next_row, strict=True)
    ):
        return False
    for col, cell in enumerate(next_row):
        # A continued category starts immediately with a tall cell. A new
        # table with its own column headings would start with a header band.
        if cell[3] <= second.row_tops[1] + 1 or first_row[col][3] > first.row_tops[1] + 1:
            continue
        if any(row[col] and row[col][3] > first.row_tops[i + 1] + 1 for i, row in enumerate(first.row_cells[1:-1], 1)):
            return True
    return False


def _outside_table_lines(
    text: str,
    lines: list[dict],
    tables: list[dict],
    rotation: Matrix,
    coverage: list[Bounds],
    repaired: list[str] | None,
) -> tuple[str, list[float] | None]:
    """Keep the caption when the PDF groups it with the first row of a grid."""
    from pymupdf import Rect

    values = repaired or text.strip().splitlines()
    if len(values) != len(lines) or not values:
        return text, None
    kept = []
    union = Rect()
    removed = False
    for value, line in zip(values, lines, strict=True):
        rect = Rect(line["bbox"])
        box = rect * rotation
        key = "".join(_normalize_presentation_forms(value).split())
        if (
            key
            and any((box.tl + box.br) / 2 in Rect(bounds) for bounds in coverage)
            and any(
                (box.tl + box.br) / 2 in Rect(table["locatorJson"]["bbox"])
                and (
                    key in "".join(table["textContent"].replace("|", "").split()) or _inside_table(list(box), coverage)
                )
                for table in tables
            )
        ):
            removed = True
            continue
        if not value.strip():
            # Reordered fragments can be merged onto a previous baseline.
            # Their empty slots still belong to the same original block.
            if repaired:
                union |= rect
            else:
                removed = True
            continue
        kept.append(value)
        union |= rect
    return "\n".join(kept), list(union) if removed else None


def _contains_unmapped_glyph(bounds: Bounds, positions: list[tuple[float, float]]) -> bool:
    left, top, right, bottom = bounds
    return any(left <= x < right and top <= y < bottom for x, y in positions)


def _visible_table_page(page: PlumberPage) -> PlumberPage:
    """Exclude unoutlined glyphs painted in the exact fill of an enclosing colored cell."""
    fills = {}
    for r in page.rects:
        color = r.get("non_stroking_color")
        if r.get("fill") and isinstance(color, tuple) and len(set(color)) > 1:
            fills.setdefault(color, []).append(r)
    if not fills:
        return page

    def visible(item: dict) -> bool:
        if item["object_type"] != "char":
            return True
        color = item.get("non_stroking_color")
        return not isinstance(color, tuple) or not any(
            r["x0"] <= item["x0"]
            and item["x1"] <= r["x1"]
            and r["top"] <= item["top"]
            and item["bottom"] <= r["bottom"]
            for r in fills.get(color, ())
        )

    if any(not visible(c) for c in page.chars):
        return page.filter(visible)
    return page


def _extract_tables(
    path: Path, page_numbers: range, document: Document
) -> tuple[dict[int, list[dict]], set[int], dict[int, list[Bounds]], dict[int, list[TaggedListItem]]]:
    import pdfplumber

    units: dict[int, list[dict]] = {}
    garbled_pages: set[int] = set()
    coverage: dict[int, list[Bounds]] = {}
    tagged: dict[int, list[TaggedListItem]] = {}
    with pdfplumber.open(path, pages=list(page_numbers)) as pdf:
        for original in pdf.pages:
            page = original.crop(original.cropbox, strict=False) if original.cropbox != original.bbox else original
            try:
                page_number = page.page_number
                origin_x, origin_y = page.bbox[:2]
                page = _visible_table_page(page)
                tables = page.find_tables()
                grids = [
                    PdfGrid(
                        table.bbox,
                        tuple(sorted({row.bbox[1] for row in table.rows})),
                        [[cell or "" for cell in row] for row in table.extract() if row],
                        tuple(table.rows[0].cells),
                        tuple(tuple(row.cells) for row in table.rows),
                    )
                    for table in tables
                ]
                if list_items := tagged_list_items(page):
                    tagged[page_number] = list_items
                # PDFPlumber emits an unmapped glyph as one character object. A literal
                # string such as "(cid:123)" drawn by the author has separate glyphs.
                unmapped_glyph_positions = (
                    [
                        ((char["x0"] + char["x1"]) / 2, (char["top"] + char["bottom"]) / 2)
                        for char in page.chars
                        if _PDFPLUMBER_UNMAPPED_CID.fullmatch(char["text"])
                    ]
                    if grids
                    else []
                )
                repaired_by_index: dict[int, list[StatisticalGrid]] = {}
                positioned_words = []
                if grids:
                    fitz_page = document.load_page(page_number - 1)
                    positioned_words = _display_words(fitz_page, (origin_x, origin_y))
                    for t, g in zip(tables, grids, strict=True):
                        if not any(
                            _GARBLED_TEXT.search(v) for row in g.cells for v in row
                        ) and not _contains_unmapped_glyph(g.bounds, unmapped_glyph_positions):
                            restore_arabic_table_order(t, g.cells)
                    for repair in repair_statistical_grids(
                        fitz_page, (origin_x, origin_y), grids, positioned_words=positioned_words
                    ):
                        repaired_by_index.setdefault(repair.grid_indices[0], []).append(repair)
                    repaired_by_index = {
                        index: panels
                        for index, panels in repaired_by_index.items()
                        if not any(
                            _GARBLED_TEXT.search(cell) for repair in panels for row in repair.cells for cell in row
                        )
                    }
                merged_indices = {
                    index
                    for panels in repaired_by_index.values()
                    for panel in panels
                    for index in panel.grid_indices[1:]
                }
                next_table_index = len(grids)
                for table_index, (table, grid) in enumerate(zip(tables, grids, strict=True)):
                    if (
                        table_index in merged_indices
                        or is_decorative_list_frame(grid)
                        or _text_frame(grid, page.width, page.height)
                    ):
                        continue
                    repairs = repaired_by_index.get(table_index, [])
                    method = "pymupdf" if repairs else "pdfplumber"
                    if not repairs:
                        if _contains_unmapped_glyph(grid.bounds, unmapped_glyph_positions) or any(
                            _GARBLED_TEXT.search(cell) for row in grid.cells for cell in row
                        ):
                            garbled_pages.add(page_number)
                            continue
                        # A vertically merged first-row cell can span several header rows.
                        first = next((i for i, row in enumerate(grid.cells) if any(v.strip() for v in row)), 0)
                        # A full-width ruled title can precede the real multi-tier heading.
                        if (
                            first + 2 < len(grid.cells)
                            and len(grid.cells[first]) >= 3
                            and grid.row_cells[first][0]
                            and abs(grid.row_cells[first][0][2] - grid.bounds[2]) < 1
                            and sum(bool(v.strip()) for v in grid.cells[first + 1]) >= 2
                            and any(c and c[3] > grid.row_tops[first + 2] + 1 for c in grid.row_cells[first + 1])
                        ):
                            first += 1
                        header_bottom = max(cell[3] for cell in table.rows[first].cells if cell is not None)
                        header_row_count = sum(
                            any(cell is not None and cell[1] < header_bottom - 0.01 for cell in row.cells)
                            for row in table.rows
                        )
                        native = align_native_merged_headers(table_index, grid, header_row_count, positioned_words)
                        if native and native.cells != grid.cells:
                            method = "pymupdf"
                        repairs = [native or StatisticalGrid((table_index,), grid.bounds, grid.cells, header_row_count)]
                    for part, repair in enumerate(repairs):
                        cells = [[_table_text(cell) for cell in row] for row in repair.cells]
                        body = "\n".join(" | ".join(row) for row in cells if any(row))
                        if not body.strip():
                            continue
                        locator_index = table_index if part == 0 else next_table_index
                        next_table_index += int(part != 0)
                        x0, y0, x1, y1 = repair.bounds
                        units.setdefault(page_number, []).append(
                            _unit(
                                f"pdf-table-{page_number - 1}-{locator_index}",
                                f"page:{page_number}:table:{locator_index}",
                                body,
                                extraction_method=method,
                                page=page_number,
                                bounds=[x0 - origin_x, y0 - origin_y, x1 - origin_x, y1 - origin_y],
                                cells=cells,
                                header_row_count=max(1, repair.header_rows),
                                column_header_paths=repair.column_header_paths,
                            )
                        )
                        if repair.cell_spans:
                            units[page_number][-1]["locatorJson"]["cellSpans"] = repair.cell_spans
                        elif repair.bounds == grid.bounds and (spans := grid.spans(cells)):
                            units[page_number][-1]["locatorJson"]["cellSpans"] = spans
                        covered = (
                            [repair.bounds]
                            if len(repairs) > 1 or repair.cover_contiguous_bounds
                            else [grids[index].bounds for index in repair.grid_indices]
                        )
                        for left, top, right, bottom in covered:
                            coverage.setdefault(page_number, []).append(
                                (
                                    left - origin_x,
                                    top - origin_y,
                                    right - origin_x,
                                    bottom - origin_y,
                                )
                            )
                if page_number in units:
                    aligned = align_statistical_bands(units[page_number], grids, positioned_words)
                    units[page_number] = _join_continuations(aligned, grids)
            finally:
                if page is not original:
                    page.close()
                original.close()  # Release cached layout objects as each page finishes.
    return units, garbled_pages, coverage, tagged


def _text_frame(grid: PdfGrid, width: float, height: float) -> bool:
    """Leave prose inside decorative PDF frames in the normal block reader."""
    if len(grid.cells) > 2 or not grid.cells:
        return False
    x0, y0, x1, y1 = grid.bounds
    if min(x1, width) - max(x0, 0) < 1 or min(y1, height) - max(y0, 0) < 1:
        return True
    lines = [v.strip() for row in grid.cells for v in row if v.strip()]
    if not lines:
        return True
    if x1 - x0 >= 0.95 * width and y1 - y0 >= 0.9 * height:
        visible = [
            [value for value, box in zip(row, boxes) if box and box[0] < width - 1 and box[2] > 1]
            for row, boxes in zip(grid.cells, grid.row_cells)
        ]
        return (
            bool(visible)
            and not any(sum(bool(value.strip()) for value in row) > 2 for row in visible)
            and any(len(v) > 80 for v in lines)
        )
    if all(len(row) == 1 for row in grid.cells):
        return (
            len(grid.cells) == 2 and not grid.cells[0][0].strip() and len(lines) == 1 and not lines[0].isdecimal()
        ) or bool(re.match(r"^(?:notes?|ملاحظة)\s*[:：]", _table_text(lines[0]), re.I))
    return False


def _unit(
    logical_key: str,
    locator: str,
    text: str,
    *,
    extraction_method: str,
    page: int,
    bounds: list[float] | None = None,
    cells: list[list[str]] | None = None,
    header_row_count: int | None = None,
    column_header_paths: list[list[str]] | None = None,
) -> dict:
    metadata: dict[str, object] = {"page": page}
    if bounds is not None:
        metadata["bbox"] = bounds
    if cells is not None:
        metadata["cells"] = cells
        metadata["headerRowCount"] = header_row_count or 1
    if column_header_paths is not None:
        metadata["columnHeaderPaths"] = [[_table_text(label) for label in path] for path in column_header_paths]
    return {
        "logicalKey": logical_key,
        "unitKind": "text_span",
        "locator": locator,
        "locatorKind": "page_bbox" if bounds is not None else "page",
        "locatorJson": metadata,
        "textContent": _normalize_presentation_forms(text),
        "noiseScore": 0.05,
        "completenessScore": 1.0,
        "extractionMethod": extraction_method,
    }


def render_pdf_pages(path: Path, pages: list[int], render_dir: Path) -> dict:
    """Render bounded page PNGs for VLM. Page numbers are caller-supplied."""
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError("pymupdfMissing") from exc

    out: list[dict] = []
    with pymupdf.open(path) as doc:
        if not doc.is_pdf:
            return {"ok": False, "error": "invalidPdf"}
        if doc.needs_pass:
            return {"ok": False, "error": "encryptedPdf"}
        render_dir.mkdir(parents=True, exist_ok=True)
        for page_number in pages:
            index = page_number - 1
            if index < 0 or index >= doc.page_count:
                continue
            png = _render_page(doc.load_page(index))
            if png is None:
                continue
            target = render_dir / f"page-{page_number}.png"
            target.write_bytes(png)
            out.append({"page": page_number, "path": str(target)})
    return {"ok": True, "pages": out}


def _render_page(page: Page) -> bytes | None:
    from pymupdf import Matrix

    rect = page.rect
    if rect.is_empty:
        return None
    # Keep the original scale for ordinary pages and bound the raster before allocating it.
    scale = min(1.5, MAX_RENDERED_PAGE_EDGE / max(rect.width, rect.height))
    for zoom in (scale, scale / 2):
        png = page.get_pixmap(matrix=Matrix(zoom, zoom), alpha=False).tobytes("png")
        if len(png) <= MAX_RENDERED_PAGE_BYTES:
            return png
    return None
