"""Map local S3dyeh PDF blocks to evidence and original page coordinates."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pymupdf
from lxml import html

from . import defaults, usage
from .digits import numeric_literal
from .extract import (
    MAX_RENDERED_PAGE_EDGE,
    MIN_SCAN_AREA_FRACTION,
    _readable,
    _unit,
)
from .ocr_worker import read_page, read_pixmap
from .resources import message
from .runtime import load_pdf_runtime, use_pdf_runtime
from .scan import space_arabic_digits, upright

_MIN_LINE_COVERAGE = 0.8
_MIN_FRAGMENT_OVERLAP = 0.8
_CROP_PREVIEW_DPI = 160

OCR_MIN_DPI = defaults.MIN_OCR_DPI
SPLIT_ABBREVIATION_FRAGMENT_COUNT = 2
BOUNDING_BOX_COORDINATE_COUNT = 4
ABBREVIATION_MAX_LETTERS = 3
NORMALIZED_COORDINATE_SCALE = defaults.COORDINATE_SCALE

if TYPE_CHECKING:
    from collections.abc import Callable

LocalMode = Literal["txt", "ocr"]


class PdfEngineUnavailableError(RuntimeError):
    """The configured local S3dyeh PDF runtime could not start."""


def extract_local(path: Path, requested_pages: list[int], *, force_ocr: bool = False) -> dict[str, Any]:
    """Run the isolated S3dyeh PDF worker on original physical pages."""
    if load_pdf_runtime().arabic_book_enabled:
        return {"ok": False, "error": "local_ocr_disabled"}
    with pymupdf.open(path) as pdf:
        if pdf.needs_pass and not pdf.authenticate(""):
            return {"ok": False, "error": "encryptedPdf"}
        total_pages = len(pdf)
        requested = sorted(set(requested_pages))
        if not requested or requested[0] < 1 or requested[-1] > total_pages:
            return {"ok": False, "error": "invalidPageRange"}
        modes: dict[int, LocalMode] = {}
        scans: list[int] = []
        for number in requested:
            modes[number], is_scan = _page_mode(pdf[number - 1])
            if force_ocr:
                modes[number] = "ocr"
            if is_scan and not force_ocr:
                scans.append(number)
        runtime = load_pdf_runtime()
        tessdata = runtime.tessdata_dir
        ocr_revision = runtime.ocr_revision
        items, versions = _analyze(path, modes)
        per_page: dict[int, list[dict[str, Any]]] = {number: [] for number in requested}
        reports = {
            n: {"page": n, "route": "forced_ocr" if force_ocr else modes[n], "line_retries": 0, "issues": []}
            for n in requested
        }
        unresolved_pages: set[int] = set()
        for item in items:
            index = item.get("page_idx")
            if type(index) is not int or index + 1 not in modes:
                raise ValueError(message("error.s3dyeh_pdf_returned_a_block_outside"))
            page_number = index + 1
            if item.get("type") == "ocr_usage":
                reports[page_number]["ocr_calls"] = item["calls"]
                continue
            if item.get("retried"):
                reports[page_number]["line_retries"] += 1
            if item.get("type") == "ocr_review":
                unresolved_pages.add(page_number)
                reports[page_number]["issues"].append(item.get("issue", "weak_line"))
                continue
            units = per_page[page_number]
            unit = item.get("sideways_unit") or _evidence_unit(
                item, pdf[index], modes[page_number], page_number, len(units)
            )
            if unit is None:
                continue
            if unit["locatorKind"] == "page_bbox":
                units.append(unit)
            else:
                unresolved_pages.add(page_number)
        if (
            scans
            and tessdata
            and ocr_revision
            and all((Path(tessdata) / f"{lang}.traineddata").is_file() for lang in ("ara", "eng"))
        ):
            versions["tesseract-ara-eng"] = ocr_revision
            versions["s3dyeh-ocr-policy"] = "arabic-crop-reread-v1"
            for number in scans:
                regions = per_page[number]
                with upright(pdf[number - 1]) as page, usage.measuring(reports[number].setdefault("ocr_calls", {})):
                    language = _scan_language(regions)
                    reports[number]["ocr_language"] = language
                    lines = (_tesseract_lines(page, tessdata, language) if language != "ara+eng"
                             else _tesseract_lines(page, tessdata))
                    if not lines and language != "ara+eng":
                        lines = _tesseract_lines(page, tessdata)
                    verified = _verify_scan_regions(
                        regions,
                        lines,
                        reread=partial(_reread_scan_crop, page, tessdata=tessdata),
                    )
                    # A dense Arabic book can contain correctly localized lines
                    # that neither engine recognizes with full numeric agreement.
                    # Preserve these readings for review at their real source boxes.
                    if language == "ara" and len(verified) < len(lines) / 2:
                        from .book_ocr import recover_book_lines

                        book = recover_book_lines(page, lines, verified, number)
                        if book is not None and len(book[0]) >= max(6, 2 * len(verified)):
                            verified, reports[number]["arabic_book_ocr"] = book
                            reports[number]["issues"].append("book_lines_require_review")
                            unresolved_pages.add(number)
                per_page[number] = verified
                if len(verified) < len(regions):
                    reports[number]["issues"].append("unverified_regions")
                    unresolved_pages.add(number)

    coverage = []
    units = []
    for number, page_units in per_page.items():
        if not page_units or number in unresolved_pages:
            status = "needs_ocr"
        else:
            status = "ocr_extracted" if modes[number] == "ocr" else "extracted"
        units.extend(page_units)
        coverage.append({"page": number, "status": status})
    return {
        "ok": True,
        "units": units,
        "parserVersions": versions,
        "needsVlmPages": [row["page"] for row in coverage if row["status"] == "needs_ocr"],
        "pageCount": len(coverage),
        "pageProcessing": list(reports.values()),
        "coverage": {"totalPages": total_pages, "pages": coverage},
    }


def _page_mode(page: pymupdf.Page) -> tuple[LocalMode, bool]:
    """Select the parser mode and whether the raster scan needs a second reading."""
    # A glyph ID can masquerade as a valid letter when ToUnicode is incomplete.
    flags = pymupdf.TEXTFLAGS_TEXT & ~(
        pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE | pymupdf.TEXT_USE_GID_FOR_UNKNOWN_UNICODE
    )
    text = page.get_text(flags=flags)
    visible = pymupdf.Rect(0, 0, page.cropbox.width, page.cropbox.height)
    scan_area = visible.get_area() * MIN_SCAN_AREA_FRACTION
    if not text.strip() or any(
        (pymupdf.Rect(image["bbox"]) & visible).get_area() >= scan_area for image in page.get_image_info()
    ):
        return "ocr", True
    # A damaged text layer needs visual recognition, even on a page without a scan.
    return ("txt" if _readable(text) else "ocr"), False


def _scan_language(units: list[dict[str, Any]]) -> str:
    """Choose a script-specific independent read only when the observed prose is dominant."""
    letters = "".join(ch for unit in units for ch in unit.get("textContent", "") if ch.isalpha())
    arabic = sum(unicodedata.bidirectional(ch) == "AL" for ch in letters)
    latin = sum(ch.isascii() for ch in letters)
    if len(letters) >= 30:
        if arabic >= .92 * len(letters):
            return "ara"
        if latin >= .97 * len(letters):
            return "eng"
    return "ara+eng"


def _tesseract_lines(page: pymupdf.Page, tessdata: str, language: str = "ara+eng") -> list[tuple[str, pymupdf.Rect]]:
    longest_edge = max(page.rect.width, page.rect.height)
    dpi = min(defaults.DEFAULT_OCR_DPI, int(MAX_RENDERED_PAGE_EDGE * defaults.PDF_POINTS_PER_INCH / longest_edge)) if longest_edge > 0 else 0
    if dpi < OCR_MIN_DPI:
        return []
    try:
        usage.count("tesseract")
        layout = read_page(page, tessdata, dpi, flags=0, mode="dict", language=language)
    except (RuntimeError, ValueError, pymupdf.mupdf.FzErrorLibrary):
        return []
    lines = []
    for block in layout["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            bounds = pymupdf.Rect(line["bbox"])
            if _readable(text) and not bounds.is_empty and not bounds.is_infinite:
                lines.append((space_arabic_digits(text), bounds))
    return lines


def _numeric_tokens(text: str) -> list[str]:
    return re.findall(r"[+\-]?\d+(?:[.,]\d+)*%?", numeric_literal(text))


def _verify_scan_regions(
    units: list[dict[str, Any]],
    lines: list[tuple[str, pymupdf.Rect]],
    *,
    reread: Callable[[pymupdf.Rect], str | None] | None = None,
) -> list[dict[str, Any]]:
    boxes = [pymupdf.Rect(unit["locatorJson"]["bbox"]) for unit in units]
    matched: list[list[tuple[str, pymupdf.Rect]]] = [[] for _ in units]
    for text, line in lines:
        candidates = [index for index, box in enumerate(boxes) if (line & box).get_area() >= _MIN_LINE_COVERAGE * line.get_area()]
        if len(candidates) == 1:
            matched[candidates[0]].append((text, line))
    verified = []
    for unit, fragments in zip(units, matched, strict=True):
        if not fragments:
            continue
        text = _scan_region_text(fragments, reread)
        if "recognitionScore" in unit["locatorJson"] and _numeric_tokens(unit["textContent"]) != _numeric_tokens(text):
            continue
        verified.append(
            {
                **unit,
                "textContent": text,
                "extractionMethod": "s3dyeh-ocr-tesseract",
                "locatorJson": {
                    "page": unit["locatorJson"]["page"],
                    "bbox": unit["locatorJson"]["bbox"],
                },
            }
        )
    return verified


def _scan_region_text(
    fragments: list[tuple[str, pymupdf.Rect]],
    reread: Callable[[pymupdf.Rect], str | None] | None,
) -> str:
    original = "\n".join(text for text, _ in fragments)
    if reread is None or len(fragments) != SPLIT_ABBREVIATION_FRAGMENT_COUNT:
        return original
    (main, main_box), (fragment, fragment_box) = fragments
    if main.isascii():
        main, fragment = fragment, main
        main_box, fragment_box = fragment_box, main_box
    prefix = " ".join(main.split())
    letters = [char for char in prefix if char.isalpha()]
    abbreviation = fragment.rstrip(".")
    if not (
        prefix[-1:].isdecimal()
        and letters
        and all(unicodedata.bidirectional(char) == "AL" for char in letters)
        and 1 <= len(abbreviation) <= ABBREVIATION_MAX_LETTERS
        and abbreviation.isascii()
        and abbreviation.isalpha()
    ):
        return original

    # An Arabic word after the number can be split into a short Latin fragment
    # immediately to the left of the main line. Never combine separate rows.
    overlap = min(main_box.y1, fragment_box.y1) - max(main_box.y0, fragment_box.y0)
    gap = main_box.x0 - fragment_box.x1
    if overlap < _MIN_FRAGMENT_OVERLAP * min(main_box.height, fragment_box.height) or not 0 <= gap <= main_box.height:
        return original
    recovered = reread(main_box | fragment_box)
    if recovered is None or not recovered.startswith(prefix + " "):
        return original
    word = recovered[len(prefix) + 1 :].rstrip(".،؛!?؟")
    if not word or not all(
        unicodedata.bidirectional(char) == "AL" or unicodedata.category(char).startswith("M") for char in word
    ):
        return original
    return recovered


SCAN_CROP_PADDING_POINTS = 12


def _reread_scan_crop(page: pymupdf.Page, bounds: pymupdf.Rect, tessdata: str) -> str | None:
    display = bounds * page.rotation_matrix
    clip = (
        pymupdf.Rect(
            display.x0 - SCAN_CROP_PADDING_POINTS,
            display.y0 - SCAN_CROP_PADDING_POINTS,
            display.x1 + SCAN_CROP_PADDING_POINTS,
            display.y1 + SCAN_CROP_PADDING_POINTS,
        )
        & page.rect
    )
    if clip.is_empty or max(clip.width, clip.height) * defaults.FINE_OCR_DPI / defaults.PDF_POINTS_PER_INCH > MAX_RENDERED_PAGE_EDGE:
        return None
    try:
        first = _read_scan_crop(page, clip, tessdata, _CROP_PREVIEW_DPI)
        second = _read_scan_crop(page, clip, tessdata, defaults.FINE_OCR_DPI)
    except (RuntimeError, ValueError, pymupdf.mupdf.FzErrorLibrary):
        return None
    return first if first and first == second else None


def _read_scan_crop(page: pymupdf.Page, clip: pymupdf.Rect, tessdata: str, dpi: int) -> str:
    pixmap = page.get_pixmap(clip=clip, dpi=dpi, alpha=False, colorspace=pymupdf.csRGB)
    usage.count("tesseract")
    with pymupdf.open("pdf", read_pixmap(pixmap, tessdata)) as scan:
        return space_arabic_digits(" ".join(scan[0].get_text().split()))


def _analyze(path: Path, modes: dict[int, LocalMode]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    runtime = load_pdf_runtime()
    model_dir = runtime.local_model_dir
    model_revision = runtime.local_model_revision
    if not model_dir or not model_revision or not Path(model_dir).is_dir():
        raise PdfEngineUnavailableError(message("error.s3dyeh_pdf_requires_a_configured_local"))
    from . import __version__
    from .engine import analyze_pages

    items = analyze_pages(path, modes, Path(model_dir))
    return items, {
        "s3dyeh": __version__,
        "local-model-revision": model_revision,
        "s3dyeh-pipeline": "arabic-onnx-v1",
    }


def _evidence_unit(
    item: dict[str, Any], page: pymupdf.Page, mode: LocalMode, number: int, ordinal: int
) -> dict[str, Any] | None:
    cells: list[list[str]] | None = None
    if item.get("type") == "table" and (table_body := item.get("table_body")):
        table = html.fragment_fromstring(table_body, create_parent="div")
        cells = [
            [" ".join(cell.text_content().split()) for cell in row.xpath("./th|./td")] for row in table.xpath(".//tr")
        ]
        text = "\n".join(" | ".join(row) for row in cells if any(row))
    elif item.get("type") in {"list", "index"}:
        text = "\n".join(item.get("list_items", []))
    else:
        text = item.get("text", "")
    if not isinstance(text, str) or not _readable(text.strip()):
        return None
    unit = _unit(
        f"pdf-local-{number}-{ordinal}",
        f"page:{number}:local:{ordinal}",
        text.strip(),
        extraction_method="s3dyeh-ocr" if mode == "ocr" else "local",
        page=number,
        bounds=_pdf_box(item.get("bbox"), page, unrotated=item.get("unrotated", False)),
        cells=cells,
    )
    if "score" in item:
        unit["locatorJson"]["recognitionScore"] = round(item["score"], 4)
    return unit


def _pdf_box(value: object, page: pymupdf.Page, *, unrotated: bool = False) -> list[float] | None:
    if (
        not isinstance(value, list)
        or len(value) != BOUNDING_BOX_COORDINATE_COUNT
        or not all(type(part) is int and 0 <= part <= NORMALIZED_COORDINATE_SCALE for part in value)
    ):
        return None
    x0, y0, x1, y1 = value
    if x0 >= x1 or y0 >= y1:
        return None
    if unrotated:
        return [n * size / defaults.COORDINATE_SCALE for n, size in zip(value, [page.cropbox.width, page.cropbox.height] * 2, strict=True)]
    width, height = page.rect.width / defaults.COORDINATE_SCALE, page.rect.height / defaults.COORDINATE_SCALE
    # The renderer emits normalized display boxes. Store crop-relative, unrotated PDF points.
    displayed = pymupdf.Rect(x0 * width, y0 * height, x1 * width, y1 * height)
    return list(displayed * page.derotation_matrix)


def _main() -> None:
    source, output, config, *pages = sys.argv[1:]
    with use_pdf_runtime(Path(config)):
        result = extract_local(Path(source), list(map(int, pages)))
    Path(output).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    _main()
