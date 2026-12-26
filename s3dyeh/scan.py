"""Plan OCR in unrotated crop-relative PDF points. Never change the source document."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from contextlib import contextmanager
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, Iterator

import numpy as np
import pymupdf
from PIL import Image, ImageOps

from . import defaults
from .ocr_worker import OcrTimeoutError, read_pixmap

if TYPE_CHECKING:
    from .ocr import ArabicOCR

# Extraction tolerances and evidence requirements.
_OCR_CONSENSUS_DPI_COUNT = 2
_MIN_EMPTY_OCR_READINGS = 3
_MIN_NEAR_WHITE_PIXEL_VALUE = 254
_DARK_SCAN_PIXEL_THRESHOLD = 185
_OCR_AUTOCONTRAST_CUTOFF_PERCENT = 0.05


_MIN_FINE_DPI = 230
_RETRY_DPI_RATIO = 0.8
_PROBE_MAX_ZOOM = 1.5
_PROBE_MAX_EDGE = 640
_PROBE_MIN_HEIGHT = 8
_PROBE_MIN_WIDTH = 36
_LIGHT_PIXEL_THRESHOLD = 220
_MIN_LIGHT_FRACTION = 0.68
_DARK_PIXEL_THRESHOLD = 175
_NEAR_WHITE_PIXEL = 254
_TRIM_EDGE_POINTS = 4
_MIN_INK_PIXELS = 5
_MIN_INK_FRACTION = 0.012
_MAX_ACTIVE_FRACTION = 0.68
_MIN_TRANSITIONS = 12
_MIN_TEXT_LINES = 3
_MIN_SCAN_HEIGHT = 18
_MIN_SCAN_AREA_RATIO = 0.025
_DUPLICATE_LINE_RATIO = 0.6

MAX_EDGE = 2400
MIN_DPI = defaults.MIN_OCR_DPI
MIN_SCAN_AREA_FRACTION = 0.60
MAX_REGIONS = 4
MAX_PROBES = 16
REGION_SECONDS = 8
EXTENDED_REGION_SECONDS = 28
OCR_ERRORS = (RuntimeError, ValueError, pymupdf.mupdf.FzErrorLibrary)
Line = tuple[str, pymupdf.Rect]


def discard_hidden_scan_ocr(document: pymupdf.Document, page_numbers: Iterable[int]) -> set[int]:
    """Remove an invisible searchable layer from scanned pages in a working copy."""
    ignored = set()
    for number in page_numbers:
        page = document[number - 1]
        visible = page.rect * page.derotation_matrix
        minimum_area = visible.get_area() * MIN_SCAN_AREA_FRACTION
        try:
            has_scan = minimum_area > 0 and any(
                (pymupdf.Rect(image["bbox"]) & visible).get_area() >= minimum_area
                for image in page.get_image_info()
            )
            spans = page.get_texttrace() if has_scan else []
        except OCR_ERRORS:
            continue
        if not spans or any(span["type"] != 3 and span["opacity"] > 0 for span in spans):
            continue
        # Do not apply a redaction the PDF author placed on the page.
        if any(page.annots(types=(pymupdf.PDF_ANNOT_REDACT,))):
            continue
        # A text-only redaction removes the OCR operators without touching the
        # scanned image or any printed vector graphics. The original stays on disk.
        page.add_redact_annot(visible, fill=False, cross_out=False)
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                              graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                              text=pymupdf.PDF_REDACT_TEXT_REMOVE)
        ignored.add(number)
    return ignored


def blank_background(page: pymupdf.Page, paint_log: list[tuple]) -> bool:
    """Recognize a visibly white page without mistaking faint text for a blank."""
    if page.rect.is_empty or any(kind.endswith("-text") for kind, *_ in paint_log):
        return False
    scale = min(2, MAX_EDGE / max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
    pixels = np.frombuffer(pix.samples, dtype=np.uint8)
    if not pixels.size:
        return False
    if pixels.min() >= _NEAR_WHITE_PIXEL:
        return True
    # A neighboring page's artwork may bleed a few points across the trim edge.
    # Exclude only clipped artwork and shading, with an entirely white interior.
    if page.rotation:
        return False
    interior = pymupdf.Rect(page.rect.x0 + _TRIM_EDGE_POINTS, page.rect.y0 + _TRIM_EDGE_POINTS,
                            page.rect.x1 - _TRIM_EDGE_POINTS, page.rect.y1 - _TRIM_EDGE_POINTS)
    if interior.is_empty:
        return False
    for kind, bounds, *_ in paint_log:
        box = pymupdf.Rect(bounds)
        if kind == "fill-shade" or (box & page.rect).is_empty:
            continue
        if page.rect.contains(box) or not (box & interior).is_empty:
            return False
    margin = int(np.ceil(_TRIM_EDGE_POINTS * scale))
    image = pixels.reshape(pix.height, pix.width, 3)
    center = image[margin:-margin, margin:-margin]
    return bool(center.size and center.min() >= _NEAR_WHITE_PIXEL)


def visually_white(page: pymupdf.Page) -> bool:
    """Recognize invisible PDF text operators on a genuinely white rendered page."""
    if page.rect.is_empty:
        return False
    scale = min(2, MAX_EDGE / max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY, alpha=False)
    pixels = np.frombuffer(pix.samples, dtype=np.uint8)
    return bool(pixels.size and pixels.min() >= _MIN_NEAR_WHITE_PIXEL_VALUE)


def verified_decorative_background(page: pymupdf.Page, tessdata: str, model_directory: str | None) -> bool:
    """Require agreement between enhanced OCR and the local text detector on an empty scan."""
    if page.rect.is_empty or not model_directory or page.get_text("words"):
        return False
    scale = min(2, MAX_EDGE / max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY, alpha=False)
    pixels = np.frombuffer(pix.samples, dtype=np.uint8)
    if not pixels.size or pixels.min() < _DARK_SCAN_PIXEL_THRESHOLD:
        return False
    dpis = resolutions(page.rect)
    if len(dpis) != _OCR_CONSENSUS_DPI_COUNT:
        return False
    try:
        if any(read_enhanced_region(page, page.rect, tessdata, dpi) for dpi in dpis):
            return False
        return not any(_local_ocr(model_directory).lines(page))
    except (OSError, RuntimeError, ValueError, pymupdf.mupdf.FzErrorLibrary):
        return False


@lru_cache(maxsize=2)
def _local_ocr(model_directory: str) -> ArabicOCR:
    from .ocr import ArabicOCR
    return ArabicOCR(Path(model_directory))


def verified_graphic_region(page: pymupdf.Page, box: pymupdf.Rect, model_directory: str | None) -> bool:
    """Confirm a failed OCR region contains graphics by requiring zero local text detections."""
    if not model_directory or page.get_text("words", clip=box):
        return False
    try:
        with pymupdf.open() as crop:
            region = crop.new_page(width=box.width, height=box.height)
            region.show_pdf_page(region.rect, page.parent, page.number, clip=box)
            return not any(_local_ocr(model_directory).lines(region))
    except (OSError, RuntimeError, ValueError, pymupdf.mupdf.FzErrorLibrary):
        return False


def space_arabic_digits(text: str) -> str:
    """Separate adjacent Arabic letters and digits without changing numeric tokens."""
    pieces = []
    for char, following in zip(text, (text + "\0")[1:], strict=True):
        pieces.append(char)
        if (char.isdecimal() and unicodedata.bidirectional(following) == "AL") or (
            following.isdecimal() and unicodedata.bidirectional(char) == "AL"
        ):
            pieces.append(" ")
    return "".join(pieces)


@contextmanager
def upright(page: pymupdf.Page) -> Iterator[pymupdf.Page]:
    if not page.rotation:
        yield page
        return
    with pymupdf.open() as copy:
        copy.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
        unrotated = copy[0]
        unrotated.set_rotation(0)
        yield unrotated


def resolutions(box: pymupdf.Rect) -> tuple[int, ...]:
    longest = max(box.width, box.height)
    limit = int((MAX_EDGE - 1) * defaults.PDF_POINTS_PER_INCH / longest) if longest > 0 else 0
    if limit < MIN_DPI:
        return ()
    first = min(defaults.DEFAULT_OCR_DPI, limit)
    second = min(defaults.FINE_OCR_DPI, limit) if limit >= _MIN_FINE_DPI else int(first * _RETRY_DPI_RATIO)
    return (first, second) if second >= MIN_DPI else (first,)


def _text_bands(page: pymupdf.Page, box: pymupdf.Rect) -> bool:
    """Bounded grayscale probe for sparse ink in horizontal bands on a light background."""
    scale = min(_PROBE_MAX_ZOOM, _PROBE_MAX_EDGE / max(box.width, box.height))
    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(scale, scale), clip=box, colorspace=pymupdf.csGRAY, alpha=False, annots=False
    )
    if pix.height < _PROBE_MIN_HEIGHT or pix.width < _PROBE_MIN_WIDTH:
        return False
    pixels = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    if (pixels >= _LIGHT_PIXEL_THRESHOLD).mean() < _MIN_LIGHT_FRACTION:
        return False
    ink = pixels < _DARK_PIXEL_THRESHOLD
    active = ink.sum(axis=1) >= max(_MIN_INK_PIXELS, pix.width * _MIN_INK_FRACTION)
    if active.mean() > _MAX_ACTIVE_FRACTION:
        return False
    # Repeated vertical strokes across an ink band distinguish words from
    # borders and solid logos. Fine marks below this scale are inconclusive.
    transitions = np.count_nonzero(ink[:, 1:] != ink[:, :-1], axis=1)
    return bool(np.count_nonzero(active & (transitions >= _MIN_TRANSITIONS)) >= _MIN_TEXT_LINES)


def text_panels(page: pymupdf.Page, occupied: list[pymupdf.Rect]) -> list[pymupdf.Rect]:
    """Select visible, non-overlapping image regions away from native evidence."""
    visible = pymupdf.Rect(0, 0, page.cropbox.width, page.cropbox.height)
    candidates = []
    try:
        for image in page.get_image_info():
            box = pymupdf.Rect(image["bbox"]) & visible
            if box.width < defaults.PDF_POINTS_PER_INCH or box.height < _MIN_SCAN_HEIGHT or box.get_area() < visible.get_area() * _MIN_SCAN_AREA_RATIO:
                continue
            if any(box.intersects(other) for other in occupied):
                continue
            candidates.append(box)
            if len(candidates) > MAX_PROBES:
                return []
        # Overlapping image layers are often screenshots with icons, charts
        # or shadows. Leave the composite to the figure/layout reader.
        candidates = [
            box for box in candidates if not any(box.intersects(other) for other in candidates if other is not box)
        ]
        if not candidates:
            return []
        with upright(page) as original:
            return [box for box in candidates if _text_bands(original, box)]
    except OCR_ERRORS:
        return []


def read_region(page: pymupdf.Page, box: pymupdf.Rect, tessdata: str, dpi: int) -> list[Line]:
    """Map the actual raster origin and scale back to the original PDF."""
    pix = page.get_pixmap(clip=box, dpi=dpi, alpha=False, colorspace=pymupdf.csRGB)
    return _ocr_pixmap(pix, pymupdf.Rect(pix.irect), box, tessdata, dpi)


def read_enhanced_region(page: pymupdf.Page, box: pymupdf.Rect, tessdata: str, dpi: int) -> list[Line]:
    """Independently read low-contrast ink, preserving the original pixel origin."""
    pix = page.get_pixmap(clip=box, dpi=dpi, alpha=False, colorspace=pymupdf.csRGB)
    raster = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    enhanced = enhance_scan_contrast(raster).convert("RGB")
    encoded = BytesIO()
    enhanced.save(encoded, format="PNG")
    return _ocr_pixmap(pymupdf.Pixmap(encoded.getvalue()), pymupdf.Rect(pix.irect), box, tessdata, dpi)


def enhance_scan_contrast(raster: Image.Image, *, cutoff: float = _OCR_AUTOCONTRAST_CUTOFF_PERCENT) -> Image.Image:
    """Stretch grayscale contrast without resampling or moving source ink."""
    return ImageOps.autocontrast(ImageOps.grayscale(raster), cutoff=cutoff)


def _ocr_pixmap(pix: pymupdf.Pixmap, origin: pymupdf.Rect, box: pymupdf.Rect, tessdata: str, dpi: int) -> list[Line]:
    data = read_pixmap(pix, tessdata)
    with pymupdf.open("pdf", data) as doc:
        layer = doc[0]
        destination = origin * pymupdf.Matrix(defaults.PDF_POINTS_PER_INCH / dpi, defaults.PDF_POINTS_PER_INCH / dpi)
        transform = layer.rect.torect(destination)
        lines = []
        for block in layer.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]:
            for line in block.get("lines", []):
                text = space_arabic_digits(" ".join("".join(s["text"] for s in line["spans"]).split()))
                bounds = (pymupdf.Rect(line["bbox"]) * transform) & box
                if not bounds.is_empty and any(ch.isalnum() for ch in text):
                    lines.append((text, bounds))
        return lines


def _agreement(first: list[Line], second: list[Line]) -> list[Line]:
    """Require a unique spatial match and identical text, including signs and decimal separators."""
    accepted = []
    used = set()
    for text, box in first:
        matches = [
            i
            for i, (other, rect) in enumerate(second)
            if text == other and (rect & box).get_area() >= _DUPLICATE_LINE_RATIO * max(rect.get_area(), box.get_area())
        ]
        if len(matches) == 1 and matches[0] not in used:
            used.add(matches[0])
            accepted.append((text, box))
    return accepted


def read_panels(
    page: pymupdf.Page, panels: list[pymupdf.Rect], tessdata: str | None, report: dict[str, Any], *,
    retry_consensus: bool = False, extended_recovery: bool = False, model_directory: str | None = None,
) -> list[Line]:
    report.update(regions_selected=len(panels), regions_accepted=0)
    issues = report["issues"]
    if not tessdata:
        issues.append("region_ocr_unavailable")
        return []
    deadline = monotonic() + (EXTENDED_REGION_SECONDS if extended_recovery else REGION_SECONDS)
    accepted = []
    with upright(page) as original:
        for index, box in enumerate(panels):
            if index >= MAX_REGIONS or monotonic() >= deadline:
                issues.append("region_budget")
                break
            dpis = resolutions(box)
            if len(dpis) != _OCR_CONSENSUS_DPI_COUNT:
                issues.append("region_too_large")
                continue
            try:
                report["attempts"] += 1
                first = read_region(original, box, tessdata, dpis[0])
                if monotonic() >= deadline:
                    issues.append("region_budget")
                    break
                report["attempts"] += 1
                second = read_region(original, box, tessdata, dpis[1])
            except OcrTimeoutError:
                issues.append("region_ocr_timeout")
                break
            except OCR_ERRORS:
                issues.append("region_ocr_failed")
                continue
            lines = _agreement(first, second)
            complete = bool(lines and len(lines) == len(first) == len(second))
            readings = [first, second]
            if retry_consensus and not complete and monotonic() < deadline:
                third_dpi = (dpis[0] + dpis[1]) // 2
                if third_dpi not in dpis:
                    try:
                        report["attempts"] += 1
                        third = read_region(original, box, tessdata, third_dpi)
                    except OcrTimeoutError:
                        issues.append("region_ocr_timeout")
                        accepted.extend(lines)
                        break
                    except OCR_ERRORS:
                        third = []
                    readings.append(third)
                    for prior in (first, second):
                        match = _agreement(prior, third)
                        if match and len(match) == len(prior) == len(third):
                            lines, first, second = match, prior, third
                            complete = True
                            break
                        for text, bounds in match:
                            if not any((bounds & existing).get_area() >= _DUPLICATE_LINE_RATIO * max(bounds.get_area(), existing.get_area()) for _, existing in lines):
                                lines.append((text, bounds))
            if extended_recovery and not complete:
                timed_out = False
                for dpi in dpis:
                    if monotonic() >= deadline:
                        break
                    try:
                        report["attempts"] += 1
                        enhanced = read_enhanced_region(original, box, tessdata, dpi)
                    except OcrTimeoutError:
                        timed_out = True
                        break
                    except OCR_ERRORS:
                        continue
                    for prior in readings:
                        match = _agreement(prior, enhanced)
                        if match and len(match) == len(prior) == len(enhanced):
                            lines = match
                            complete = True
                            break
                        for text, bounds in match:
                            if not any((bounds & existing).get_area() >= _DUPLICATE_LINE_RATIO * max(bounds.get_area(), existing.get_area()) for _, existing in lines):
                                lines.append((text, bounds))
                    readings.append(enhanced)
                    if complete:
                        break
                if timed_out:
                    issues.append("region_ocr_timeout")
                    accepted.extend(lines)
                    break
            accepted.extend(lines)
            if complete:
                report["regions_accepted"] += 1
            elif extended_recovery and len(readings) >= _MIN_EMPTY_OCR_READINGS and not any(readings) and verified_graphic_region(original, box, model_directory):
                report["regions_nontext"] = report.get("regions_nontext", 0) + 1
            else:
                issues.append("region_disagreement" if first or second else "region_empty")
    return accepted
