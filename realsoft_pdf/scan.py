"""Plan OCR in unrotated crop-relative PDF points. Never change the source document."""

from __future__ import annotations

import unicodedata
from contextlib import contextmanager
from time import monotonic
from typing import Any, Iterator

import numpy as np
import pymupdf

from . import defaults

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
MAX_REGIONS = 4
MAX_PROBES = 16
REGION_SECONDS = 8
OCR_ERRORS = (RuntimeError, ValueError, pymupdf.mupdf.FzErrorLibrary)
Line = tuple[str, pymupdf.Rect]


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
    data = pix.pdfocr_tobytes(language="ara+eng", tessdata=tessdata)
    with pymupdf.open("pdf", data) as doc:
        layer = doc[0]
        destination = pymupdf.Rect(pix.irect) * pymupdf.Matrix(defaults.PDF_POINTS_PER_INCH / dpi, defaults.PDF_POINTS_PER_INCH / dpi)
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
    page: pymupdf.Page, panels: list[pymupdf.Rect], tessdata: str | None, report: dict[str, Any]
) -> list[Line]:
    report.update(regions_selected=len(panels), regions_accepted=0)
    issues = report["issues"]
    if not tessdata:
        issues.append("region_ocr_unavailable")
        return []
    deadline = monotonic() + REGION_SECONDS
    accepted = []
    with upright(page) as original:
        for index, box in enumerate(panels):
            if index >= MAX_REGIONS or monotonic() >= deadline:
                issues.append("region_budget")
                break
            dpis = resolutions(box)
            if len(dpis) != 2:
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
            except OCR_ERRORS:
                issues.append("region_ocr_failed")
                continue
            lines = _agreement(first, second)
            accepted.extend(lines)
            if lines and len(lines) == len(first) == len(second):
                report["regions_accepted"] += 1
            else:
                issues.append("region_disagreement" if first or second else "region_empty")
    return accepted
