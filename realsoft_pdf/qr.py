"""Read QR symbols from the visible page, without following or interpreting payloads."""

from __future__ import annotations

from base64 import b64encode
from dataclasses import replace

import numpy as np
import pymupdf
import zxingcpp

from . import defaults
from .pdf import Page, QRCode
from .scan import MAX_EDGE, OCR_ERRORS

_GRAPHICS = frozenset({"fill-image", "fill-path", "stroke-path", "fill-shade"})
_BINARY = frozenset({zxingcpp.ContentType.Binary, zxingcpp.ContentType.Mixed, zxingcpp.ContentType.UnknownECI})


def _decode(page: pymupdf.Page) -> list[QRCode]:
    # Use one composited image. A symbol may consist of hundreds of vector
    # paths, part of a scan, or a repeated placement of one image object.
    if not any(kind in _GRAPHICS for kind, _ in page.get_bboxlog()):
        return []
    longest = max(page.rect.width, page.rect.height)
    if not longest:
        return []
    zoom = min(defaults.DEFAULT_OCR_DPI / defaults.PDF_POINTS_PER_INCH, (MAX_EDGE - 1) / longest)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY, alpha=False, annots=False)
    pixels = np.frombuffer(pix.samples_mv, dtype=np.uint8).reshape(pix.height, pix.stride)[:, : pix.width]
    symbols = zxingcpp.read_barcodes(pixels, formats=zxingcpp.BarcodeFormat.QRCode, text_mode=zxingcpp.TextMode.Plain)
    hits = []
    for symbol in symbols:
        if not symbol.valid or not symbol.bytes:
            continue
        corners = symbol.position
        points = (corners.top_left, corners.top_right, corners.bottom_right, corners.bottom_left)
        x = [(pt.x + pix.x) / zoom for pt in points]
        y = [(pt.y + pix.y) / zoom for pt in points]
        bounds = pymupdf.Rect(min(x), min(y), max(x), max(y)) & page.rect
        if bounds.is_empty:
            continue
        binary = symbol.content_type in _BINARY or not symbol.text or "\x00" in symbol.text
        raw = b64encode(symbol.bytes).decode("ascii") if binary else symbol.text
        value = raw.strip("\r\n") or raw
        hits.append((tuple(bounds), value, raw if raw != value else None, "base64" if binary else "text"))
    number = page.number + 1
    hits.sort(key=lambda h: (h[0][1], h[0][0]))
    return [
        QRCode(number, f"page:{number}:qr:{i}", box, text, original_text=original, encoding=encoding)
        for i, (box, text, original, encoding) in enumerate(hits, 1)
    ]


def read_codes(native: pymupdf.Page, processing: dict) -> list[QRCode]:
    """Report failures independently of text and OCR coverage."""
    try:
        codes = _decode(native)
    except OCR_ERRORS as exc:
        # A broken image stream must not suppress native content on this page.
        processing["qr_error"] = type(exc).__name__
        return []
    if codes:
        processing["qr_codes"] = len(codes)
    return codes


def add_qr_codes(native: pymupdf.Page, page: Page) -> Page:
    """Append after layout so codes cannot alter table grouping or become running footers."""
    processing = page.processing.copy()
    codes = read_codes(native, processing)
    if not codes:
        return page if processing == page.processing else replace(page, processing=processing)
    return replace(
        page,
        blocks=[*page.blocks, *codes],
        text="\n\n".join(filter(None, [page.text, *(code.text for code in codes)])),
        processing=processing,
    )
