"""Recover ruled tables from scans using their printed cell boundaries."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

from .arabic import has_arabic
from .digits import normalize_digits
from .digits import printed_numeric_ink as _numeric_ink
from .historical_digits import HistoricalDigits, historical_digits
from .layout import Region
from .nuqta_cells import NuqtaCellReader
from .ocr import _RECOGNITION_HEIGHT, ArabicOCR
from .pdf import Page, Table, _crop
from .runtime import load_pdf_runtime
from .scan import enhance_scan_contrast
from .statistical_checks import literal_number, year
from .table_geometry import COLUMN_CLASS, COLUMN_HEADER_CLASS, ROW_CLASS, Detection, predicted_edges

if TYPE_CHECKING:
    from .table_structure import TableStructureModel

_INK_LEVEL = 185
_MIN_ONNX_TABLE_SCORE = 0.75
_MIN_ROW_INK_FRACTION = 0.018
_MIN_COLUMN_INK_ROW_FRACTION = 0.15
_MAX_STRIP_COUNT_CHANGE = 0.25
_MIN_RADIX_GAP_HEIGHT_RATIO = 0.28
_MIN_UNREAD_RADIX_GAP_HEIGHT_RATIO = 0.35
_MIN_RADIX_GAP_DOMINANCE = 1.35
_MIN_PRINTED_DECIMALS_PER_FORMAT = 2
_MIN_FORMAT_SERIES_COLUMNS = 3
_MIN_FORMAT_SOURCE_COLUMNS = 2


def _dark_scan(gray: np.ndarray) -> bool:
    return np.count_nonzero(gray < _INK_LEVEL) > gray.size / 3


def _balance_scan(gray: np.ndarray, scale: float) -> np.ndarray:
    """Normalize dark paper locally without moving any source pixels."""
    if not _dark_scan(gray):
        return gray
    background = Image.fromarray(gray).filter(ImageFilter.GaussianBlur(6 * scale))
    contrast = np.asarray(background, dtype=np.int16) - gray
    return np.clip(255 - 4 * contrast, 0, 255).astype(np.uint8)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    return [tuple(map(int, pair)) for pair in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)]


def _strokes(ink: np.ndarray, length: int, *, vertical: bool) -> np.ndarray:
    """Find long, nearly straight ink runs while tolerating slight scan skew."""
    data = ink.T if vertical else ink
    if data.shape[1] < length:
        return np.zeros_like(ink)
    padded = np.pad(data, ((2, 2), (0, 0)))
    thick = np.logical_or.reduce([padded[i : i + len(data)] for i in range(5)])
    sums = np.pad(np.cumsum(thick, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
    windows = sums[:, length:] - sums[:, :-length] >= 0.88 * length
    covered = np.zeros((len(data), data.shape[1] + 1), dtype=np.int32)
    covered[:, : windows.shape[1]] += windows
    covered[:, length:] -= windows
    mask = np.cumsum(covered[:, :-1], axis=1) > 0
    return mask.T if vertical else mask


def _bands(active: np.ndarray, gap: int = 3, minimum: int = 3) -> list[tuple[int, int]]:
    result = []
    for start, end in _runs(active):
        if result and start - result[-1][1] <= gap:
            result[-1] = (result[-1][0], end)
        else:
            result.append((start, end))
    return [(a, b) for a, b in result if b - a >= minimum]


def scan_grid(gray: np.ndarray, scale: float, *, include_label_rows: bool = False,
              label_rows: set[int] | None = None) -> tuple[np.ndarray, list[int], list[int], set[int]] | None:
    """Locate column rules and recurring numeric baselines in a raster crop."""
    gray = _balance_scan(gray, scale)
    height, width = gray.shape
    ink = gray < _INK_LEVEL
    vertical = _strokes(ink, max(18, min(round(13 * scale), height // 3)), vertical=True)
    horizontal = _strokes(ink, max(35, min(round(38 * scale), width // 3)), vertical=False)
    projection = vertical.sum(axis=0)
    groups = _bands(projection >= 0.24 * height, gap=max(2, round(scale)), minimum=2)
    edges = [round(np.average(np.arange(a, b), weights=projection[a:b])) for a, b in groups]
    if len(edges) < 4:
        return None
    # Older reports often omit the outer vertical rule along a wide label
    # stub. The long horizontal frame still proves its outer extent.
    frame = np.flatnonzero(horizontal.sum(axis=0) >= max(2, round(scale)))
    pitch = float(np.median(np.diff(edges)))
    if frame.size:
        if edges[0] - frame[0] > 0.55 * pitch:
            edges.insert(0, int(frame[0]))
        if frame[-1] - edges[-1] > 0.55 * pitch:
            edges.append(int(frame[-1]))
    if edges[-1] - edges[0] < 0.7 * width:
        return None
    widths = np.diff(edges)
    ordinary = float(np.median(widths))
    if ordinary < 5 * scale or min(widths) < 0.36 * ordinary:
        return None
    columns = {i for i, w in enumerate(widths) if 0.55 * ordinary <= w <= 1.7 * ordinary}
    if len(columns) < 2:
        return None
    # Grid lines must not be fed to the character recognizer as digit strokes.
    clean = gray.copy()
    clean[vertical | horizontal] = 255
    active = []
    for col in sorted(columns):
        a, b = edges[col], edges[col + 1]
        margin = max(2, round(0.65 * scale))
        cell = clean[:, a + margin : b - margin] < _INK_LEVEL
        active.append(cell.sum(axis=1) >= max(2, round(0.045 * (b - a))))
    bands = _bands(
        np.sum(active, axis=0) >= max(2, min(3, len(columns) // 3)),
        gap=max(2, round(scale)),
        minimum=max(3, round(0.8 * scale)),
    )
    if len(bands) < 2:
        return None
    # Avoid inventing rows from isolated punctuation or a clipped border.
    typical = median(b - a for a, b in bands)
    bands = [(a, b) for a, b in bands if b - a >= 0.38 * typical]
    if len(bands) < 2:
        return None
    if include_label_rows and len(columns) < len(edges) - 1:
        # The numeric baselines are a reliable axis even when section headings occupy only a wide stub.
        # Add independent label lines in the gaps, keeping intersecting text together with its numeric row.
        frame_rows = np.flatnonzero(horizontal[:, edges[0]:edges[-1]].sum(axis=1) >= .65 * (edges[-1] - edges[0]))
        above = frame_rows[frame_rows <= bands[0][0]]
        below = frame_rows[frame_rows >= bands[-1][1]]
        top = int(above[0]) if above.size else max(0, bands[0][0] - round(typical))
        bottom = int(below[-1]) + 1 if below.size else min(height, bands[-1][1] + round(typical))
        label_projection = np.zeros(height, dtype=np.int32)
        for col in set(range(len(edges) - 1)) - columns:
            a, b = edges[col], edges[col + 1]
            margin = max(2, round(scale))
            label_projection += (clean[:, a + margin:b - margin] < _INK_LEVEL).sum(axis=1)
        label_projection[:top] = 0
        label_projection[bottom:] = 0
        labels = _bands(label_projection >= max(3, round(scale)), gap=max(2, round(.65 * scale)),
                        minimum=max(3, round(.5 * scale)))
        inserted = set()
        for a, b in labels:
            if b - a < .40 * typical:
                continue
            near = [i for i, (start, end) in enumerate(bands)
                    if max(a, start) < min(b, end) or min(abs(a - end), abs(start - b)) < .18 * typical]
            if len(near) == 1:
                i = near[0]
                previous = bands[i]
                bands[i] = (min(a, previous[0]), max(b, previous[1]))
                if previous in inserted:
                    inserted.remove(previous)
                    inserted.add(bands[i])
            elif not near:
                bands.append((a, b))
                inserted.add((a, b))
        bands.sort()
        if label_rows is not None:
            label_rows.update(i for i, band in enumerate(bands) if band in inserted)
    cuts = [
        max(0, bands[0][0] - round(typical)),
        *((a[1] + b[0]) // 2 for a, b in zip(bands, bands[1:])),
        min(height, bands[-1][1] + round(typical)),
    ]
    # The frame can separate body rows even when wrapped labels introduce
    # extra ink baselines within the first header row.
    span = horizontal[:, edges[0]:edges[-1]]
    rows = [round((a + b) / 2) for a, b in _bands(span.mean(axis=1) >= 0.5, gap=round(scale))]
    if not include_label_rows and len(rows) >= 4 and all(
        sum(top < (a + b) / 2 < bottom for a, b in bands) == 1
        for top, bottom in zip(rows[1:], rows[2:])
    ) and rows[-1] >= bands[-1][1]:
        cuts = rows
    return clean, edges, cuts, columns


def _visual_scan_grid(
    gray: np.ndarray, scale: float, prediction: Detection,
) -> tuple[np.ndarray, list[int], list[int], set[int]] | None:
    """Align ONNX strips with repeated source ink in a table without vertical rules."""
    labels, boxes, _ = prediction
    rows, cols = boxes[labels == ROW_CLASS], boxes[labels == COLUMN_CLASS]
    if len(rows) < 3 or len(cols) < 2:
        return None
    height, width = gray.shape
    clean = _balance_scan(gray, scale).copy()
    ink = clean < _INK_LEVEL
    ink &= ~(_strokes(ink, round(38 * scale), vertical=False) | _strokes(ink, round(13 * scale), vertical=True))
    clean[~ink & (clean < _INK_LEVEL)] = 255
    x0, x1 = round(cols[:, 0].min() * width), round(cols[:, 2].max() * width)
    y0, y1 = round(rows[:, 1].min() * height), round(rows[:, 3].max() * height)
    bands = _bands(ink[y0:y1, x0:x1].sum(axis=1) >= max(2, _MIN_ROW_INK_FRACTION * (x1 - x0)),
                   gap=max(1, round(scale)), minimum=max(2, round(scale)))
    if len(bands) < 3 or abs(len(bands) - len(rows)) > max(2, _MAX_STRIP_COUNT_CHANGE * len(rows)):
        return None
    bands = [(a + y0, b + y0) for a, b in bands]
    y = [y0, *((a + b) // 2 for (_, a), (b, _) in zip(bands, bands[1:])), y1]

    headers = boxes[labels == COLUMN_HEADER_CLASS]
    header_bottom = round(headers[:, 3].max() * height) if len(headers) else bands[0][1]
    body = [(a, b) for a, b in bands if (a + b) / 2 > header_bottom]
    if len(body) < 2:
        return None
    projection = np.sum([ink[a:b, x0:x1].any(axis=0) for a, b in body], axis=0)
    em = median(b - a for a, b in body)
    columns = _bands(projection >= max(2, round(len(body) * _MIN_COLUMN_INK_ROW_FRACTION)),
                     gap=max(2, round(1.4 * em)), minimum=max(2, round(0.4 * em)))
    if len(columns) < 2:
        return None
    expected = [round(v * width) for v in predicted_edges(cols, 0, x0 / width, x1 / width)]
    x = [x0]
    for (_, end), (start, _) in zip(columns, columns[1:]):
        left, right = end + x0, start + x0
        # Valid strips in a wide gap may represent a header-only or empty column.
        x.extend([cut for cut in expected[1:-1] if left < cut < right] or [(left + right) // 2])
    x.append(x1)
    if abs(len(x) - len(expected)) > max(2, _MAX_STRIP_COUNT_CHANGE * len(cols)) or min(np.diff(x)) < 3:
        return None
    widths = np.diff(x)
    typical = median(widths)
    numeric = {c for c, w in enumerate(widths) if 0.55 * typical <= w <= 1.55 * typical}
    return (clean, x, y, numeric) if len(numeric) >= 2 else None


def _recognize(ocr: ArabicOCR, raster: np.ndarray, *, verify: bool) -> tuple[str, bool]:
    """Read a line in isolation and check numeric readings at a second crop size."""
    ink = raster < _INK_LEVEL
    ys, xs = np.where(ink)
    if len(xs) < 4:
        return "", True
    region = raster[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    readings = []
    for pad in (2, 5, 8) if verify else (3,):
        image = np.pad(region, pad, constant_values=255)
        text, confidence = ocr._recognize(np.repeat(image[:, :, None], 3, axis=2), visual_order=verify)
        text = normalize_digits(text).strip()
        if verify:
            text = _numeric_ink(text)
        if not text or confidence < 0.65:
            continue
        if not verify:
            return text, True
        for previous in readings:
            number = literal_number(previous)
            if previous == text or (number is not None and number == literal_number(text)):
                return previous, True
        readings.append(text)
    return "", False


_YEAR_RANGE = re.compile(r"(?:\d{4}|\d{2})\s*[-–/−]\s*(?:\d{4}|\d{2})")


def _period(text: str) -> bool:
    if year(text) is not None:
        return True
    if not _YEAR_RANGE.fullmatch(text):
        return False
    a, b = (int(part) % 100 for part in re.split(r"[-–/−]", text))
    return (a - b) % 100 in (1, 99)


def _same_reading(first: str, second: str) -> bool:
    return first == second or (literal_number(first) is not None and literal_number(first) == literal_number(second))


def _detached_minus(crop: np.ndarray) -> bool:
    """Look for an isolated baseline dash beside the digit run, away from cell rules."""
    ink = crop < _INK_LEVEL
    runs = _runs(ink.any(axis=0))
    if len(runs) < 2:
        return False
    components = []
    for left, right in runs:
        rows = np.flatnonzero(ink[:, left:right].any(axis=1))
        components.append((left, int(rows[0]), right, int(rows[-1]) + 1))
    typical = float(np.percentile([bottom - top for _, top, _, bottom in components], 75))
    if typical < 4:
        return False
    for i in (0, -1):
        left, top, right, bottom = components[i]
        width, height = right - left, bottom - top
        if not (0.65 * typical <= width <= 2.5 * typical and width >= 3 * height and height <= 0.38 * typical):
            continue
        adjacent = components[1 if i == 0 else -2]
        gap = adjacent[0] - right if i == 0 else left - adjacent[2]
        digits = [box for box in components if box[3] - box[1] >= 0.55 * typical]
        if digits and 0.15 * typical <= gap <= 2.5 * typical:
            middle = median((box[1] + box[3]) / 2 for box in digits)
            if abs((top + bottom) / 2 - middle) <= 0.35 * typical and left > 0 and right < crop.shape[1]:
                return True
    return False


_DIGIT_RUN = re.compile(r"[0-9]+")
_SIGNED_DIGITS = re.compile(r"([+-]?)([0-9]+)(?:\.([0-9]+))?(%?)")
_SPACED_DIGITS = re.compile(r"([+-]?)([0-9]+)(?:\s+([0-9]+))?")
_RAISED_NOTE = re.compile(r"\s*[*^†‡]+$")


def _joins_digits(whole: str, integer: str, fraction: str) -> bool:
    return whole.startswith(integer) and whole.endswith(fraction) and 0 <= len(whole) - len(integer) - len(fraction) <= 2


def _compatible_radix(integer_read: str, decimal_read: str) -> bool:
    whole = _SIGNED_DIGITS.fullmatch(_numeric_ink(integer_read).replace(",", ""))
    decimal = _SIGNED_DIGITS.fullmatch(_numeric_ink(decimal_read).replace(",", ""))
    if whole is None or decimal is None:
        return False
    sign, digits, fraction, percent = whole.groups()
    other_sign, left, right, other_percent = decimal.groups()
    return fraction is None and right is not None and (sign, percent) == (other_sign, other_percent) and (
        _joins_digits(digits, left, right)
    )


def _read_spaced_radix(
    ocr: ArabicOCR, crop: np.ndarray, whole: str, precisions: set[int] | None = None,
    *, finer: Callable[[float], np.ndarray] | None = None,
) -> str | None:
    """Use a supported gap to resolve the punctuation between two digit groups."""
    joined = _SPACED_DIGITS.fullmatch(whole)
    if whole and joined is None:
        return None
    ink = crop < _INK_LEVEL
    rows = np.flatnonzero(ink.any(axis=1))
    if not rows.size:
        return None
    height = rows[-1] - rows[0] + 1
    runs = _runs(ink.any(axis=0))
    gaps = sorted(((c - b, b, c) for (_, b), (c, _) in zip(runs, runs[1:])), reverse=True)
    ratio = _MIN_RADIX_GAP_HEIGHT_RATIO if joined else _MIN_UNREAD_RADIX_GAP_HEIGHT_RATIO
    if not gaps or gaps[0][0] < ratio * height:
        return None
    def compatible_gaps(places: int) -> int:
        return sum(
            0.22 <= (runs[-1][1] - start) / (places * height) <= 1.05
            and np.count_nonzero(ink[:, start:].any(axis=1)) >= 0.55 * height
            for gap, _, start in gaps if gap >= ratio * height
        )

    if joined and joined[3] and precisions and len(joined[3]) in precisions and len(joined[3]) != 3:
        if compatible_gaps(len(joined[3])) == 1:
            return f"{joined[1]}{joined[2]}.{joined[3]}"
    if len(gaps) > 1 and gaps[0][0] < _MIN_RADIX_GAP_DOMINANCE * gaps[1][0]:
        return None
    _, left_end, right_start = gaps[0]
    result = _read_radix_sides(ocr, crop[:, :left_end], crop[:, right_start:], joined)
    if result is not None or finer is None or joined is None or joined[3] or not precisions:
        return result
    if not any(places != 3 and compatible_gaps(places) == 1 for places in precisions):
        return None
    for zoom in (1.25, 2.0):
        detail, confirmed = _recognize(ocr, finer(zoom), verify=True)
        separated = _SPACED_DIGITS.fullmatch(detail) if confirmed else None
        if (
            separated and separated[3] and len(separated[3]) in precisions and len(separated[3]) != 3
            and (separated[1], separated[2] + separated[3]) == (joined[1], joined[2])
            and compatible_gaps(len(separated[3])) == 1
        ):
            return f"{separated[1]}{separated[2]}.{separated[3]}"
    return None


def _read_radix_sides(
    ocr: ArabicOCR, left_crop: np.ndarray, right_crop: np.ndarray, joined: re.Match[str] | None,
) -> str | None:
    left, left_ok = _recognize(ocr, left_crop, verify=True)
    right, right_ok = _recognize(ocr, right_crop, verify=True)
    integer = _SPACED_DIGITS.fullmatch(left)
    # A three-digit suffix separated by whitespace can be a thousands group.
    if not left_ok or not right_ok or integer is None or not _DIGIT_RUN.fullmatch(right) or len(right) == 3:
        return None
    sign, digits, remainder = integer.groups()
    if remainder is not None:
        return None
    if joined:
        original_sign, original_digits, original_suffix = joined.groups()
        same_digits = original_digits + (original_suffix or "") == digits + right
        same_digits &= original_suffix is None or original_suffix == right
        if not same_digits or original_sign and sign and original_sign != sign:
            return None
        sign = original_sign or sign
    return f"{sign}{digits}.{right}"


def _numeric_raised_note(crop: np.ndarray, text: str) -> tuple[np.ndarray, str] | None:
    """Separate a recognized superscript marker from the printed number's baseline."""
    marker = _RAISED_NOTE.search(text)
    if marker is None:
        return None
    number = text[:marker.start()]
    if literal_number(number) is None and _SPACED_DIGITS.fullmatch(number) is None:
        return None
    ink = crop < _INK_LEVEL
    bands = _bands(ink.any(axis=1), gap=1)
    if len(bands) != 2:
        return None
    (top, bottom), (body_top, body_bottom) = bands
    height = body_bottom - body_top
    if bottom - top > 0.65 * height or body_top - bottom < 0.2 * height:
        return None
    mark = np.flatnonzero(ink[top:bottom].any(axis=0))
    body = np.flatnonzero(ink[body_top:body_bottom].any(axis=0))
    if mark[-1] - mark[0] + 1 > 0.65 * height or not (mark[-1] < body[0] or mark[0] > body[-1]):
        return None
    baseline = crop.copy()
    baseline[:body_top] = 255
    return baseline, number


def _read_digit_lookalike(ocr: ArabicOCR, text: str, finer: Callable[[float], np.ndarray]) -> str | None:
    """Re-read a lone letter inside a digit run and retain all other characters."""
    if (
        sum(ch.isalpha() for ch in text) != 1 or sum(ch.isdecimal() for ch in text) < 2
        or any(not ch.isalnum() and ch not in "-+." for ch in text)
    ):
        return None
    result = None
    for factor in (1.6, 2.0):
        candidate, confirmed = _recognize(ocr, finer(factor), verify=True)
        if (
            not confirmed or literal_number(candidate) is None or len(candidate) != len(text)
            or any(a != b and not (a.isalpha() and b.isdecimal()) for a, b in zip(text, candidate, strict=True))
            or (result is not None and candidate != result)
        ):
            return None
        result = candidate
    return result


def _read_decimal_fragments(
    ocr: ArabicOCR, model: HistoricalDigits, crop: np.ndarray, whole: list[str], negative: bool,
) -> str:
    """Require source glyph evidence and independently read both sides of the radix."""
    fragments = model.decimal_fragments(crop)
    if fragments is None:
        return ""
    left, right, support = fragments
    readings = [match.groups() for value in whole
                if (match := _SIGNED_DIGITS.fullmatch(_numeric_ink(value).replace(",", "")))]
    if support < 2 and not any(fraction for _, _, fraction, _ in readings):
        return ""

    def digit_runs(image: np.ndarray) -> set[str]:
        value, confirmed = _recognize(ocr, image, verify=True)
        values = {value} if confirmed and _DIGIT_RUN.fullmatch(value) else set()
        glyphs = [model.read(image, threshold) for threshold in (170, 190)]
        if glyphs[0] and glyphs[0] == glyphs[1] and _DIGIT_RUN.fullmatch(glyphs[0]):
            values.add(glyphs[0])
        return values

    resolved = set()
    signs = {sign for sign, _, _, _ in readings}
    if not negative and len(signs) > 1:
        return ""
    sign = "-" if negative else next(iter(signs), "")
    percent = "%" if any(percent for _, _, _, percent in readings) else ""
    for integer in digit_runs(left):
        for fraction in digit_runs(right):
            explicit = any(whole_number == integer and whole_fraction == fraction
                           for _, whole_number, whole_fraction, _ in readings)
            joined = any(
                whole_fraction is None and _joins_digits(whole_number, integer, fraction)
                for _, whole_number, whole_fraction, _ in readings
            )
            if explicit or support >= 2 and (joined or not readings):
                resolved.add(f"{sign}{integer}.{fraction}{percent}")
    return next(iter(resolved)) if len(resolved) == 1 else ""


def _numeric_read(
    ocr: ArabicOCR, crop: np.ndarray, model: HistoricalDigits | None, radix_model: HistoricalDigits | None = None,
) -> tuple[str, bool, bool, list[str]]:
    negative = _detached_minus(crop)
    radix_model = radix_model or model

    def signed(value: str) -> str:
        number = literal_number(value)
        return "-" + value if negative and number is not None and number > 0 and not value.startswith("+") else value

    def finish(value: str, confirmed: bool, glyph: bool, alternatives: list[str]) -> tuple[str, bool, bool, list[str]]:
        if isinstance(radix_model, HistoricalDigits) and not (confirmed and "." in value and literal_number(value) is not None):
            readings = list(dict.fromkeys(filter(None, [value, *alternatives])))
            if decimal := _read_decimal_fragments(ocr, radix_model, crop, readings, negative):
                return decimal, True, False, [v for v in readings if not _same_reading(v, decimal)]
        return value, confirmed, glyph, alternatives

    readings = [signed(value) for threshold in (170, 190) if model and (value := model.read(crop, threshold))]
    if len(readings) == 2 and _same_reading(*readings):
        return finish(min(readings, key=len), True, True, [])
    if model:
        readings.extend(signed(value) for threshold in (135, 155) if (value := model.read(crop, threshold)))
        if len(readings) >= 2 and all(_same_reading(readings[0], value) for value in readings[1:]):
            return finish(min(readings, key=len), True, True, [])
    ordinary, confirmed = _recognize(ocr, crop, verify=True)
    ordinary = signed(ordinary)
    if confirmed and (not readings or any(_same_reading(ordinary, value) for value in readings)):
        alternatives = [value for value in dict.fromkeys(readings) if not _same_reading(ordinary, value)]
        return finish(ordinary, True, bool(readings), alternatives)
    candidates = list(dict.fromkeys([*readings, *([ordinary] if confirmed and ordinary else [])]))
    return finish("", False, False, candidates)


def _read_number_views(
    ocr: ArabicOCR, clean: np.ndarray, contrast: np.ndarray | None, model: HistoricalDigits | None,
    radix_model: HistoricalDigits | None = None, *, finer: Callable[[float], np.ndarray] | None = None,
) -> tuple[str, bool, bool, list[str]]:
    """Recheck tiny source glyphs while requiring independent support for changed digits."""
    main = _numeric_read(ocr, contrast, model, radix_model) if contrast is not None else ("", False, False, [])
    number = main[1] and literal_number(main[0]) is not None
    if not number or not main[2] and "." not in main[0] and (model is not None or radix_model is not None):
        grid = _numeric_read(ocr, clean, model, radix_model)
        if not number or grid[1] and _compatible_radix(main[0], grid[0]):
            value, confirmed, glyph, alternatives = grid
            main = value, confirmed, glyph, list(
                dict.fromkeys([*alternatives, *(v for v in main[3] if not _same_reading(v, value))])
            )
            number = confirmed and literal_number(value) is not None
    if finer is None or number and main[2] and not main[3]:
        return main
    detail = _numeric_read(ocr, finer(1.5), model, radix_model)
    detailed_number = literal_number(detail[0])
    if not detail[1] or detailed_number is None or _same_reading(main[0], detail[0]):
        return main
    original_number = literal_number(main[0]) if number else None
    if original_number is not None and original_number < 0 and original_number == -detailed_number and (
        _detached_minus(clean) or contrast is not None and _detached_minus(contrast)
    ):
        return main
    if not number or _compatible_radix(main[0], detail[0]):
        return detail
    if not _compatible_radix(detail[0], main[0]):
        check = _numeric_read(ocr, finer(2.0), model, radix_model)
        if check[1] and _same_reading(detail[0], check[0]):
            value, confirmed, glyph, alternatives = detail
            return value, confirmed, glyph, list(dict.fromkeys([*alternatives, main[0]]))
    return main


def _number_contrast(gray: np.ndarray) -> np.ndarray:
    return np.asarray(enhance_scan_contrast(Image.fromarray(gray), cutoff=1))


def _finer_number(
    page: pymupdf.Page,
    table_box: pymupdf.Rect,
    scale: float,
    rasters: dict[float, tuple[pymupdf.IRect, np.ndarray]],
    clip: pymupdf.Rect,
    factor: float,
) -> np.ndarray:
    matrix = pymupdf.Matrix(scale * factor, scale * factor)
    if factor not in rasters:
        pix = page.get_pixmap(matrix=matrix, clip=table_box, colorspace=pymupdf.csGRAY, alpha=False)
        bounds = pymupdf.IRect(pix.x, pix.y, pix.x + pix.width, pix.y + pix.height)
        rasters[factor] = bounds, np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    origin, gray = rasters[factor]
    bounds = (clip * matrix).irect & origin
    return _number_contrast(gray[bounds.y0 - origin.y0:bounds.y1 - origin.y0,
                                 bounds.x0 - origin.x0:bounds.x1 - origin.x0])


def _cell_ink_box(crop: np.ndarray, x: int, y: int, scale: float) -> list[float] | None:
    rows, cols = np.where(crop < _INK_LEVEL)
    if not cols.size:
        return None
    return [(x + cols.min().item()) / scale, (y + rows.min().item()) / scale,
            (x + cols.max().item() + 1) / scale, (y + rows.max().item() + 1) / scale]


def _dash_at_edge(crop: np.ndarray) -> bool:
    """Find a short horizontal stroke that may touch the adjacent digit."""
    ink = crop < _INK_LEVEL
    rows, columns = np.where(ink)
    if not rows.size:
        return False
    top, bottom = int(rows.min()), int(rows.max()) + 1
    height = bottom - top
    width = max(2, round(0.30 * height))
    left, right = int(columns.min()), int(columns.max()) + 1
    for start in (left, right - width):
        edge = ink[top:bottom, start:start + width]
        trace = np.flatnonzero(edge.any(axis=1))
        if trace.size and trace[-1] - trace[0] + 1 <= 0.32 * height and edge.any(axis=0).all():
            middle = (trace[0] + trace[-1] + 1) / 2
            if 0.35 * height <= middle <= 0.8 * height:
                return True
    return False


def _read_fused_minus(
    ocr: ArabicOCR, value: str, finer: Callable[[float], np.ndarray], factor: float,
) -> str | None:
    """Break thin links around a sign and require both source renders to agree."""
    target = "-" + value
    for zoom in (factor, 1.5 * factor):
        raster = Image.fromarray(finer(zoom)).filter(ImageFilter.MaxFilter(3))
        reading, confirmed = _recognize(ocr, np.asarray(raster), verify=True)
        if not confirmed or reading.endswith("%") != target.endswith("%") or not _same_reading(reading, target):
            return None
    return target


def _scan_label(ocr: ArabicOCR, crop: np.ndarray, scale: float) -> tuple[str, bool]:
    lines = _bands((crop < _INK_LEVEL).sum(axis=1) >= 2, gap=max(2, round(scale)))
    readings = [_recognize(ocr, crop[a:b], verify=False) for a, b in lines]
    return "\n".join(value for value, _ in readings if value), all(confirmed for _, confirmed in readings)


def _visual_radix_precisions(cells: list[list[str]], headers: int, numeric: set[int]) -> dict[int, set[int]]:
    """Share a printed format only across a contiguous, consistently formatted year series."""
    examples = [
        (c, r, len(match[3]))
        for r, row in enumerate(cells[headers:]) for c in numeric
        if (match := _SIGNED_DIGITS.fullmatch(row[c])) and match[3] is not None
    ]
    counts = Counter((c, places) for c, _, places in examples)
    supported: dict[int, set[int]] = {}
    for (c, places), count in counts.items():
        if count >= _MIN_PRINTED_DECIMALS_PER_FORMAT:
            supported.setdefault(c, set()).add(places)

    series: list[list[tuple[int, int]]] = []
    for c in sorted(numeric):
        period = _axis_period([row[c] for row in cells[:headers]])
        if period is None or len(period) != 1:
            continue
        y, = period
        run = series[-1] if series else []
        if run:
            previous_c, previous_y = run[-1]
            step = y - previous_y
            if c == previous_c + 1 and abs(step) == 1 and (len(run) == 1 or step == previous_y - run[-2][1]):
                run.append((c, y))
                continue
        series.append([(c, y)])
    for run in series:
        if len(run) < _MIN_FORMAT_SERIES_COLUMNS:
            continue
        columns = {c for c, _ in run}
        observed = [(c, r, places) for c, r, places in examples if c in columns]
        places = {value for _, _, value in observed}
        if (
            len(places) == 1
            and len(observed) >= _MIN_PRINTED_DECIMALS_PER_FORMAT * _MIN_FORMAT_SOURCE_COLUMNS
            and len({c for c, _, _ in observed}) >= _MIN_FORMAT_SOURCE_COLUMNS
            and len({r for _, r, _ in observed}) >= _MIN_PRINTED_DECIMALS_PER_FORMAT
        ):
            for c in columns:
                supported.setdefault(c, places)
    return supported


def recover_scan_table(
    page: pymupdf.Page, box: pymupdf.Rect, ocr: ArabicOCR, number: int, images: bool, prior: Table | None = None,
    *, nuqta: NuqtaCellReader | None = None, structure: TableStructureModel | None = None,
    geometry: Counter[str] | None = None,
) -> Table | None:
    scale = min(4.0, 2200 / max(box.width, box.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box, colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    grid = scan_grid(gray, scale)
    visual = grid is None and structure is not None
    if grid is None and structure is not None:
        rgb = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box, colorspace=pymupdf.csRGB, alpha=False)
        grid = _visual_scan_grid(gray, scale, structure.predict(rgb))
    if grid is None:
        return None
    clean, x, y, numeric = grid
    dark = _dark_scan(gray)
    cells, value_boxes = [], {}
    candidates, glyph_cells = {}, []
    unresolved = []
    cross_checks = []
    nuqta_consensus = set()
    margin = max(1, round(0.45 * scale))
    # Arabic historical reports usually place the descriptive stub on the
    # right. Confirm the script from its printed text before using the model.
    label_cache = {}
    right_stubs = list(range(max(numeric) + 1, len(x) - 1))
    if dark and not right_stubs:
        # Width alone does not identify a stunted or densely set Arabic stub.
        right_stubs = [len(x) - 2]
    def probe_labels(c: int) -> bool:
        arabic = False
        for r in range(1, min(4, len(y) - 1)):
            label_cache[r, c] = _scan_label(ocr, clean[y[r] : y[r + 1], x[c] + margin : x[c + 1] - margin], scale)
            arabic |= has_arabic(label_cache[r, c][0])
        return arabic

    arabic_stub = False
    if not visual:
        for c in right_stubs:
            arabic_stub |= probe_labels(c)
    model = historical_digits() if arabic_stub else None
    radix_model = model
    if not visual and radix_model is None and dark and max(numeric) not in right_stubs and probe_labels(max(numeric)):
        # An ordinal strip can sit outside a descriptive Arabic stub.
        radix_model = historical_digits()
    inset = round(1.25 * scale)
    fine_rasters: dict[float, tuple[pymupdf.IRect, np.ndarray]] = {}
    for r, (top, bottom) in enumerate(zip(y, y[1:])):
        row = []
        for c, (left, right) in enumerate(zip(x, x[1:])):
            crop = clean[top:bottom, left + margin : right - margin]
            original_crop = gray[top:bottom, left + margin : right - margin]
            alternatives = []
            if c in numeric:
                inner = gray[top + inset:bottom - inset, left + inset:right - inset] if dark else None
                contrast = _number_contrast(inner) if inner is not None and inner.size else None
                finer = None
                if contrast is not None and radix_model is not None:
                    ink_rows = np.flatnonzero((crop < _INK_LEVEL).any(axis=1))
                    if ink_rows.size and ink_rows[-1] - ink_rows[0] + 1 < _RECOGNITION_HEIGHT / 3:
                        clip = pymupdf.Rect(
                            (pix.x + left + inset) / scale, (pix.y + top + inset) / scale,
                            (pix.x + right - inset) / scale, (pix.y + bottom - inset) / scale,
                        ) & page.rect
                        if not clip.is_empty:
                            finer = partial(_finer_number, page, box, scale, fine_rasters, clip)
                text, confirmed, glyph, alternatives = _read_number_views(
                    ocr, crop, contrast, model, radix_model, finer=finer,
                )
                if visual and text and literal_number(text) is None and not _period(text):
                    alternatives = list(dict.fromkeys([text, *alternatives]))
                if nuqta and (not confirmed or alternatives):
                    reading = nuqta.read(crop, numeric=True, candidates=[v for v in [text, *alternatives] if v],
                                         alternate=original_crop, require_candidate=confirmed)
                    if reading:
                        value, status = reading
                        cross_checks.append(dict(row=r, column=c, original=text, value=value, status=status))
                        if text != value:
                            alternatives = [v for v in dict.fromkeys([text, *alternatives]) if v and not _same_reading(v, value)]
                            glyph = False
                            text = value
                        confirmed = True
                        if status == "nuqta_cell_consensus":
                            nuqta_consensus.add((r, c))
                if glyph:
                    glyph_cells.append([r, c])
            else:
                text, confirmed = label_cache.get((r, c)) or _scan_label(ocr, crop, scale)
                if nuqta and not confirmed:
                    reading = nuqta.read(crop, numeric=False, candidates=[text] if text else [], alternate=original_crop)
                    if reading:
                        value, status = reading
                        cross_checks.append(dict(row=r, column=c, original=text, value=value, status=status))
                        text, confirmed = value, True
            if not confirmed or visual and c in numeric and literal_number(text) is not None:
                unresolved.append([r, c])
            row.append(text)
            checked = bool(cross_checks and cross_checks[-1]["row"] == r and cross_checks[-1]["column"] == c)
            if checked or not confirmed or c in numeric and (literal_number(text) is not None or alternatives):
                position = _cell_ink_box(crop, left + margin + pix.x, top + pix.y, scale)
                if position is None:
                    continue
                if c in numeric and literal_number(text) is not None:
                    value_boxes[f"{r}:{c}"] = position
                if alternatives or not confirmed:
                    candidates[f"{r}:{c}"] = {"values": alternatives, "bbox": position}
                if checked:
                    cross_checks[-1]["bbox"] = position
        cells.append(row)
    headers = next((r + 1 for r, row in enumerate(cells[:3]) if sum(_period(row[c]) for c in numeric) >= 2), None)
    inherited = None
    edges = [(value + pix.x) / scale for value in x]
    if headers is None and prior is not None and len(prior.column_edges) == len(edges):
        pitch = float(np.median(np.diff(edges)))
        if (
            all(abs(a - b) < 0.45 * pitch for a, b in zip(edges, prior.column_edges, strict=True))
            and sum(any(_period(value) for value in prior.column_header_paths[c]) for c in numeric) >= 2
        ):
            headers, inherited = 0, prior.column_header_paths
    if headers is None:
        # A ruled table can use measures or categories instead of dates.
        # Require a printed text header and two aligned rows of measurements.
        measured = [{c for c in numeric if literal_number(row[c]) is not None} for row in cells]
        for start in range(1, min(3, len(cells) - 2) + 1):
            if len(measured[start - 1]) < 2 <= len(measured[start] & measured[start + 1]) and any(
                any(character.isalpha() for character in value) for row in cells[:start] for value in row
            ):
                headers = start
                break
    if (
        headers is None
        or headers >= len(cells)
        or sum(literal_number(row[c]) is not None for row in cells[headers:] for c in numeric) < 4
    ):
        return None
    for row in cells[:headers]:
        for c in numeric:
            if _period(row[c]):
                continue
            match = re.fullmatch(r"[ .,:;]+(\d{4})[ .,:;]*", row[c])
            if match and any(
                0 <= c + 2 * step < len(row)
                and year(row[c + step]) == int(match[1]) + direction
                and year(row[c + 2 * step]) == int(match[1]) + 2 * direction
                for step in (-1, 1)
                for direction in (-1, 1)
            ):
                row[c] = match[1]
    if visual:
        formats = _visual_radix_precisions(cells, headers, numeric)
        for c in sorted(numeric):
            precisions = formats.get(c)
            left, right = x[c] + margin, x[c + 1] - margin
            for r in range(headers, len(cells)):
                if (r, c) in nuqta_consensus:
                    continue
                key = f"{r}:{c}"
                bounds = value_boxes.get(key) or candidates.get(key, {}).get("bbox")
                if not bounds:
                    continue
                original = cells[r][c]
                crop = clean[y[r]:y[r + 1], left:right]
                status = "onnx_radix_spacing"
                raised_note = _numeric_raised_note(crop, original)
                reading = original
                if raised_note:
                    crop, reading = raised_note

                def source_view(zoom: float) -> np.ndarray:
                    clip = pymupdf.Rect((left + pix.x) / scale, (y[r] + pix.y) / scale,
                                        (right + pix.x) / scale, (y[r + 1] + pix.y) / scale)
                    return _finer_number(page, box, scale, fine_rasters, clip & box, zoom)

                value = reading if raised_note and literal_number(reading) is not None else None
                if value is None and precisions:
                    value = _read_spaced_radix(ocr, crop, reading, precisions, finer=None if raised_note else source_view)
                    if value and len(value.rsplit(".", 1)[1]) not in precisions:
                        evidence = candidates.setdefault(key, {"values": [], "bbox": bounds})
                        evidence["values"] = list(dict.fromkeys([*evidence["values"], value]))
                        value = None
                if raised_note and value:
                    status = "onnx_raised_numeric_note"
                    bounds = _cell_ink_box(crop, left + pix.x, y[r] + pix.y, scale) or bounds
                if not value and (checked_digit := _read_digit_lookalike(ocr, original, source_view)):
                    value, status = checked_digit, "onnx_digit_reread"
                current = value or original
                magnitude = literal_number(current)
                if magnitude is not None and magnitude > 0 and not current.startswith("+") and _dash_at_edge(crop):
                    clip = pymupdf.Rect(bounds) + (-1, -1, 1, 1)
                    finer = partial(_finer_number, page, box, scale, fine_rasters, clip & box)
                    if signed := _read_fused_minus(ocr, current, finer, max(1.0, 4.0 / scale)):
                        value, status = signed, "onnx_fused_minus"
                if not value:
                    continue
                evidence = candidates.setdefault(key, {"values": [], "bbox": bounds})
                evidence["values"] = list(dict.fromkeys(v for v in [original, *evidence["values"]] if v))
                cells[r][c] = value
                value_boxes[key] = bounds
                unresolved.append([r, c])
                cross_checks.append(dict(row=r, column=c, status=status, original=original,
                                         value=value, bbox=bounds))
    measured_body = {c for c in numeric if any(literal_number(row[c]) is not None for row in cells[headers:])}
    for r in range(len(cells)):
        for c in numeric:
            value = cells[r][c]
            if (r < headers and (not value or dark and not _period(value))) or (r >= headers and c not in measured_body):
                crop = clean[y[r]:y[r + 1], x[c] + margin:x[c + 1] - margin]
                label, confirmed = label_cache.get((r, c)) or _scan_label(ocr, crop, scale)
                if label and literal_number(label) is None:
                    cells[r][c] = label
                    if confirmed and [r, c] in unresolved:
                        unresolved.remove([r, c])
    paths = inherited or [[row[c] for row in cells[:headers] if row[c]] for c in range(len(x) - 1)]
    # Do not publish an isolated integer in a row of printed decimal values
    # when OCR may have lost its radix glyph. This is a review, not a repair.
    for r in range(headers, len(cells)):
        for c in measured_body:
            text = cells[r][c]
            if text and literal_number(text) is None and not re.fullmatch(r"[.\s–−-]+", text):
                unresolved.append([r, c])
                cells[r][c] = ""
        measured = [c for c in measured_body if literal_number(cells[r][c]) is not None]
        decimals = [c for c in measured if "." in cells[r][c] or "٫" in cells[r][c]]
        if not visual and len(decimals) >= 4 and len(decimals) >= 0.75 * len(measured):
            for c in set(measured) - set(decimals):
                if (r, c) in nuqta_consensus:
                    continue
                unresolved.append([r, c])
                if box := value_boxes.get(f"{r}:{c}"):
                    candidates[f"{r}:{c}"] = {"values": [cells[r][c]], "bbox": box}
                cells[r][c] = ""
                value_boxes.pop(f"{r}:{c}", None)
    bounds = pymupdf.Rect(
        (x[0] + pix.x) / scale, (y[0] + pix.y) / scale, (x[-1] + pix.x) / scale, (y[-1] + pix.y) / scale
    )
    value_boxes = {key: value for key, value in value_boxes.items() if int(key.split(":")[0]) >= headers}
    if geometry is not None:
        geometry["onnx" if visual else "ruled"] += 1
    return Table(
        page.number + 1,
        f"page:{page.number + 1}:scanned-table:{number}",
        tuple(bounds),
        "\n".join(" | ".join(row) for row in cells),
        cells,
        headers,
        paths,
        f"page-{page.number + 1:04d}-scan-table-{number:03d}.csv",
        _crop(page, bounds).tobytes("png") if images else b"",
        value_boxes=value_boxes,
        requires_review=bool(unresolved) or any(not paths[c] for c in measured_body),
        column_header_source=prior.locator if inherited else None,
        column_edges=edges,
        ocr_unverified_cells=[list(cell) for cell in sorted({(r, c) for r, c in unresolved if not visual or r >= headers})],
        ocr_candidates=candidates,
        ocr_glyph_cells=glyph_cells,
        ocr_cross_checks=cross_checks,
    )


def _raster_regions(page: pymupdf.Page, known: list[Region]) -> list[Region]:
    """Find ruled frames that the layout detector missed on an archival scan."""
    scale = min(4.0, 2200 / max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    ink = _balance_scan(gray, scale) < _INK_LEVEL
    vertical = _strokes(ink, max(18, round(13 * scale)), vertical=True)
    horizontal = _strokes(ink, max(35, round(38 * scale)), vertical=False)
    results = list(known)
    for top, bottom in _bands(
        vertical.sum(axis=1) >= max(15, round(5 * scale)), gap=round(3 * scale), minimum=round(9 * scale)
    ):
        frame = horizontal[max(0, top - round(5 * scale)) : min(pix.height, bottom + round(5 * scale))]
        for left, right in _bands(frame.sum(axis=0) >= round(scale), gap=round(2 * scale), minimum=round(38 * scale)):
            projection = vertical[top:bottom, left:right].sum(axis=0)
            groups = _bands(projection >= 0.24 * (bottom - top), gap=round(scale), minimum=2)
            if len(groups) < 4:
                continue
            box = pymupdf.Rect(
                (left + pix.x) / scale, (top + pix.y) / scale, (right + pix.x) / scale, (bottom + pix.y) / scale
            )
            if not any(
                (box & region.box).get_area() >= 0.4 * min(box.get_area(), region.box.get_area())
                for region in results if region.label == "table"
            ):
                results.append(Region("table", box, 0.80))
    return results


def recover_scanned_tables(
    native: pymupdf.Page, page: Page, regions: list[Region], assets: Path, images: bool,
    *, structure: TableStructureModel | None = None,
) -> Page:
    """Install independently read raster grids while retaining outside page text."""
    if load_pdf_runtime().arabic_book_enabled or native.get_text("words") or not native.get_images():
        return page
    known = [r for r in regions if r.label == "table" and r.score >= _MIN_ONNX_TABLE_SCORE]
    regions = _raster_regions(native, known)
    if not regions:
        return page
    ocr = ArabicOCR(assets)
    blocks = list(page.blocks)
    installed: Counter[str] = Counter()
    prior = None
    for region in sorted(regions, key=lambda r: r.box.y0):
        box = (region.box + (-2, -2, 2, 2)) & native.rect
        geometry: Counter[str] = Counter()
        table = recover_scan_table(native, box, ocr, installed.total() + 1, images, prior,
                                   structure=structure if region in known else None, geometry=geometry)
        if table is None:
            continue
        bounds = pymupdf.Rect(table.bbox)
        members = [
            i
            for i, block in enumerate(blocks)
            if block.bbox
            and ((bounds & pymupdf.Rect(block.bbox)).get_area() >= 0.75 * pymupdf.Rect(block.bbox).get_area())
        ]
        if any(
            isinstance(blocks[i], Table) and not blocks[i].requires_review and blocks[i].value_boxes for i in members
        ):
            continue
        at = min(members, default=len(blocks))
        blocks = [block for i, block in enumerate(blocks) if i not in members]
        blocks.insert(at, table)
        if table.header_row_count:
            prior = table
        installed.update(geometry)
    if not installed:
        return page
    return replace(
        page,
        blocks=blocks,
        text="\n\n".join(block.text for block in blocks if block.text),
        processing={**page.processing, "scanned_tables": installed.total(), "scanned_table_geometry": dict(installed)},
    )


def _measurement_columns(table: Table) -> list[int]:
    widths = np.diff(table.column_edges)
    if not len(widths):
        return []
    pitch = float(np.median(widths))
    return [i for i, width in enumerate(widths) if 0.55 * pitch <= width <= 1.7 * pitch]


def _axis_period(path: list[str]) -> tuple[int, ...] | None:
    for value in reversed(path):
        if y := year(value):
            return (y,)
        if _period(value):
            return tuple(sorted(int(part) % 100 for part in re.split(r"[-–/−]", value)))
    return None


def _arabic_labels(table: Table, columns: list[int]) -> bool:
    labels = " ".join(
        value for row in table.cells[table.header_row_count :] for c, value in enumerate(row) if c not in columns
    )
    return len(re.findall(r"[\u0621-\u064a]", labels)) > len(re.findall(r"[A-Za-z]", labels))


def _edition_match(target: Table, source: Table) -> tuple[int, list[tuple[int, int]]] | None:
    cols, other = _measurement_columns(target), _measurement_columns(source)
    if len(cols) < 3 or len(cols) != len(other) or _arabic_labels(target, cols) == _arabic_labels(source, other):
        return None
    body = target.cells[target.header_row_count :]
    reference = source.cells[source.header_row_count :]
    if len(body) != len(reference) or len(body) < 2:
        return None
    pairs = list(zip(cols, reversed(other), strict=True))
    axis = [
        (_axis_period(target.column_header_paths[a]), _axis_period(source.column_header_paths[b])) for a, b in pairs
    ]
    if any(y is None or x is not None and x != y for x, y in axis) or sum(x == y for x, y in axis) < 2:
        return None
    matches = comparisons = available = 0
    rows, columns = set(), set()
    for r, (row, printed) in enumerate(zip(body, reference, strict=True)):
        for a, b in pairs:
            x, y = literal_number(row[a]), literal_number(printed[b])
            if y is None:
                continue
            available += 1
            if x is not None:
                comparisons += 1
                if x == y:
                    matches += 1
                    rows.add(r)
                    columns.add(a)
    # The independent edition must agree across multiple physical rows and
    # columns before it can corroborate punctuation in an OCR reading.
    if (
        available < 0.8 * len(reference) * len(other)
        or matches < max(6, 0.65 * comparisons, 0.35 * available)
        or len(rows) < 2
        or len(columns) < 3
    ):
        return None
    return matches, pairs


def _withhold_conflicting_signs(table: Table, *, preserve_values: bool = False) -> Table:
    columns = _measurement_columns(table)
    cells = [row.copy() for row in table.cells]
    boxes = dict(table.value_boxes)
    unresolved = {tuple(cell) for cell in table.ocr_unverified_cells}
    checks = list(table.ocr_cross_checks)
    for r in range(table.header_row_count, len(cells)):
        row = cells[r]
        label = " ".join(value for c, value in enumerate(row) if c not in columns)
        if not re.search(r"(?:\bminus|\bناقص[ااً]?\b)", label, re.I):
            continue
        numbers = {c: literal_number(row[c]) for c in columns}
        if sum(value is not None and value < 0 for value in numbers.values()) < 2:
            continue
        for c, value in numbers.items():
            if value is not None and value > 0:
                checks.append(dict(row=r, column=c, original=row[c], status="conflicting_sign"))
                if not preserve_values or f"{r}:{c}" not in boxes:
                    row[c] = ""
                    boxes.pop(f"{r}:{c}", None)
                unresolved.add((r, c))
    if len(checks) == len(table.ocr_cross_checks):
        return table
    return replace(
        table,
        cells=cells,
        text="\n".join(" | ".join(row) for row in cells),
        original_text=table.original_text or table.text,
        value_boxes=boxes,
        requires_review=True,
        ocr_unverified_cells=[list(cell) for cell in sorted(unresolved)],
        ocr_cross_checks=checks,
    )


def reconcile_scanned_editions(pages: list[Page]) -> list[Page]:
    """Cross-check uniquely matching bilingual editions without inventing missing values."""
    tables = [
        table for page in pages for table in page.tables if table.column_edges and ":scanned-table:" in table.locator
    ]
    nuqta_tables = {table.locator for page in pages if page.processing.get("nuqta_primary") for table in page.tables}
    replacements = {}
    for target in tables:
        if not _arabic_labels(target, _measurement_columns(target)):
            continue
        candidates = []
        for source in tables:
            if source.page_number == target.page_number or not (match := _edition_match(target, source)):
                continue
            candidates.append((match[0], source, match[1]))
        candidates.sort(key=lambda item: item[0], reverse=True)
        if not candidates or len(candidates) > 1 and candidates[1][0] >= 0.8 * candidates[0][0]:
            continue
        _, source, pairs = candidates[0]
        cells = [row.copy() for row in target.cells]
        paths = [path.copy() for path in target.column_header_paths]
        values = dict(target.value_boxes)
        unresolved = {tuple(cell) for cell in target.ocr_unverified_cells}
        checks = list(target.ocr_cross_checks)
        for a, b in pairs:
            if _axis_period(paths[a]) is None:
                repaired = source.column_header_paths[b]
                checks.append(
                    dict(
                        row=target.header_row_count - 1 if target.header_row_count else None,
                        column=a,
                        original=paths[a],
                        source=source.locator,
                        source_page=source.page_number,
                        source_column=b,
                        status="paired_header",
                    )
                )
                paths[a] = repaired.copy()
                if target.header_row_count:
                    cells[target.header_row_count - 1][a] = repaired[-1]
                    unresolved.discard((target.header_row_count - 1, a))
            for i in range(len(cells) - target.header_row_count):
                r, s = i + target.header_row_count, i + source.header_row_count
                current, alternate = cells[r][a], source.cells[s][b]
                number = literal_number(alternate)
                key = f"{r}:{a}"
                if (target.locator in nuqta_tables and (r, a) in unresolved and key in values
                        and target.ocr_candidates.get(key, {}).get("missing_numeric_ink")
                        and f"{s}:{b}" in source.value_boxes and [s, b] not in source.ocr_unverified_cells
                        and number is not None and literal_number(current) == number):
                    unresolved.discard((r, a))
                    checks.append(dict(row=r, column=a, original=current, paired_value=alternate,
                                       source=source.locator, source_page=source.page_number, source_row=s,
                                       source_column=b, status="paired_numeric_confirmation"))
                    continue
                if (
                    number is not None
                    and literal_number(current) != number
                    and (candidate := target.ocr_candidates.get(key))
                ):
                    readings = candidate.get("values", [])
                    matching = any(literal_number(value) == number for value in readings)
                    punctuation = (
                        not current
                        and len(readings) == 1
                        and re.sub(r"\D", "", readings[0]) == re.sub(r"\D", "", alternate)
                    )
                    if matching or punctuation:
                        cells[r][a] = alternate
                        values[key] = candidate["bbox"]
                        unresolved.discard((r, a))
                        checks.append(
                            dict(
                                row=r,
                                column=a,
                                original=readings,
                                paired_value=alternate,
                                source=source.locator,
                                source_page=source.page_number,
                                source_row=s,
                                source_column=b,
                                status="paired_glyph_candidate" if matching else "paired_punctuation_candidate",
                            )
                        )
                        continue
                if (
                    not current
                    or literal_number(alternate) is None
                    or literal_number(current) == literal_number(alternate)
                ):
                    continue
                digits = re.sub(r"\D", "", current)
                same_digits = bool(digits and digits == re.sub(r"\D", "", alternate))
                checks.append(
                    dict(
                        row=r,
                        column=a,
                        original=current,
                        paired_value=alternate,
                        source=source.locator,
                        source_page=source.page_number,
                        source_row=s,
                        source_column=b,
                        status="paired_punctuation" if same_digits else "conflicting_digits",
                    )
                )
                if target.locator in nuqta_tables and f"{r}:{a}" in values:
                    # Bilingual publications sometimes contain genuinely different printed values.
                    unresolved.add((r, a))
                elif same_digits and f"{r}:{a}" in values:
                    cells[r][a] = alternate
                else:
                    cells[r][a] = ""
                    values.pop(f"{r}:{a}", None)
                    unresolved.add((r, a))
        if len(checks) > len(target.ocr_cross_checks):
            replacements[target.locator] = replace(
                target,
                cells=cells,
                column_header_paths=paths,
                value_boxes=values,
                text="\n".join(" | ".join(row) for row in cells),
                original_text=target.original_text or target.text,
                requires_review=bool(unresolved) or any(check.get("status") == "span_geometry_disagreement" for check in checks),
                ocr_unverified_cells=[list(cell) for cell in sorted(unresolved)],
                ocr_cross_checks=checks,
            )
    for table in tables:
        checked = _withhold_conflicting_signs(replacements.get(table.locator, table), preserve_values=table.locator in nuqta_tables)
        if checked != table:
            replacements[table.locator] = checked
    result = []
    for page in pages:
        blocks = [replacements.get(block.locator, block) for block in page.blocks]
        if blocks == page.blocks:
            result.append(page)
            continue
        primary = page.processing.get("nuqta_primary")
        review = primary and any(isinstance(block, Table) and block.requires_review for block in blocks)
        completed = primary and not review and primary.get("reading_status") == "stop" and not primary.get("unverified_locators") \
            and primary.get("tables_detected") == primary.get("tables_extracted")
        status = "needs_ocr" if review else "ocr_extracted" if completed else page.status
        processing = ({**page.processing, "nuqta_primary": {**primary, "status": "needs_review" if review else "completed"}}
                      if review or completed else page.processing)
        result.append(replace(page, blocks=blocks, text="\n\n".join(b.text for b in blocks if b.text),
                              status=status, processing=processing))
    return result
