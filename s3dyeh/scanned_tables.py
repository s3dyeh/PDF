"""Recover ruled tables from scans using their printed cell boundaries."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from statistics import median

import numpy as np
import pymupdf

from .arabic import has_arabic
from .digits import normalize_digits
from .digits import printed_numeric_ink as _numeric_ink
from .historical_digits import HistoricalDigits, historical_digits
from .layout import Region
from .nuqta_cells import NuqtaCellReader
from .ocr import ArabicOCR
from .pdf import Page, Table, _crop
from .runtime import load_pdf_runtime
from .statistical_checks import literal_number, year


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
    height, width = gray.shape
    ink = gray < 185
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
        cell = clean[:, a + margin : b - margin] < 185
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
            label_projection += (clean[:, a + margin:b - margin] < 185).sum(axis=1)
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
    return clean, edges, cuts, columns


def _recognize(ocr: ArabicOCR, raster: np.ndarray, *, verify: bool) -> tuple[str, bool]:
    """Read a line in isolation and check numeric readings at a second crop size."""
    ink = raster < 185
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


def _numeric_read(
    ocr: ArabicOCR, crop: np.ndarray, model: HistoricalDigits | None
) -> tuple[str, bool, bool, list[str]]:
    readings = [value for threshold in (170, 190) if model and (value := model.read(crop, threshold))]
    if len(readings) == 2 and _same_reading(*readings):
        return min(readings, key=len), True, True, []
    if model:
        readings.extend(value for threshold in (135, 155) if (value := model.read(crop, threshold)))
        if len(readings) >= 2 and all(_same_reading(readings[0], value) for value in readings[1:]):
            return min(readings, key=len), True, True, []
    ordinary, confirmed = _recognize(ocr, crop, verify=True)
    if confirmed and (not readings or any(_same_reading(ordinary, value) for value in readings)):
        alternatives = [value for value in dict.fromkeys(readings) if not _same_reading(ordinary, value)]
        return ordinary, True, bool(readings), alternatives
    candidates = list(dict.fromkeys([*readings, *([ordinary] if confirmed and ordinary else [])]))
    return "", False, False, candidates


def _scan_label(ocr: ArabicOCR, crop: np.ndarray, scale: float) -> tuple[str, bool]:
    lines = _bands((crop < 185).sum(axis=1) >= 2, gap=max(2, round(scale)))
    readings = [_recognize(ocr, crop[a:b], verify=False) for a, b in lines]
    return "\n".join(value for value, _ in readings if value), all(confirmed for _, confirmed in readings)


def recover_scan_table(
    page: pymupdf.Page, box: pymupdf.Rect, ocr: ArabicOCR, number: int, images: bool, prior: Table | None = None,
    *, nuqta: NuqtaCellReader | None = None,
) -> Table | None:
    scale = min(4.0, 2200 / max(box.width, box.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box, colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    grid = scan_grid(gray, scale)
    if grid is None:
        return None
    clean, x, y, numeric = grid
    cells, value_boxes = [], {}
    candidates, glyph_cells = {}, []
    unresolved = []
    cross_checks = []
    nuqta_consensus = set()
    margin = max(1, round(0.45 * scale))
    # Arabic historical reports usually place the descriptive stub on the
    # right. Confirm the script from its printed text before using the model.
    label_cache = {}
    right_stubs = [c for c in range(max(numeric) + 1, len(x) - 1)]
    for r in range(1, min(4, len(y) - 1)):
        for c in right_stubs:
            label_cache[r, c] = _scan_label(ocr, clean[y[r] : y[r + 1], x[c] + margin : x[c + 1] - margin], scale)
    model = historical_digits() if any(has_arabic(text) for text, _ in label_cache.values()) else None
    for r, (top, bottom) in enumerate(zip(y, y[1:])):
        row = []
        for c, (left, right) in enumerate(zip(x, x[1:])):
            crop = clean[top:bottom, left + margin : right - margin]
            original_crop = gray[top:bottom, left + margin : right - margin]
            alternatives = []
            if c in numeric:
                text, confirmed, glyph, alternatives = _numeric_read(ocr, crop, model)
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
            if not confirmed:
                unresolved.append([r, c])
            row.append(text)
            checked = bool(cross_checks and cross_checks[-1]["row"] == r and cross_checks[-1]["column"] == c)
            if checked or not confirmed or c in numeric and (literal_number(text) is not None or alternatives):
                ys, xs = np.where(crop < 185)
                if not len(xs):
                    continue
                position = [
                    (left + margin + xs.min().item() + pix.x) / scale,
                    (top + ys.min().item() + pix.y) / scale,
                    (left + margin + xs.max().item() + 1 + pix.x) / scale,
                    (top + ys.max().item() + 1 + pix.y) / scale,
                ]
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
    paths = inherited or [[row[c] for row in cells[:headers] if row[c]] for c in range(len(x) - 1)]
    # Do not publish an isolated integer in a row of printed decimal values
    # when OCR may have lost its radix glyph. This is a review, not a repair.
    for r in range(headers, len(cells)):
        for c in numeric:
            text = cells[r][c]
            if text and literal_number(text) is None and not re.fullmatch(r"[.\s–−-]+", text):
                unresolved.append([r, c])
                cells[r][c] = ""
        measured = [c for c in numeric if literal_number(cells[r][c]) is not None]
        decimals = [c for c in measured if "." in cells[r][c] or "٫" in cells[r][c]]
        if len(decimals) >= 4 and len(decimals) >= 0.75 * len(measured):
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
        requires_review=bool(unresolved) or any(not any(_period(value) for value in paths[c]) for c in numeric),
        column_header_source=prior.locator if inherited else None,
        column_edges=edges,
        ocr_unverified_cells=sorted(unresolved),
        ocr_candidates=candidates,
        ocr_glyph_cells=glyph_cells,
        ocr_cross_checks=cross_checks,
    )


def _raster_regions(page: pymupdf.Page, known: list[Region]) -> list[Region]:
    """Find ruled frames that the layout detector missed on an archival scan."""
    scale = min(4.0, 2200 / max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY, alpha=False)
    ink = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width) < 185
    vertical = _strokes(ink, max(18, round(13 * scale)), vertical=True)
    horizontal = _strokes(ink, max(35, round(38 * scale)), vertical=False)
    results = list(known)
    for top, bottom in _bands(
        vertical.sum(axis=1) >= max(15, round(5 * scale)), gap=round(3 * scale), minimum=round(9 * scale)
    ):
        projection = vertical[top:bottom].sum(axis=0)
        groups = _bands(projection >= 0.24 * (bottom - top), gap=round(scale), minimum=2)
        if len(groups) < 4:
            continue
        frame = horizontal[max(0, top - round(5 * scale)) : min(pix.height, bottom + round(5 * scale))]
        x = np.flatnonzero(frame.sum(axis=0) >= round(scale))
        if not x.size or x[-1] - x[0] < 0.4 * pix.width:
            continue
        box = pymupdf.Rect(
            (x[0] + pix.x) / scale, (top + pix.y) / scale, (x[-1] + pix.x) / scale, (bottom + pix.y) / scale
        )
        if any(
            (box & region.box).get_area() >= 0.4 * min(box.get_area(), region.box.get_area())
            for region in results
            if region.label == "table"
        ):
            continue
        results.append(Region("table", box, 0.80))
    return results


def recover_scanned_tables(native: pymupdf.Page, page: Page, regions: list[Region], assets: Path, images: bool) -> Page:
    """Install independently read raster grids while retaining outside page text."""
    if load_pdf_runtime().arabic_book_enabled or native.get_text("words") or not native.get_images():
        return page
    regions = _raster_regions(native, [r for r in regions if r.label == "table" and r.score >= 0.75])
    if not regions:
        return page
    ocr = ArabicOCR(assets)
    blocks = list(page.blocks)
    installed = 0
    prior = None
    for region in sorted(regions, key=lambda r: r.box.y0):
        if region.label != "table" or region.score < 0.75:
            continue
        box = (region.box + (-2, -2, 2, 2)) & native.rect
        table = recover_scan_table(native, box, ocr, installed + 1, images, prior)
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
        installed += 1
    if not installed:
        return page
    return replace(
        page,
        blocks=blocks,
        text="\n\n".join(block.text for block in blocks if block.text),
        processing={**page.processing, "scanned_tables": installed},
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
