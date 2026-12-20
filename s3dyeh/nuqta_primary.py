"""Read scanned PDF pages with Nuqta and independent local table geometry."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import pymupdf

from .digits import normalize_digits, numeric_literal, printed_numeric_ink
from .extract import _unit
from .layout import Layout
from .nuqta_cells import NuqtaCellReader, _number_key
from .runtime import LAYOUT_FILES, PdfRuntime
from .scanned_tables import _period, _raster_regions, scan_grid
from .table_geometry import (
    COLUMN_CLASS,
    COLUMN_HEADER_CLASS,
    PROJECTED_ROW_HEADER_CLASS,
    ROW_CLASS,
    SPANNING_CELL_CLASS,
    predicted_edges,
)
from .table_sections import expand_table_cells
from .table_structure import TableStructureModel

_PAGE_TIMEOUT = 180
_TEXT_LABELS = {"text", "header", "footer", "paragraph_title", "doc_title", "figure_title", "vision_footnote", "footnote",
                "number", "abstract", "reference", "reference_content", "aside_text", "title", "caption"}
_TEXT_PROMPT = ("Transcribe all visible printed text on this page exactly in its original reading order. Preserve Arabic, "
                "English, digits, punctuation, line breaks and visible diacritics. Output only the printed text. "
                "Do not describe graphics or invent unreadable text.")


@dataclass
class Grid:
    x: list[float]
    y: list[float]
    headers: int
    spans: list[list[int]]
    numeric: set[int]
    ink: dict[tuple[int, int], list[float]]
    source: str

    @property
    def bounds(self) -> pymupdf.Rect:
        return pymupdf.Rect(self.x[0], self.y[0], self.x[-1], self.y[-1])

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.y) - 1, len(self.x) - 1


@lru_cache(maxsize=1)
def _layout(runtime: PdfRuntime) -> Layout | None:
    assets = Path(runtime.local_model_dir) if runtime.local_model_dir else None
    return Layout(assets) if assets and all((assets / name).is_file() for name in LAYOUT_FILES) else None


@lru_cache(maxsize=1)
def _structure(runtime: PdfRuntime) -> TableStructureModel | None:
    return TableStructureModel(Path(runtime.table_structure_dir)) if runtime.table_structure_dir else None


def _geometry(page: pymupdf.Page, box: pymupdf.Rect, model: TableStructureModel | None) -> Grid | None:
    box = (box + (-2, -2, 2, 2)) & page.rect
    if box.is_empty:
        return None
    scale = min(4.0, 2200 / max(box.width, box.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box, colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    ruled = scan_grid(gray, scale)
    prediction = model.predict(page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box,
                                           colorspace=pymupdf.csRGB, alpha=False)) if model else None
    labels, boxes, _ = prediction if prediction is not None else (np.array([]), np.empty((0, 4)), np.array([]))
    rows, cols = boxes[labels == ROW_CLASS], boxes[labels == COLUMN_CLASS]
    header_boxes = boxes[labels == COLUMN_HEADER_CLASS]
    if ruled:
        clean, xs, ys, numeric = ruled
        source = "raster_v6" if model else "raster"
    elif len(rows) >= 2 and len(cols) >= 2:
        xs = [round(v * pix.width) for v in predicted_edges(cols, 0, float(cols[:, 0].min()), float(cols[:, 2].max()))]
        ys = [round(v * pix.height) for v in predicted_edges(rows, 1, float(rows[:, 1].min()), float(rows[:, 3].max()))]
        clean, numeric, source = gray, set(), "v6"
    else:
        return None
    if min(np.diff(xs)) < 3 or min(np.diff(ys)) < 3:
        return None
    nr, nc = len(ys) - 1, len(xs) - 1
    if nr < 2 or nc < 2:
        return None
    headers = 1
    if len(header_boxes):
        bottom = float(header_boxes[:, 3].max()) * pix.height
        headers = max(1, min(nr - 1, sum((a + b) / 2 < bottom for a, b in zip(ys, ys[1:]))))
    spans = []
    occupied = set()
    # A ruled scan may have a different row count from the visual prediction.
    # Only transfer merged spans when the cell counts agree.
    if len(rows) == nr and len(cols) == nc:
        for b in boxes[np.isin(labels, [SPANNING_CELL_CLASS, PROJECTED_ROW_HEADER_CLASS])]:
            rr = [r for r, (a, z) in enumerate(zip(ys, ys[1:])) if b[1] * pix.height <= (a + z) / 2 < b[3] * pix.height]
            cc = [c for c, (a, z) in enumerate(zip(xs, xs[1:])) if b[0] * pix.width <= (a + z) / 2 < b[2] * pix.width]
            cells = {(r, c) for r in rr for c in cc}
            if len(cells) > 1 and not cells & occupied:
                spans.append([rr[0], cc[0], len(rr), len(cc)])
                occupied.update(cells)
    covered = {(r + dr, c + dc) for r, c, h, w in spans for dr in range(h) for dc in range(w) if dr or dc}
    sizes = {(r, c): (h, w) for r, c, h, w in spans}
    ink = {}
    for r in range(nr):
        for c in range(nc):
            if (r, c) in covered:
                continue
            h, w = sizes.get((r, c), (1, 1))
            margin = max(1, round(.45 * scale))
            vertical_margin = 0 if ruled else margin
            left, top = xs[c] + margin, ys[r] + vertical_margin
            crop = clean[top:ys[r + h] - vertical_margin, left:xs[c + w] - margin]
            if not crop.size:
                continue
            dark = crop < 185 if ruled else np.abs(crop.astype(np.int16) - np.median(crop)) > 40
            yy, xx = np.where(dark)
            if len(xx) >= 4:
                ink[r, c] = [(pix.x + left + int(xx.min())) / scale, (pix.y + top + int(yy.min())) / scale,
                             (pix.x + left + int(xx.max()) + 1) / scale, (pix.y + top + int(yy.max()) + 1) / scale]
    return Grid([(pix.x + x) / scale for x in xs], [(pix.y + y) / scale for y in ys], headers, spans, numeric, ink, source)


def _box(rect: pymupdf.Rect, page: pymupdf.Page) -> list[int]:
    return [round(1000 * (v - base) / size) for v, base, size in zip(rect, (page.rect.x0, page.rect.y0) * 2,
                                                                 (page.rect.width, page.rect.height) * 2, strict=True)]


def _decode(raw: str, grids: list[Grid]) -> dict:
    text = re.sub(r"^```(?:json|markdown)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    try:
        answer = json.loads(text)
    except ValueError:
        answer = None
    if isinstance(answer, dict):
        return answer
    # Some OCR responses use Markdown. Accept complete matrices only when
    # their order and physical dimensions agree with the detected source grids.
    tables, rows = [], []
    for line in [*text.splitlines(), ""]:
        line = line.strip()
        if line.startswith("|") and line.endswith("|"):
            cells = [value.strip().replace(r"\|", "|") for value in re.split(r"(?<!\\)\|", line[1:-1])]
            if not all(re.fullmatch(r":?-{2,}:?", value) for value in cells):
                rows.append(cells)
        elif rows:
            tables.append(rows)
            rows = []
    if len(tables) != len(grids):
        return {}
    if any(len(matrix) != g.shape[0] or any(len(row) != g.shape[1] for row in matrix) for matrix, g in zip(tables, grids)):
        return {}
    return {f"T{i}": matrix for i, matrix in enumerate(tables, 1)}


def _table_unit(page: pymupdf.Page, grid: Grid, rows: object, index: int, prior: dict | None = None) -> tuple[dict | None, bool]:
    nr, nc = grid.shape
    if not isinstance(rows, list) or len(rows) != nr or any(not isinstance(row, list) or len(row) != nc
            or not all(isinstance(value, str) for value in row) for row in rows):
        return None, False
    cells = [[value.strip() for value in row] for row in rows]
    numeric_columns = grid.numeric or set(range(nc))
    headers = next((r + 1 for r, row in enumerate(cells[:min(3, nr - 1)])
                    if sum(_period(row[c]) for c in numeric_columns) >= 2), None)
    inherited = None
    if headers is None and prior:
        metadata = prior["locatorJson"]
        edges, paths = metadata.get("columnEdges", []), metadata.get("columnHeaderPaths", [])
        pitch = float(np.median(np.diff(grid.x)))
        if len(edges) == len(grid.x) and len(paths) == nc and all(abs(a - b) < .45 * pitch for a, b in zip(edges, grid.x, strict=True)) \
                and sum(any(_period(value) for value in paths[c]) for c in numeric_columns) >= 2:
            headers, inherited = 0, paths
    if headers is None:
        headers = grid.headers
    covered = {(r + dr, c + dc): (r, c) for r, c, h, w in grid.spans for dr in range(h) for dc in range(w) if dr or dc}
    uncertain = set()
    boxes = {}
    for r, row in enumerate(cells):
        for c, value in enumerate(row):
            if (r, c) in covered:
                rr, cc = covered[r, c]
                if value and value != cells[rr][cc]:
                    uncertain.add((rr, cc))
                cells[r][c] = ""
                continue
            ink = grid.ink.get((r, c))
            if bool(value) != bool(ink):
                uncertain.add((r, c))
                if not ink:
                    cells[r][c] = ""
                    continue
            if r >= headers and value and c in grid.numeric and _number_key(value) is None and not re.fullmatch(r"[.\s–−-]+", value):
                uncertain.add((r, c))
            if ink and r >= headers and value and _number_key(value) is not None:
                cells[r][c] = numeric_literal(printed_numeric_ink(normalize_digits(value)))
                boxes[f"{r}:{c}"] = ink
    if not any(value for row in cells for value in row):
        return None, False
    expanded, _ = expand_table_cells(cells, grid.spans, headers)
    paths = inherited or [list(dict.fromkeys(row[c] for row in expanded[:headers] if row[c])) for c in range(nc)]
    number = page.number + 1
    locator = f"page:{number}:scanned-table:{index}"
    unit = _unit(locator, locator, "\n".join(" | ".join(row) for row in cells), extraction_method="s3dyeh-nuqta-table",
                 page=number, bounds=list(grid.bounds), cells=cells, header_row_count=headers, column_header_paths=paths)
    unit["locatorJson"].update(headerRowCount=headers, cellSpans=grid.spans, columnEdges=grid.x, valueBoxes=boxes,
                               ocrUnverifiedCells=[list(cell) for cell in sorted(uncertain)], requiresReview=bool(uncertain),
                               sourceGeometry=grid.source)
    if inherited and prior:
        unit["locatorJson"]["columnHeaderSource"] = prior["locator"]
    return unit, not uncertain


def read_scan_page(page: pymupdf.Page, runtime: PdfRuntime) -> tuple[list[dict], dict, bool]:
    """Perform a single Nuqta OCR inference per scanned page, with no local OCR."""
    started = perf_counter()
    layout = _layout(runtime)
    regions = layout.regions(page) if layout else []
    table_regions = _raster_regions(page, [r for r in regions if r.label == "table" and r.score >= .75])
    model = _structure(runtime)
    grids = []
    failed = False
    for region in sorted(table_regions, key=lambda r: (r.box.y0, r.box.x0)):
        grid = _geometry(page, region.box, model)
        if grid:
            grids.append(grid)
        else:
            failed = True
    text_regions = [r for r in regions if r.label in _TEXT_LABELS and r.score >= .4 and not r.box.is_empty
                    and not any((r.box & t.box).get_area() > .5 * r.box.get_area() for t in table_regions)]
    text_regions.sort(key=lambda r: (r.box.y0, r.box.x0))
    scale = min(4.0, math.sqrt(1_700_000 / page.rect.get_area()))
    image = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")
    reader = NuqtaCellReader(replace(runtime, arabic_book_timeout=min(runtime.arabic_book_timeout, _PAGE_TIMEOUT),
                                    arabic_book_table_cells=True))
    units = []
    unverified_locators = []
    number = page.number + 1
    if not grids:
        text = reader._read(image, _TEXT_PROMPT, 4096)
        if text:
            locator = f"page:{number}:nuqta-text"
            units.append(_unit(locator, locator, text, extraction_method="s3dyeh-nuqta-page", page=number,
                               bounds=list(page.rect * page.derotation_matrix)))
        complete = bool(text) and not table_regions
        if text:
            from .book_ocr import render_book_page

            visual = render_book_page(page)
            if visual and len(text.split()) < 2 * len(visual[1]):
                complete = False
            if not complete:
                unverified_locators.append(locator)
    else:
        specs = [f"T{i}: table box {_box(grid.bounds, page)}, {grid.shape[0]} rows by {grid.shape[1]} columns, merged spans {grid.spans}."
                 for i, grid in enumerate(grids, 1)]
        specs.extend(f"P{i}: text box {_box(region.box, page)}." for i, region in enumerate(text_regions, 1))
        prompt = ("Transcribe the original source page. Boxes are in 0-1000 image coordinates. Return only a JSON object. "
                  "Each T key has a rectangular array of rows (top to bottom) and columns (physical left to right). "
                  "Use exact printed strings, including headers, Arabic, English, decimals, signs and digits. "
                  "Do not omit rows or columns. Empty or unreadable cells must be empty strings. For merged spans place text "
                  "in the top-left owner only. Each P key has the exact printed text in that region. Do not infer values.\n" + "\n".join(specs))
        limit = min(4096, 128 + 10 * sum(r * c for r, c in (g.shape for g in grids)) + 128 * len(text_regions))
        raw = reader._read(image, prompt, limit)
        answer = _decode(raw, grids)
        complete = bool(answer) and not failed
        if answer:
            prior = None
            for i, grid in enumerate(grids, 1):
                unit, accepted = _table_unit(page, grid, answer.get(f"T{i}"), i, prior)
                if unit:
                    units.append(unit)
                    if unit["locatorJson"]["headerRowCount"]:
                        prior = unit
                complete = complete and accepted
            for i, region in enumerate(text_regions, 1):
                text = answer.get(f"P{i}")
                if isinstance(text, str) and text.strip():
                    locator = f"page:{number}:nuqta-text:{i}"
                    units.append(_unit(locator, locator, text.strip(), extraction_method="s3dyeh-nuqta-page", page=number,
                                       bounds=list(region.box * page.derotation_matrix)))
                elif text is None:
                    complete = False
    plan = {"status": "completed" if complete else "needs_review", "calls": reader.calls,
            "tables_detected": len(table_regions), "tables_extracted": sum("cells" in u["locatorJson"] for u in units),
            "model_revision": model.revision if model else None, "geometry_sources": [grid.source for grid in grids],
            "unverified_locators": unverified_locators,
            "elapsed_seconds": round(perf_counter() - started, 2),
            "layout_regions": [{"label": r.label, "bbox": list(r.box), "score": r.score} for r in regions]}
    return units, plan, complete
