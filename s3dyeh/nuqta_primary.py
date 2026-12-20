"""Read scanned PDF pages with Nuqta and independent local table geometry."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import pymupdf
from lxml import html
from lxml.etree import ParserError

from .digits import normalize_digits, numeric_literal, printed_numeric_ink
from .documents import _Builder, _grid
from .extract import _unit
from .layout import Layout
from .nuqta_cells import _number_key
from .nuqta_page_reader import read_page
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

_PAGE_TIMEOUT = 300
_SPARSE_TIMEOUT = 90
_TEXT_LABELS = {"text", "header", "footer", "paragraph_title", "doc_title", "figure_title", "vision_footnote", "footnote",
                "number", "abstract", "reference", "reference_content", "aside_text", "title", "caption"}


@dataclass
class ReadingTable:
    rows: list[list[str]]
    spans: list[list[int]]
    headers: int
    direction: str = ""

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.rows), len(self.rows[0])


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


def _geometry(page: pymupdf.Page, box: pymupdf.Rect, model: TableStructureModel | None,
              expected: ReadingTable | None = None) -> Grid | None:
    box = (box + (-2, -2, 2, 2)) & page.rect
    if box.is_empty:
        return None
    scale = min(4.0, 2200 / max(box.width, box.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box, colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    ruled = scan_grid(gray, scale)
    ruled_shape = (len(ruled[2]) - 1, len(ruled[1]) - 1) if ruled else None
    needs_v6 = not ruled or expected is None or bool(expected.spans) or ruled_shape != expected.shape
    prediction = model.predict(page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box,
                                           colorspace=pymupdf.csRGB, alpha=False)) if model and needs_v6 else None
    labels, boxes, _ = prediction if prediction is not None else (np.array([]), np.empty((0, 4)), np.array([]))
    rows, cols = boxes[labels == ROW_CLASS], boxes[labels == COLUMN_CLASS]
    header_boxes = boxes[labels == COLUMN_HEADER_CLASS]
    use_ruled = ruled is not None and not (expected and ruled_shape != expected.shape and (len(rows), len(cols)) == expected.shape)
    if use_ruled:
        clean, xs, ys, numeric = ruled
        source = "raster_v6" if prediction is not None else "raster"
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
    ink = {}
    for r in range(nr):
        for c in range(nc):
            margin = max(1, round(.45 * scale))
            vertical_margin = 0 if use_ruled else margin
            left, top = xs[c] + margin, ys[r] + vertical_margin
            crop = clean[top:ys[r + 1] - vertical_margin, left:xs[c + 1] - margin]
            if not crop.size:
                continue
            dark = crop < 185 if use_ruled else np.abs(crop.astype(np.int16) - np.median(crop)) > 40
            yy, xx = np.where(dark)
            if len(xx) >= 4:
                ink[r, c] = [(pix.x + left + int(xx.min())) / scale, (pix.y + top + int(yy.min())) / scale,
                             (pix.x + left + int(xx.max()) + 1) / scale, (pix.y + top + int(yy.max()) + 1) / scale]
    return Grid([(pix.x + x) / scale for x in xs], [(pix.y + y) / scale for y in ys], headers, spans, numeric, ink, source)


def _markdown_elements(raw: str) -> tuple[list[str | ReadingTable], bool]:
    """Keep Markdown prose and the model's native HTML table structure."""
    text = re.sub(r"^```(?:markdown|html)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    elements: list[str | ReadingTable] = []
    valid = True

    def prose(part: str) -> None:
        nonlocal valid
        if broken := re.search(r"</?(?:table|tr|td|th)\b", part, re.I):
            valid = False
            part = part[:broken.start()]
        rows = []
        lines = []

        def flush_lines() -> None:
            for paragraph in re.split(r"\n\s*\n", "\n".join(lines).strip()):
                if paragraph.strip():
                    elements.append(paragraph.strip())
            lines.clear()

        def flush_rows() -> None:
            nonlocal valid
            if rows:
                if all(len(row) == len(rows[0]) for row in rows):
                    elements.append(ReadingTable(rows.copy(), [], 1))
                else:
                    valid = False
                rows.clear()

        for line in part.splitlines():
            line = line.strip()
            if line.startswith("|") and line.endswith("|"):
                flush_lines()
                values = [v.strip().replace(r"\|", "|") for v in re.split(r"(?<!\\)\|", line[1:-1])]
                if not all(re.fullmatch(r":?-{2,}:?", v) for v in values):
                    rows.append(values)
            else:
                flush_rows()
                if re.match(r"^#{1,6}\s", line):
                    flush_lines()
                lines.append(line)
        flush_rows()
        flush_lines()

    offset = 0
    for match in re.finditer(r"<table\b[^>]*>.*?</table\s*>", text, re.I | re.S):
        prose(text[offset:match.start()])
        offset = match.end()
        try:
            node = html.fragment_fromstring(match.group())
            for br in node.xpath(".//br"):
                br.tail = "\n" + (br.tail or "")
            builder = _Builder(images=False)
            builder.page()
            _grid(node, builder)
            table = next(t for t in builder.pages[0].tables)
            direction = node.get("dir", "").strip().lower()
            headers = 0
            for row in node.xpath(".//tr"):
                cells = row.xpath("./th|./td")
                if not row.xpath("ancestor::thead") and not (cells and all(c.tag == "th" and c.get("scope") != "row" for c in cells)):
                    break
                headers += 1
            elements.append(ReadingTable(table.cells, table.cell_spans, headers, direction))
        except (ValueError, ParserError, StopIteration, OverflowError):
            valid = False
    prose(text[offset:])
    return elements, valid


def _reverse_table(table: ReadingTable) -> ReadingTable:
    _, nc = table.shape
    reversed_rows = [row[::-1] for row in table.rows]
    reversed_spans = []
    for r, c, h, w in table.spans:
        left = nc - c - w
        reversed_spans.append([r, left, h, w])
        for rr in range(r, r + h):
            for cc in range(left, left + w):
                reversed_rows[rr][cc] = ""
        reversed_rows[r][left] = table.rows[r][c]
    return ReadingTable(reversed_rows, reversed_spans, table.headers, "ltr")


def _orient(table: ReadingTable, grid: Grid, previous_direction: str = "") -> tuple[ReadingTable, bool, str]:
    """Align logical HTML columns with physical source columns."""
    mirrored_table = _reverse_table(table)
    if table.direction == "rtl":
        reverse = True
    elif table.direction == "ltr":
        reverse = False
    else:
        def score(rows: list[list[str]]) -> int:
            return sum(int(bool(value) == ((r, c) in grid.ink)) + 2 * int(_number_key(value) is not None and c in grid.numeric)
                       for r, row in enumerate(rows) for c, value in enumerate(row))

        direct = score(table.rows)
        mirrored = score(mirrored_table.rows)
        reverse = mirrored > direct + 2
        if abs(mirrored - direct) <= 2 and any(_number_key(value) for row in table.rows for value in row) \
                and table.rows != mirrored_table.rows:
            if not previous_direction:
                return table, False, ""
            reverse = previous_direction == "rtl"
    if not reverse:
        return table, True, "ltr"
    return mirrored_table, True, "rtl"


def _table_unit(page: pymupdf.Page, grid: Grid, rows: object, index: int, prior: dict | None = None,
                model_spans: list[list[int]] | None = None, model_headers: int = 0) -> tuple[dict | None, bool]:
    nr, nc = grid.shape
    if not isinstance(rows, list) or len(rows) != nr or any(not isinstance(row, list) or len(row) != nc
            or not all(isinstance(value, str) for value in row) for row in rows):
        return None, False
    cells = [[value.strip() for value in row] for row in rows]
    geometry_review = model_spans is not None and sorted(model_spans) != sorted(grid.spans)
    spans = model_spans if model_spans is not None else grid.spans
    if spans:
        ink = {position: bounds.copy() for position, bounds in grid.ink.items()}
        for r, c, h, w in spans:
            if r + h > nr or c + w > nc:
                return None, False
            merged = pymupdf.Rect()
            for rr in range(r, r + h):
                for cc in range(c, c + w):
                    if bounds := ink.pop((rr, cc), None):
                        merged |= pymupdf.Rect(bounds)
            if not merged.is_empty:
                ink[r, c] = list(merged)
        grid = replace(grid, spans=spans, ink=ink)
    elif grid.spans:
        grid = replace(grid, spans=[])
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
        headers = min(nr - 1, model_headers) if model_headers else grid.headers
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
                               ocrUnverifiedCells=[list(cell) for cell in sorted(uncertain)], requiresReview=bool(uncertain) or geometry_review,
                               sourceGeometry=grid.source)
    if inherited and prior:
        unit["locatorJson"]["columnHeaderSource"] = prior["locator"]
    return unit, not uncertain and not geometry_review


def _unlocated_table(page: pymupdf.Page, table: ReadingTable, index: int, grid: Grid | None) -> dict:
    if table.direction == "rtl":
        table = _reverse_table(table)
    cells = table.rows
    headers = min(table.headers, len(cells))
    expanded, _ = expand_table_cells(cells, table.spans, headers)
    paths = [list(dict.fromkeys(row[c] for row in expanded[:headers] if row[c])) for c in range(len(cells[0]))]
    locator = f"page:{page.number + 1}:nuqta-table:{index}"
    unit = _unit(locator, locator, "\n".join(" | ".join(row) for row in cells), extraction_method="s3dyeh-nuqta-table",
                 page=page.number + 1, bounds=list(grid.bounds) if grid else None, cells=cells,
                 header_row_count=headers, column_header_paths=paths)
    unit["locatorJson"].update(cellSpans=table.spans, requiresReview=True, sourceGeometry="unverified")
    unit["locatorJson"]["headerRowCount"] = headers
    return unit


def read_scan_page(page: pymupdf.Page, runtime: PdfRuntime, on_text: Callable[[int], None] | None = None) -> tuple[list[dict], dict, bool]:
    """Perform a single Nuqta OCR inference per scanned page, with no local OCR."""
    started = perf_counter()
    layout = _layout(runtime)
    regions = layout.regions(page) if layout else []
    known = [r for r in regions if r.label == "table" and r.score >= .75]
    text_regions = [r for r in regions if r.label in _TEXT_LABELS and r.score >= .4 and not r.box.is_empty]
    # Sparse title/cover pages benefit from the model's documented faster image size.
    small_text = [r for r in text_regions if r.box.get_area() < .25 * page.rect.get_area()]
    sparse = (not known and len(small_text) <= 8
              and bool(small_text or any(r.label in {"image", "header_image", "chart"} for r in regions))
              and not any(r.label == "text" and r.box.get_area() >= .25 * page.rect.get_area() for r in text_regions)
              and sum(r.box.get_area() for r in small_text) < .20 * page.rect.get_area())
    pixels = 1_000_000 if sparse else 2_400_000
    scale = math.sqrt(pixels / page.rect.get_area())
    if min(page.rect.width, page.rect.height) * 200 / 72 < 450:
        scale = min(scale, 200 / 72)
    image = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")
    model_runtime = replace(runtime, arabic_book_timeout=min(runtime.arabic_book_timeout, _SPARSE_TIMEOUT if sparse else _PAGE_TIMEOUT))
    reading = read_page(image, model_runtime, 512 if sparse else 4096, on_text)
    elements, valid = _markdown_elements(reading.text)
    recognized = [item for item in elements if isinstance(item, ReadingTable)]
    table_regions = _raster_regions(page, known) if len(recognized) > len(known) else known
    model = _structure(runtime) if recognized and table_regions else None
    grids = []
    if recognized:
        for i, region in enumerate(sorted(table_regions, key=lambda r: (r.box.y0, r.box.x0))):
            expected = recognized[i] if len(recognized) == len(table_regions) else None
            grids.append(_geometry(page, region.box, model, expected))
    units = []
    unverified_locators = []
    number = page.number + 1
    complete = reading.complete and valid and len(recognized) == len(table_regions)
    prior = None
    previous_grid = None
    previous_direction = ""
    table_index = 0
    used = set()
    for item in elements:
        if isinstance(item, str):
            if not any(ch.isalnum() for ch in item):
                continue
            locator = f"page:{number}:nuqta-text:{len(units) + 1}"
            # The model reports prose in its own reading order. Page-level
            # locators avoid claiming word coordinates it does not predict.
            heading = re.fullmatch(r"#{1,6}[ \t]+(.+)", item)
            unit = _unit(locator, locator, heading[1] if heading else item, extraction_method="s3dyeh-nuqta-page", page=number,
                         bounds=list(page.rect * page.derotation_matrix) if not recognized else None)
            if heading:
                unit["locatorJson"]["kind"] = "paragraph_title"
            units.append(unit)
            if not reading.complete or not valid:
                unverified_locators.append(locator)
            continue
        table_index += 1
        grid = grids[table_index - 1] if len(grids) == len(recognized) else None
        if grid and table_index - 1 in used:
            grid = None
        if not grid or grid.shape != item.shape:
            matches = [(i, candidate) for i, candidate in enumerate(grids) if i not in used and candidate and candidate.shape == item.shape]
            if len(matches) == 1:
                grid_index, grid = matches[0]
            else:
                grid_index = None
        else:
            grid_index = table_index - 1
        unit, accepted = None, False
        if grid_index is not None and grid:
            used.add(grid_index)
            same_columns = previous_grid is not None and len(grid.x) == len(previous_grid.x) and all(
                abs(a - b) < .45 * float(np.median(np.diff(grid.x))) for a, b in zip(grid.x, previous_grid.x, strict=True)
            )
            oriented, aligned, direction = _orient(item, grid, previous_direction if same_columns else "")
            if aligned:
                unit, accepted = _table_unit(page, grid, oriented.rows, table_index, prior, oriented.spans, oriented.headers)
                if unit:
                    previous_grid, previous_direction = grid, direction
        if unit is None:
            unit = _unlocated_table(page, item, table_index, grid)
        elif unit["locatorJson"]["headerRowCount"]:
            prior = unit
        units.append(unit)
        complete = complete and accepted
    complete = complete and bool(units)
    plan = {"status": "completed" if complete else "needs_review", "calls": reading.calls,
            "tables_detected": len(table_regions), "tables_extracted": sum("cells" in u["locatorJson"] for u in units),
            "model_revision": model.revision if model and any(grid and "v6" in grid.source for grid in grids) else None,
            "geometry_sources": [grid.source for grid in grids if grid],
            "unverified_locators": unverified_locators,
            "reading_status": reading.reason, "cache_hit": reading.cache_hit, "input_pixels": round(page.rect.get_area() * scale * scale),
            "sparse_page": sparse,
            "elapsed_seconds": round(perf_counter() - started, 2),
            "layout_regions": [{"label": r.label, "bbox": list(r.box), "score": r.score} for r in regions]}
    return units, plan, complete
