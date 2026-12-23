"""Read scanned PDF pages with Nuqta and independent local table geometry."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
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
from .layout import Layout, Region
from .nuqta_cells import _number_key
from .nuqta_grouped import read_grouped, source_rows
from .nuqta_page_reader import NuqtaRun, read_page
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

_TEXT_LABELS = {"text", "header", "footer", "paragraph_title", "doc_title", "figure_title", "vision_footnote", "footnote",
                "number", "abstract", "reference", "reference_content", "aside_text", "title", "caption"}
_SUPERSCRIPT = str.maketrans("0123456789()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁽⁾")
_NUMBER_NOTE = r"(?:[*†‡]+|⁽[⁰¹²³⁴⁵⁶⁷⁸⁹]+⁾|[⁰¹²³⁴⁵⁶⁷⁸⁹]+)"


@dataclass
class ReadingTable:
    rows: list[list[str]]
    spans: list[list[int]]
    headers: int
    direction: str = ""
    partial: bool = False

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
    label_rows: set[int] = field(default_factory=set)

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
              expected: ReadingTable | None = None, *, include_label_rows: bool = False) -> Grid | None:
    box = (box + (-2, -2, 2, 2)) & page.rect
    if box.is_empty:
        return None
    scale = min(4.0, 2200 / max(box.width, box.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box, colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    label_rows: set[int] = set()
    ruled = scan_grid(gray, scale, include_label_rows=include_label_rows, label_rows=label_rows)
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
    headers = 0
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
    if not use_ruled:
        label_rows.clear()
    if label_rows:
        heights = [bounds[3] - bounds[1] for (r, c), bounds in ink.items() if c in numeric and r not in label_rows]
        if heights:
            minimum = .55 * float(np.median(heights))
            ink = {position: bounds for position, bounds in ink.items() if not (
                position[0] in label_rows and position[1] in numeric and bounds[3] - bounds[1] < minimum)}
    return Grid([(pix.x + x) / scale for x in xs], [(pix.y + y) / scale for y in ys], headers, spans, numeric, ink, source, label_rows)


def _markdown_elements(raw: str) -> tuple[list[str | ReadingTable], bool]:
    """Keep Markdown prose and the model's native HTML table structure."""
    text = re.sub(r"^```(?:markdown|html)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    elements: list[str | ReadingTable] = []
    valid = True

    def table_element(markup: str, *, partial: bool = False) -> None:
        nonlocal valid
        try:
            node = html.fragment_fromstring(markup)
            for br in node.xpath(".//br"):
                br.tail = "\n" + (br.tail or "")
            for sup in node.xpath(".//sup"):
                marker = normalize_digits(sup.text_content().strip())
                if re.fullmatch(r"\d+|\(\d+\)", marker):
                    sup.clear(keep_tail=True)
                    sup.text = marker.translate(_SUPERSCRIPT)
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
            elements.append(ReadingTable(table.cells, table.cell_spans, headers, direction, partial))
        except (ValueError, ParserError, StopIteration, OverflowError):
            valid = False

    def prose(part: str) -> None:
        nonlocal valid
        partial = ""
        if broken := re.search(r"</?(?:table|tr|td|th)\b", part, re.I):
            valid = False
            tail = part[broken.start():]
            if re.match(r"<table\b", tail, re.I):
                ends = list(re.finditer(r"</tr\s*>", tail, re.I))
                if ends:
                    partial = tail[:ends[-1].end()] + "</table>"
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
                width = max(map(len, rows))
                ragged = any(len(row) != width for row in rows)
                if ragged:
                    valid = False
                elements.append(ReadingTable([row + [""] * (width - len(row)) for row in rows], [], 1, partial=ragged))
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
        if partial:
            table_element(partial, partial=True)

    offset = 0
    for match in re.finditer(r"<table\b[^>]*>.*?</table\s*>", text, re.I | re.S):
        prose(text[offset:match.start()])
        offset = match.end()
        table_element(match.group())
    prose(text[offset:])
    return elements, valid


def _numeric_note(value: str) -> tuple[str, str] | None:
    """Separate explicit printed footnote markers from a numeric cell value."""
    match = re.fullmatch(rf"\s*({_NUMBER_NOTE})\s*(.*?)\s*|\s*(.*?)\s*({_NUMBER_NOTE})\s*", value)
    if not match:
        return None
    number = (match[2] or match[3] or "").strip()
    if _number_key(number) is None:
        return None
    return number, match[1] or match[4]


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
    return ReadingTable(reversed_rows, reversed_spans, table.headers, "ltr", table.partial)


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
    source_spans = grid.spans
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
    checks = ([{"row": None, "column": None, "status": "span_geometry_disagreement",
                "source_spans": source_spans, "ocr_spans": model_spans}] if geometry_review else [])
    notes = {}
    for r, row in enumerate(cells):
        for c, value in enumerate(row):
            if (r, c) in covered:
                rr, cc = covered[r, c]
                if value and value != cells[rr][cc]:
                    uncertain.add((rr, cc))
                    checks.append({"row": r, "column": c, "value": value, "status": "conflicting_span"})
                cells[r][c] = ""
                continue
            ink = grid.ink.get((r, c))
            if bool(value) != bool(ink):
                uncertain.add((r, c))
                if not ink:
                    if value:
                        checks.append({"row": r, "column": c, "value": value, "status": "missing_source_ink"})
                    cells[r][c] = ""
                    continue
            if r >= headers and ink and (annotated := _numeric_note(value)):
                value, notes[f"{r}:{c}"] = annotated
                cells[r][c] = value
                if re.fullmatch(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+", annotated[1]):
                    uncertain.add((r, c))
            if r >= headers and value and c in grid.numeric and _number_key(value) is None and not re.fullmatch(r"[.\s–−-]+", value):
                uncertain.add((r, c))
            if ink and r >= headers and value and _number_key(value) is not None:
                cells[r][c] = numeric_literal(printed_numeric_ink(normalize_digits(value)))
                boxes[f"{r}:{c}"] = ink
    if not any(value for row in cells for value in row):
        return None, False
    candidates = {}
    if boxes:
        typical_height = float(np.median([bounds[3] - bounds[1] for bounds in boxes.values()]))
        numeric_columns = grid.numeric or {int(key.split(":")[1]) for key in boxes}
        if typical_height > 0:
            for r, c in uncertain:
                if r < headers or c not in numeric_columns or cells[r][c] or (r, c) not in grid.ink:
                    continue
                bounds = grid.ink[r, c]
                height, width = bounds[3] - bounds[1], bounds[2] - bounds[0]
                if height >= .55 * typical_height and width >= .25 * height:
                    candidates[f"{r}:{c}"] = {"values": [], "bbox": bounds, "missing_numeric_ink": True}
    expanded, _ = expand_table_cells(cells, grid.spans, headers)
    paths = inherited or [list(dict.fromkeys(row[c] for row in expanded[:headers] if row[c])) for c in range(nc)]
    number = page.number + 1
    locator = f"page:{number}:scanned-table:{index}"
    unit = _unit(locator, locator, "\n".join(" | ".join(row) for row in cells), extraction_method="s3dyeh-nuqta-table",
                 page=number, bounds=list(grid.bounds), cells=cells, header_row_count=headers, column_header_paths=paths)
    unit["locatorJson"].update(headerRowCount=headers, cellSpans=grid.spans, columnEdges=grid.x, valueBoxes=boxes,
                               ocrUnverifiedCells=[list(cell) for cell in sorted(uncertain)], requiresReview=bool(uncertain) or geometry_review,
                               sourceGeometry=grid.source)
    if checks:
        unit["locatorJson"]["ocrCrossChecks"] = checks
    if candidates:
        unit["locatorJson"]["ocrCandidates"] = candidates
    if notes:
        unit["locatorJson"]["numberNotes"] = notes
        unit["originalText"] = "\n".join(" | ".join(row) for row in rows)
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


def _recover_missing_tables(page: pymupdf.Page, runtime: PdfRuntime, elements: list[str | ReadingTable],
                            regions: list[Region], grids: list[Grid | None], on_text: Callable[[int], None] | None,
                            run: NuqtaRun | None) -> tuple[list[str | ReadingTable], dict | None]:
    """Re-read independently detected missing tables in one bounded source-image crop."""
    if not regions or run and run.blocked_reason:
        return elements, None
    tables = [item for item in elements if isinstance(item, ReadingTable)]
    if len(tables) > len(grids):
        return elements, None
    # Match existing tables before recovering omissions, so equal-shaped frames cannot receive another table's data.
    matched = {}
    if len(tables) == len(grids):
        matched = {i: i for i in range(len(tables))}
    else:
        after = -1
        for i, table in enumerate(tables):
            candidates = [j for j, grid in enumerate(grids) if j > after and grid and grid.shape == table.shape]
            if len(candidates) != 1:
                return elements, None
            after = candidates[0]
            matched[i] = after
    missing = sorted((set(range(len(grids))) - set(matched.values())) |
                     {j for i, j in matched.items() if tables[i].partial})
    if not missing or any(grids[i] is None for i in missing):
        return elements, None
    # A crop containing previously recognized tables would be ambiguous.
    if missing != list(range(missing[0], missing[-1] + 1)):
        return elements, None
    box = pymupdf.Rect()
    for index in missing:
        box |= regions[index].box
    box = (box + (-3, -3, 3, 3)) & page.rect
    if box.is_empty:
        return elements, None
    scale = min(4.0, math.sqrt(2_400_000 / box.get_area()))
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box, alpha=False)
    if pixmap.width * pixmap.height > 2_400_000:
        scale *= math.sqrt(2_400_000 / (pixmap.width * pixmap.height)) * .999
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box, alpha=False)
    reading = read_page(pixmap.tobytes("png"), runtime, 4096, on_text, run)
    recovered, valid = _markdown_elements(reading.text)
    candidates = [item for item in recovered if isinstance(item, ReadingTable)]
    accepted = reading.complete and valid and len(candidates) == len(missing) and all(
        grids[j] is not None and grids[j].shape == table.shape for j, table in zip(missing, candidates, strict=True))
    detail = {"calls": reading.calls, "reading_status": reading.reason, "accepted": bool(accepted),
              "regions": missing, "input_pixels": pixmap.width * pixmap.height}
    if not accepted:
        return elements, detail
    installed = dict(zip(missing, candidates, strict=True))
    merged = []
    table_index = 0
    for item in elements:
        if not isinstance(item, ReadingTable):
            merged.append(item)
            continue
        index = matched[table_index]
        for j in sorted(k for k in installed if k < index):
            merged.append(installed.pop(j))
        merged.append(installed.pop(index, item))
        table_index += 1
    merged.extend(installed[j] for j in sorted(installed))
    return merged, detail


def _read_structure_page(page: pymupdf.Page, runtime: PdfRuntime, regions: list[Region],
                         table_regions: list[Region], grids: list[Grid | None], model: TableStructureModel | None,
                         layout_inferred: bool, on_text: Callable[[int], None] | None,
                         run: NuqtaRun, started: float) -> tuple[list[dict], dict, bool]:
    """Install OCR strings into locally determined cells without interpreting model-generated table markup."""
    unresolved = [region.box for region, grid in zip(table_regions, grids, strict=True) if grid is None]
    rows = source_rows(page, grids, unresolved, [region.box for region in table_regions])
    reading = read_grouped(rows, runtime, run, on_text)
    matrices = {i: [["" for _ in range(grid.shape[1])] for _ in range(grid.shape[0])]
                for i, grid in enumerate(grids) if grid is not None}
    units = []
    number = page.number + 1
    for row in rows:
        values = reading.values.get(row.key)
        if values is None:
            continue
        if row.table is not None and row.row is not None:
            for column, value in zip(row.columns, values, strict=True):
                matrices[row.table][row.row][column] = value
        elif values and values[0].strip():
            locator = f"page:{number}:nuqta-text:{row.key}"
            text = values[0]
            heading = re.fullmatch(r"#{1,6}[ \t]+(.+)", text)
            unit = _unit(locator, locator, heading[1] if heading else text, extraction_method="s3dyeh-nuqta-page",
                         page=number, bounds=list(row.bounds * page.derotation_matrix))
            if heading or any(r.label in {"doc_title", "paragraph_title", "figure_title"} and
                              (r.box & row.bounds).get_area() > .7 * row.bounds.get_area() for r in regions):
                unit["locatorJson"]["kind"] = "paragraph_title"
            units.append(unit)

    complete = len(reading.values) == len(rows) and not unresolved
    prior = None
    for i, grid in enumerate(grids):
        if grid is None:
            continue
        unit, accepted = _table_unit(page, grid, matrices[i], i + 1, prior)
        if unit is not None:
            checks = [{k: v for k, v in check.items() if k != "table"}
                      for check in reading.numeric_checks if check["table"] == i]
            if checks:
                meta = unit["locatorJson"]
                meta.setdefault("ocrCrossChecks", []).extend(checks)
                uncertain = {tuple(cell) for cell in meta.get("ocrUnverifiedCells", [])}
                uncertain.update((check["row"], check["column"]) for check in checks)
                meta["ocrUnverifiedCells"] = [list(cell) for cell in sorted(uncertain)]
                meta["requiresReview"] = True
                accepted = False
            units.append(unit)
            if unit["locatorJson"]["headerRowCount"]:
                prior = unit
        complete = complete and accepted

    units.sort(key=lambda unit: (unit["locatorJson"].get("bbox", [0, 0])[1], unit["locatorJson"].get("bbox", [0, 0])[0]))
    complete = complete and bool(units)
    plan = {"status": "completed" if complete else "needs_review", "mode": "grouped_cells", "calls": reading.calls,
            "tables_detected": len(table_regions), "tables_extracted": sum("cells" in unit["locatorJson"] for unit in units),
            "model_revision": model.revision if model and any(grid and "v6" in grid.source for grid in grids) else None,
            "geometry_sources": [grid.source for grid in grids if grid],
            "reading_status": reading.reason, "cache_hit": reading.calls == 0 and bool(reading.cache_hits) and len(reading.values) == len(rows),
            "input_pixels": reading.pixels, "sparse_page": False, "layout_inferred": layout_inferred,
            "rows_requested": len(rows), "rows_read": len(reading.values), "grouped_batches": reading.batches,
            "numeric_rereads": len(reading.numeric_checks),
            "unread_rows": [row.key for row in rows if row.key not in reading.values],
            "unverified_locators": [u["locator"] for u in units if any(
                (pymupdf.Rect(u["locatorJson"].get("bbox", [])) & box).get_area() > 0 for box in unresolved)],
            "layout_regions": [{"label": r.label, "bbox": list(r.box), "score": r.score} for r in regions],
            "elapsed_seconds": round(perf_counter() - started, 2)}
    return units, plan, complete


def read_scan_page(page: pymupdf.Page, runtime: PdfRuntime, on_text: Callable[[int], None] | None = None,
                   run: NuqtaRun | None = None) -> tuple[list[dict], dict, bool]:
    """Use local geometry before OCR on table pages, and the native page reader on prose pages."""
    started = perf_counter()

    def render(pixels: int) -> tuple[bytes, int]:
        scale = math.sqrt(pixels / page.rect.get_area())
        if min(page.rect.width, page.rect.height) * 200 / 72 < 450:
            scale = min(scale, 200 / 72)
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        if pixmap.width * pixmap.height > pixels:
            scale *= math.sqrt(pixels / (pixmap.width * pixmap.height)) * .999
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        return pixmap.tobytes("png"), pixmap.width * pixmap.height

    run = run or NuqtaRun()
    if run.blocked_reason and not runtime.arabic_book_cache_dir:
        regions = _raster_regions(page, [])
        return [], {"status": "needs_review", "calls": 0, "tables_detected": len(regions), "tables_extracted": 0,
                    "reading_status": run.blocked_reason, "cache_hit": False, "layout_inferred": False,
                    "elapsed_seconds": round(perf_counter() - started, 2),
                    "layout_regions": [{"label": r.label, "bbox": list(r.box), "score": r.score} for r in regions]}, False

    layout = _layout(runtime)
    regions = layout.regions(page) if layout else []
    known = [r for r in regions if r.label == "table" and r.score >= .75]
    table_regions = sorted(_raster_regions(page, known), key=lambda r: (r.box.y0, r.box.x0))
    if runtime.nuqta_client is None:
        model = _structure(runtime) if table_regions else None
        grids = [_geometry(page, region.box, model, include_label_rows=True) for region in table_regions]
        if grids and all(grid is not None for grid in grids):
            all_regions = [*regions, *(r for r in table_regions if r not in known)]
            return _read_structure_page(page, runtime, all_regions, table_regions, grids, model, layout is not None,
                                        on_text, run, started)

    cached_reading = None
    if run.blocked_reason:
        # Previously completed pages remain usable, but an unavailable service should not trigger another layout inference.
        if runtime.arabic_book_cache_dir:
            for pixels, tokens in ((2_400_000, 4096), (1_600_000, 4096), (1_000_000, 512), (1_000_000, 4096)):
                image, input_pixels = render(pixels)
                candidate = read_page(image, runtime, tokens, on_text, run)
                if candidate.cache_hit:
                    cached_reading = candidate
                    break
        if cached_reading is None:
            regions = _raster_regions(page, [])
            return [], {"status": "needs_review", "calls": 0, "tables_detected": len(regions), "tables_extracted": 0,
                        "reading_status": run.blocked_reason, "cache_hit": False, "layout_inferred": False,
                        "elapsed_seconds": round(perf_counter() - started, 2),
                        "layout_regions": [{"label": r.label, "bbox": list(r.box), "score": r.score} for r in regions]}, False

    text_regions = [r for r in regions if r.label in _TEXT_LABELS and r.score >= .4 and not r.box.is_empty]
    # Sparse title/cover pages benefit from the model's documented faster image size.
    small_text = [r for r in text_regions if r.box.get_area() < .25 * page.rect.get_area()]
    sparse = (not table_regions and len(small_text) <= 8
              and bool(small_text or any(r.label in {"image", "header_image", "chart"} for r in regions))
              and not any(r.label == "text" and r.box.get_area() >= .25 * page.rect.get_area() for r in text_regions)
              and sum(r.box.get_area() for r in small_text) < .20 * page.rect.get_area())
    if cached_reading is None:
        image, input_pixels = render(1_000_000 if sparse else 2_400_000)
        reading = read_page(image, runtime, 512 if sparse else 4096, on_text, run)
    else:
        reading = cached_reading
    first_attempt = None
    if not reading.text.strip() and reading.reason in {"empty_response", "incomplete", "length", "timeout", "transport_error",
                                                        "invalid_response", "unexpected_thinking"}:
        # The same OCR engine can recover a failed reading once at another input size. Slot admission prevents queueing a stale task.
        first_attempt = {"reading_status": reading.reason, "calls": reading.calls, "input_pixels": input_pixels}
        image, input_pixels = render(2_400_000 if sparse and reading.reason != "timeout" else 1_000_000 if sparse else 1_600_000)
        reading = read_page(image, runtime, 4096, on_text, run)
    elements, valid = _markdown_elements(reading.text)
    recognized = [item for item in elements if isinstance(item, ReadingTable)]
    model = _structure(runtime) if reading.text.strip() and table_regions else None
    grids = []
    if recognized or reading.text.strip() and table_regions:
        for i, region in enumerate(table_regions):
            expected = recognized[i] if len(recognized) == len(table_regions) else None
            grids.append(_geometry(page, region.box, model, expected))
    recovery = None
    if reading.text.strip() and (len(recognized) < len(table_regions) or any(t.partial for t in recognized)):
        elements, recovery = _recover_missing_tables(page, runtime, elements, table_regions, grids, on_text, run)
        recognized = [item for item in elements if isinstance(item, ReadingTable)]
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
            if aligned and not item.partial:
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
    plan = {"status": "completed" if complete else "needs_review", "calls": reading.calls + (recovery["calls"] if recovery else 0)
            + (first_attempt["calls"] if first_attempt else 0),
            "tables_detected": len(table_regions), "tables_extracted": sum("cells" in u["locatorJson"] for u in units),
            "model_revision": model.revision if model and any(grid and "v6" in grid.source for grid in grids) else None,
            "geometry_sources": [grid.source for grid in grids if grid],
            "unverified_locators": unverified_locators,
            "reading_status": reading.reason, "cache_hit": reading.cache_hit, "input_pixels": input_pixels,
            "sparse_page": sparse, "layout_inferred": layout is not None,
            "elapsed_seconds": round(perf_counter() - started, 2),
            "layout_regions": [{"label": r.label, "bbox": list(r.box), "score": r.score} for r in [*regions, *(r for r in table_regions if r not in known)]],
            **({"table_recovery": recovery} if recovery else {}), **({"first_attempt": first_attempt} if first_attempt else {})}
    return units, plan, complete
