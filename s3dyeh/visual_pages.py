"""Whole-page recovery for statistical infographics with incomplete native structure."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import replace
from decimal import Decimal
from difflib import SequenceMatcher
from typing import Any

import pymupdf

from . import usage
from .book import search_key
from .defaults import BBOX_COORDINATE_COUNT, COORDINATE_SCALE, PERCENT
from .pdf import Block, Image, Page, Table
from .positioned_visual import PositionedVisual, Span
from .resources import VOCABULARY, catalog
from .semantic_facts import monetary_unit
from .statistical_checks import literal_number
from .visual_comparisons import ComparisonVerifier
from .vllm import VLLM

# Extraction tolerances and evidence requirements.
_MIN_LOCAL_VISUAL_TABLE_COLUMNS = 2
_MIN_UNBOUND_VISUAL_IMAGES = 2
_MIN_INFOGRAPHIC_NUMBERS = 2
_MIN_BLANK_EDGE_HEADER_BODY_ROWS = 2
_MIN_PANEL_HEADERS = 2
_MAX_IGNORED_TOKEN_LENGTH = 2
_SIMPLE_NATIVE_GRID_ROW_COLUMNS = 2
_NATIVE_GRID_PERCENT_ROW_COLUMNS = 5
_COMPARISON_CHART_HEADERS = 2
_MIN_CHART_COMPARISON_ROWS = 3
_MAX_NUMERIC_PANEL_TITLE_LENGTH = 3
_MIN_FUZZY_VISUAL_LABEL_LENGTH = 4

_MIN_VISUAL_DRAWINGS = 25
_MIN_VISUAL_TEXT_SPANS = 8
_MAX_VISUAL_TEXT_SPANS = 180
_NUMERIC_PAGE_TOP_RATIO = 0.12
_NUMERIC_PAGE_BOTTOM_RATIO = 0.95
_MIN_EMBEDDED_IMAGE_PAGE_COVERAGE = 0.25
_MIN_VISUAL_LABEL_SIMILARITY = 0.80
_ANCHOR_HORIZONTAL_DISTANCE_WEIGHT = 1.5
_MIN_TABLE_VISUAL_REGION_COVERAGE = 0.75
_MIN_RELATED_VISUAL_BOX_OVERLAP = 0.75
_MAX_PAGE_RENDER_SCALE = 2.5
_PAGE_RENDER_EDGE_PIXELS = 2600
_MIN_VISUAL_PAIR_OVERLAP = 0.5
_SUPPLEMENT_RENDER_SCALE = 1.5
_MIN_DUPLICATE_SUPPLEMENT_OVERLAP = .7
_MIN_NATIVE_TABLE_SUPPLEMENT_OVERLAP = .5
_MIN_COVERED_VISUAL_OVERLAP = .48
_MIN_COVERED_BLOCK_OVERLAP = .65


Record = dict[str, Any]
Rect = pymupdf.Rect
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_NUMBER = re.compile(r"(?<!\d)[+-]?\s*\d+(?:,\d{3})*(?:\.\d+)?(?!\d)")


def _numeric(text: str) -> Decimal | None:
    value = text.strip().lstrip("▲▼▬↑↓ ").strip().replace("- ", "-").replace("+ ", "+")
    return literal_number(value.strip("()"))


def visual_review_reason(native: pymupdf.Page, page: Page, visual: PositionedVisual) -> Record | None:
    """Identify graphic-heavy pages with printed observations outside reliable grids."""
    if page.status == "blank" or len(native.get_cdrawings()) < _MIN_VISUAL_DRAWINGS or not _MIN_VISUAL_TEXT_SPANS <= len(visual.spans) <= _MAX_VISUAL_TEXT_SPANS:
        return None
    grids = [Rect(t.bbox) for t in page.tables if t.bbox and t.cells and not t.requires_review
             and len(t.cells) > t.header_row_count and len(t.cells[0]) >= _MIN_LOCAL_VISUAL_TABLE_COLUMNS
             and sum(not value.strip() for row in t.cells for value in row) * 2 < sum(map(len, t.cells))]
    observations = [s for s in visual.spans if _numeric(s.text) is not None and not _YEAR.fullmatch(s.text)
                    and _NUMERIC_PAGE_TOP_RATIO * native.rect.height < s.y < _NUMERIC_PAGE_BOTTOM_RATIO * native.rect.height]
    unbound = [s for s in observations if not any(b.contains(pymupdf.Point(s.x, s.y)) for b in grids)]
    if len(unbound) >= _MIN_UNBOUND_VISUAL_IMAGES:
        return {"required": True, "reason": "unbound_graphical_observations", "native_numeric_spans": len(observations),
                "outside_reliable_tables": len(unbound)}
    return None


def infographic_candidate(native: pymupdf.Page, page: Page) -> str:
    """Select artwork for model discovery, without guessing its axes, values or layout."""
    if any(image.role == "chart" and not image.source_tables for image in page.images):
        return "chart"
    # An embedded infographic may expose no spans, frames or native digits at all.
    area = native.rect.get_area()
    if area and any((Rect(info["bbox"]) & native.rect).get_area() >= _MIN_EMBEDDED_IMAGE_PAGE_COVERAGE * area for info in native.get_image_info()):
        return "embedded_artwork"
    if page.tables:
        return ""
    # A small vector graphic can consist of just paths and text, with no rectangles.
    if any(draw.get("fill") for draw in native.get_cdrawings()):
        numbers = [word[4] for word in native.get_text("words") if _numeric(word[4]) is not None]
        if len(numbers) >= _MIN_INFOGRAPHIC_NUMBERS:
            return "vector_artwork"
    return ""


def _valid_headers(kind: str, headers: list[str], rows: list[list[str]]) -> bool:
    blank = [i for i, header in enumerate(headers) if not header.strip()]
    if not blank:
        return True
    # A printed row-label column can have an empty corner above it. Keep
    # the physical column and require labelled numeric series on its side.
    if kind != "table" or len(blank) != 1 or blank[0] not in (0, len(headers) - 1) or len(rows) < _MIN_BLANK_EDGE_HEADER_BODY_ROWS:
        return False
    label = blank[0]
    return all(any(ch.isalpha() for ch in row[label])
               and any(literal_number(v) is not None for c, v in enumerate(row) if c != label) for row in rows)


def _panel_valid(panel: Record) -> bool:
    box, headers, rows = panel.get("bbox"), panel.get("headers"), panel.get("rows")
    return (panel.get("kind") in {"cards", "table", "chart"} and isinstance(panel.get("title"), str)
            and bool(panel["title"].strip()) and isinstance(box, list) and len(box) == BBOX_COORDINATE_COUNT
            and all(type(v) is int and 0 <= v <= COORDINATE_SCALE for v in box) and box[0] < box[2] and box[1] < box[3]
            and isinstance(headers, list) and len(headers) >= _MIN_PANEL_HEADERS and all(isinstance(v, str) for v in headers)
            and isinstance(rows, list) and bool(rows) and all(isinstance(row, list) and len(row) == len(headers)
                and all(isinstance(v, str) for v in row) for row in rows)
            and _valid_headers(panel["kind"], headers, rows))


def _box(panel: Record, page: Rect) -> Rect:
    return Rect([v * edge / COORDINATE_SCALE for v, edge in zip(panel["bbox"], (page.width, page.height) * 2, strict=True)])


def _tokens(text: str) -> set[str]:
    # Normalize Arabic letter variants and the common inverted lam-alef sequence
    # from subset fonts before testing independent local labels.
    text = search_key(text).translate(str.maketrans("أإآىة", "ااايه"))
    text = text.replace("اال", "الا")
    return {re.sub(r"^ال(?=[ء-ي]{3})", "", w) for w in re.findall(r"[^\W\d_]+", text) if len(w) > _MAX_IGNORED_TOKEN_LENGTH}


def _label_matches(expected: set[str], words: set[str]) -> bool:
    return bool(expected) and sum(any(a == b or min(len(a), len(b)) >= _MIN_FUZZY_VISUAL_LABEL_LENGTH and SequenceMatcher(None, a, b).ratio() >= _MIN_VISUAL_LABEL_SIMILARITY
                                      for b in words) for a in expected) >= max(1, (len(expected) * 2 + 2) // 3)


def _verified_cards(panel: Record, local: list[Span]) -> bool:
    """Associate card labels and comparison values with their own positioned primary value."""
    if panel["headers"][:5] != ["المؤشر", "القيمة", "الوحدة", "الفترة", "المقارنة"]:
        return False
    anchors = []
    for label, value, *_ in panel["rows"]:
        number = _numeric(value)
        matches = [s for s in local if (_numeric(s.text) == number if number is not None else _label_matches(_tokens(value), _tokens(s.text)))]
        if len(matches) != 1:
            return False
        anchors.append(matches[0])
    if len({tuple(s.box) for s in anchors}) != len(anchors):
        return False
    for i, (label, value, unit, period, comparison) in enumerate(panel["rows"]):
        # Values in side-by-side cards share baselines; values in stacked cards
        # share x. Assign the text by its nearest primary value on both axes.
        members = [s for s in local if min(range(len(anchors)), key=lambda j: (_ANCHOR_HORIZONTAL_DISTANCE_WEIGHT * (s.x - anchors[j].x)) ** 2 + (s.y - anchors[j].y) ** 2) == i]
        joined = " ".join(s.text for s in members)
        if not _label_matches(_tokens(label), _tokens(joined)):
            return False
        if unit == "%" and "%" not in joined and "٪" not in joined:
            return False
        if unit and unit != "%" and not _label_matches(_tokens(unit), _tokens(joined)):
            return False
        numbers = {_numeric(v) for v in _NUMBER.findall(joined)}
        expected = {_numeric(v) for v in _NUMBER.findall(period + " " + comparison)}
        if not expected <= numbers:
            return False
    return True


def verified_native_grid(native: pymupdf.Page, panel: Record, spans: list[Span]) -> bool:
    """Only release regular rows independently matched to positioned native labels and values."""
    box = _box(panel, native.rect) + (-8, -8, 8, 8)
    local = [s for s in spans if box.contains(pymupdf.Point(s.x, s.y))]
    # A single dial often prints its label above the number, on a different baseline.
    if len(panel["rows"]) == 1 and panel["kind"] == "chart":
        row = panel["rows"][0]
        if len(row) == _SIMPLE_NATIVE_GRID_ROW_COLUMNS or len(row) == _NATIVE_GRID_PERCENT_ROW_COLUMNS and row[2:] == ["%", "", ""]:
            value = literal_number(row[1])
            numbers = [s.number for s in local if s.number is not None]
            if (value is not None and numbers == [value] and ("%" in row[1] or row[2:3] == ["%"])
                    and any("%" in s.text for s in local)
                    and _label_matches(_tokens(row[0]), _tokens(" ".join(s.text for s in local)))):
                return True
    if panel["kind"] == "cards":
        return _verified_cards(panel, local)
    # A row-level bag of numbers would accept swapped series, even with a
    # named stub. Non-tabular legends need an independent visual reading.
    series = {}
    measures = {c for row in panel["rows"] for c, cell in enumerate(row) if _numeric(cell) is not None}
    if len(measures) > 1 or any(not h.strip() for h in panel["headers"]):
        for c, header in enumerate(panel["headers"]):
            if c in measures:
                candidates = [s for s in local if search_key(s.text) == search_key(header)]
                if len(candidates) != 1:
                    return False
                series[c] = candidates[0]
    previous_y = -1.0
    for row in panel["rows"]:
        numbers = [_numeric(cell) for cell in row if _numeric(cell) is not None]
        labels = _tokens(" ".join(cell for cell in row if _numeric(cell) is None))
        if not numbers or not labels:
            return False
        candidates = [s for s in local if _numeric(s.text) == numbers[0] and s.y > previous_y]
        matches = []
        for anchor in candidates:
            band = [s for s in local if abs(s.y - anchor.y) <= max(12, anchor.size)]
            if series and not all(
                any(s.y > heading.y and abs(s.x - heading.x) <= max(12, s.size)
                    and all(abs(s.x - heading.x) < abs(s.x - other.x) for k, other in series.items() if k != c)
                    and s.number is not None and s.number == literal_number(row[c]) for s in band)
                for c, heading in series.items()
            ):
                continue
            values = [_numeric(s.text) for s in band]
            words = _tokens(" ".join(s.text for s in band))
            if all(values.count(v) >= numbers.count(v) for v in set(numbers)) and len(labels & words) >= max(1, (len(labels) + 1) // 2):
                matches.append(anchor)
        if len(matches) != 1:
            return False
        previous_y = matches[0].y
    return True


def _verified_existing_table(native: pymupdf.Page, page: Page, panel: Record) -> bool:
    if panel["kind"] != "table":
        return False
    box = _box(panel, native.rect)
    expected = panel["rows"]
    for table in page.tables:
        if not table.bbox or table.requires_review or (Rect(table.bbox) & box).get_area() < _MIN_TABLE_VISUAL_REGION_COVERAGE * Rect(table.bbox).get_area():
            continue
        raw = table.cells[table.header_row_count:]
        if len(raw) != len(expected):
            continue
        for rows in (raw, [r[::-1] for r in raw]):
            if all(len(a) == len(b) and all((_numeric(x) == _numeric(y)) if _numeric(x) is not None or _numeric(y) is not None
                                           else search_key(x) == search_key(y) for x, y in zip(a, b, strict=True))
                   for a, b in zip(rows, expected, strict=True)):
                return True
    return False


def _native_panel_values(native: pymupdf.Page, panel: Record, spans: list[Span]) -> bool:
    """Independently confirm the printed observations, even when axis labels are outlines."""
    box = _box(panel, native.rect) + (-8, -8, 8, 8)
    available = Counter(_numeric(s.text) for s in spans if box.contains(pymupdf.Point(s.x, s.y)) and _numeric(s.text) is not None)
    expected = Counter(_numeric(cell) for row in panel["rows"] for header, cell in zip(panel["headers"], row, strict=True)
                       if header not in {"الترتيب", "Rank", "السنة", "الفترة"} and _numeric(cell) is not None)
    return bool(expected) and expected <= available


def _same_panel(a: Record, b: Record, page: Rect) -> bool:
    if b.get("kind") != a["kind"] or len(a["headers"]) != len(b["headers"]) or len(a["rows"]) != len(b["rows"]):
        return False
    first, second = _box(a, page), _box(b, page)
    if (first & second).get_area() < _MIN_RELATED_VISUAL_BOX_OVERLAP * min(first.get_area(), second.get_area()):
        return False
    # Two independent readings of a labelled share diagram may use
    # different bilingual headers or read the icons in a different order.
    if len(a["headers"]) == _COMPARISON_CHART_HEADERS and len(a["rows"]) >= _MIN_CHART_COMPARISON_ROWS and a["kind"] == "chart":
        def shares(panel: Record) -> dict[Decimal, set[str]]:
            pairs = {}
            for label, value in panel["rows"]:
                number = _numeric(value)
                if not value.endswith("%") or number is None or not 0 <= number <= PERCENT or number in pairs:
                    return {}
                pairs[number] = {search_key(part) for part in label.split("/") if part.strip()}
            return pairs
        x, y = shares(a), shares(b)
        if x and x.keys() == y.keys() and abs(sum(x) - PERCENT) <= 1 and all(x[k] & y[k] for k in x):
            return True
    if [search_key(h) for h in a["headers"]] != [search_key(h) for h in b["headers"]]:
        return False
    def key(row: list[str]) -> tuple[str, ...]:
        return tuple(str(number) if (number := _numeric(value)) is not None else search_key(value) for value in row)
    return Counter(map(key, a["rows"])) == Counter(map(key, b["rows"]))


def request_visual_page(native: pymupdf.Page, page: Page, reader: VLLM) -> Record:
    """Call the configured consumer's reader once with the complete page, retaining the response."""
    zoom = min(_MAX_PAGE_RENDER_SCALE, _PAGE_RENDER_EDGE_PIXELS / max(native.rect.width, native.rect.height))
    image = native.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False).tobytes("png")
    record = {"locator": f"page:{page.page_idx + 1}:visual-page-review", "task": "visual_page", "page": page.page_idx + 1,
              "scope": "page", "model": reader.model, "image_sha256": hashlib.sha256(image).hexdigest(), "requires_review": True}
    cover = native.parent[0].get_text() if native.parent else ""
    years = set(re.findall(r"(?:بيانات\s*((?:19|20)\d{2})|((?:19|20)\d{2})\s*بيانات)", cover))
    if len(years) == 1:
        record["reference_year"] = int(next(v for v in next(iter(years)) if v))
    try:
        response = usage.model_request("page", page.page_idx + 1, lambda: reader.review_visual_page(image))
    except (OSError, RuntimeError, ValueError) as exc:
        return {**record, "status": "incomplete", "reason": "request_failed", "error": type(exc).__name__}
    panels = response.get("panels", []) if isinstance(response, dict) else []
    if (isinstance(response, dict) and response.get("panels") == [] and response.get("uncertain") == []
            and page.processing.get("visual_auto_reason") and not page.processing.get("visual_page_review", {}).get("required")):
        return {**record, "status": "skipped", "requires_review": False, "reason": "no_statistical_panel", "result": response}
    if not isinstance(panels, list) or not panels or not all(isinstance(p, dict) and _panel_valid(p) for p in panels):
        return {**record, "status": "incomplete", "reason": "invalid_panel_grid", "result": response}
    return {**record, "status": "partial" if response.get("uncertain") else "candidate", "result": response}


def _verified_panels(native: pymupdf.Page, page: Page, panels: list[Record]) -> tuple[dict[int, Record], set[int]]:
    visual = PositionedVisual(native)
    verifier = ComparisonVerifier(visual)
    accepted = {}
    conflicts = set()
    for i, panel in enumerate(panels):
        box = _box(panel, native.rect) + (-8, -8, 8, 8)
        comparison = verifier.check(panel, box)
        if comparison:
            accepted[i] = comparison
        elif verifier.applies(panel):
            # A second model reading must never override contradictory legend evidence.
            conflicts.add(i)
        elif verified_native_grid(native, panel, visual.spans) or _verified_existing_table(native, page, panel):
            accepted[i] = panel
    return accepted, conflicts


def confirm_visual_panels(native: pymupdf.Page, page: Page, record: Record, reader: VLLM) -> Record:
    """Retry only a page with native numbers but unresolved graphical labels or units."""
    if record.get("status") != "candidate":
        return record
    panels = record["result"]["panels"]
    spans = PositionedVisual(native).spans
    verified, conflicts = _verified_panels(native, page, panels)
    if isinstance(reader, VLLM) and reader.page_context:
        from .visual_bindings import verify_bindings

        check = verify_bindings(native, reader, panels, [
            i for i in range(len(panels)) if i not in verified and i not in conflicts
        ])
        if check:
            return {**record, "panel_confirmation": check, "confirmed_panels": check["confirmed_panels"]}
    pending = [i for i, panel in enumerate(panels) if panel["kind"] in {"chart", "cards"}
               and i not in verified and i not in conflicts and _native_panel_values(native, panel, spans)]
    if not pending:
        return record
    confirmation = request_visual_page(native, page, reader)
    accepted = []
    if confirmation["status"] == "candidate":
        for i in pending:
            if sum(_same_panel(panels[i], candidate, native.rect) for candidate in confirmation["result"]["panels"]) == 1:
                accepted.append(i)
    return {**record, "panel_confirmation": confirmation, "confirmed_panels": accepted}


def _grid(panel: Record, page_headings: list[str], reference_year: int | None = None) -> tuple[list[list[str]], list[list[str]]]:
    headers = panel["headers"].copy()
    # Keep the original blank corner in the review record. Give its verified
    # row labels a dimension name for Markdown and retrieval.
    for i, header in enumerate(headers):
        if not header.strip():
            headers[i] = (VOCABULARY["category_header_ar"] if re.search("[ء-ي]", panel["title"])
                          else catalog("en")["evidence.category_bilingual"])
    rows = [row.copy() for row in panel["rows"]]
    if [h.casefold() for h in headers] == ["indicator", "value", "unit", "period", "comparison"]:
        for row in rows:
            if row[2] == "%" and literal_number(row[1]) is not None and not row[1].endswith("%"):
                row[1] += "%"
    paths = [[h] for h in headers]
    period_text = " ".join([panel["title"], *page_headings, *panel.get("notes", [])])
    periods = set(_YEAR.findall(period_text))
    quarters = set(re.findall(r"الربع\s+(?:الأول|الثاني|الثالث|الرابع)|\bQ[1-4]\b", period_text, re.I))
    # Units printed on a stub header describe the observations, not their labels.
    stub = re.fullmatch(r"(.+?)\s*\(([^()]+)\)", headers[0])
    if stub and monetary_unit(stub[2]) and all(_YEAR.search(h) for h in headers[1:]):
        headers[0] = stub[1]
        paths[0] = [stub[1]]
        for row in rows:
            if row[0] and not monetary_unit(row[0]):
                row[0] += " (" + stub[2] + ")"
    if not periods and reference_year:
        periods.add(str(reference_year))
    for c, header in enumerate(headers):
        years = _YEAR.findall(header)
        if len(years)==1 and re.search(r"الربع|quarter|\bQ[1-4]",header,re.I):
            paths[c] = [years[0],header.replace(years[0],"").strip(" -/()")]
        if header in {"الفترة", "السنة", "Period", "Year"}:
            for row in rows:
                if re.fullmatch(r"(?:عام\s*)?(?:19|20)\d{2}\s*م?", row[c]):
                    row[c] = _YEAR.search(row[c])[0]
                elif panel["kind"] == "cards" and len(periods) == 1 and not _YEAR.search(row[c]):
                    period = next(iter(periods))
                    row[c] = f"{period} ({row[c]})" if row[c] else period
        if "نسبة التغير" in header and "%" not in header:
            headers[c] += " (%)"
            paths[c] = [headers[c]]
        if c and not any(_YEAR.search(h) for h in headers) and header not in {"الفترة", "السنة", "العام", "الترتيب", "Rank"} and len(periods) == 1 and panel["kind"] != "cards" and not _YEAR.findall(header):
            if all(_numeric(row[c]) is not None for row in rows):
                paths[c] = [next(iter(periods)), *sorted(quarters if len(quarters)==1 else ()), headers[c]]
        for row in rows:
            if _numeric(row[c]) is not None and (row[c][:1] in "▲▼▬↑↓" or re.match(r"^[+-]\s+\d", row[c])):
                row[c] = row[c].lstrip("▲▼▬↑↓ ").strip().replace("- ", "-").replace("+ ", "+")
            if panel["kind"] == "chart" and "عدد" in header and re.fullmatch(r"\([\d,]+\)", row[c]):
                row[c] = row[c][1:-1]
    return [headers, *rows], paths


def _observations(table: Table) -> dict[tuple[int, int], tuple[str, Decimal, bool]]:
    """Match columns and transposed year rows without treating a year as an observation."""
    if not table.cells or not table.header_row_count:
        return {}
    header = table.cells[table.header_row_count - 1]
    years = {c for c, v in enumerate(header) if v.strip().casefold() in {"year", "السنة", "العام"}}
    result = {}
    for r, row in enumerate(table.cells[table.header_row_count:], table.header_row_count):
        period = next((row[c] for c in years if c < len(row) and _YEAR.fullmatch(row[c])), "")
        for c, cell in enumerate(row):
            number = literal_number(cell)
            if c in years or number is None:
                continue
            label = header[c].strip() if c < len(header) else ""
            change = label.casefold() in {"change", "التغير", "reported change magnitude", "مقدار التغير المنشور"}
            axis = label if _YEAR.fullmatch(label) else period
            result[r, c] = ("change" if change else axis, abs(number) if change else number,
                            cell.strip().endswith(("%", "٪")))
    return result


def _keep_local_tables(page: Page, blocks: list[Block]) -> list[Table]:
    """A withheld panel or omitted row cannot displace reliable local observations."""
    replacements = [(t, Counter(_observations(t).values())) for t in blocks if isinstance(t, Table) and not t.requires_review]
    retained = []
    for table in page.tables:
        if (table.requires_review or not table.header_row_count or len(table.cells) <= table.header_row_count
                or len(table.cells[0]) < _MIN_LOCAL_VISUAL_TABLE_COLUMNS):
            continue
        values = _observations(table)
        if not values:
            continue
        covered = set()
        for t, available in replacements:
            if not t.bbox or not table.bbox:
                continue
            first, second = Rect(t.bbox), Rect(table.bbox)
            if (first & second).get_area() < _MIN_VISUAL_PAIR_OVERLAP * min(first.get_area(), second.get_area()):
                continue
            for coord, value in values.items():
                if coord not in covered and available[value] > 0:
                    covered.add(coord)
                    available[value] -= 1
        if not covered:
            retained.append(table)
        elif len(covered) < len(values):
            # Preserve coordinates, labels and years. The complete original
            # remains in original_blocks, including cells already released.
            cells = [row.copy() for row in table.cells]
            for r, c in covered:
                cells[r][c] = ""
            retained.append(replace(table, cells=cells, original_text=table.text,
                                    text="\n".join(" | ".join(row) for row in cells)))
    return retained


def apply_visual_page(native: pymupdf.Page, page: Page, record: Record, *, approved: set[int] | None = None) -> tuple[Page, list[Record]]:
    """Show the reconstructed panels and keep original extraction plus complete visual provenance.

    Unverified model panels remain visible for review and are withheld from numeric indexing.
    A footnote warning does not invalidate independently verified rows. Explicit approval is supplied by an
    independent page reviewer, never taken from the model response.
    """
    result = record.get("result", {})
    panels = result.get("panels", [])
    warnings = result.get("uncertain", [])
    footnote_only = bool(warnings) and all(isinstance(w, str) and re.search(r"حاشية|footnote", w, re.I)
                                           and not re.search(r"\d", w) for w in warnings)
    if (record.get("status") not in {"candidate", "partial"} or (warnings or record.get("status") == "partial") and not footnote_only
            or not panels or not all(_panel_valid(p) for p in panels)):
        return page, [record]
    verified = {}
    if approved is None:
        verified, conflicts = _verified_panels(native, page, panels)
        approved = set(verified)
        approved.update(set(record.get("confirmed_panels", [])) - conflicts)
        method = "positioned_native_row_verification"
    else:
        method = "independent_full_page_visual_reading"
    number = page.page_idx + 1
    prefix = f"page:{number}:visual-panel"
    headings = [s for s in result.get("headings", []) if isinstance(s, str) and s.strip()]
    blocks = [Block(number, f"{prefix}:heading:{i}", None, text, role="paragraph_title") for i, text in enumerate(headings, 1)]
    pending = [{"panel": i, **cell} for i, p in verified.items() for cell in p.get("pending_cells", [])]
    complete = len(approved) == len(panels) and not pending
    records = [{**record, "status": "verified" if complete else "candidate", "approved_panels": sorted(approved),
                "requires_review": not complete or bool(warnings), "pending_cells": pending,
                "original_blocks": [b.to_dict() for b in page.blocks], "original_text": page.text}]
    for i, panel in enumerate(panels):
        panel = verified.get(i, panel)
        locator = f"{prefix}:{i + 1}"
        cells, paths = _grid(panel, headings, record.get("reference_year"))
        units = [note for note in panel.get("notes", []) if monetary_unit(note)]
        if len(units) == 1:
            for column, path in enumerate(paths):
                if _YEAR.fullmatch(cells[0][column]):
                    path.append(units[0])
        box = tuple(_box(panel, native.rect))
        blocks.append(Block(number, locator + ":title", None, panel["title"], role="caption"))
        blocks.append(Table(number, locator, box, "\n".join(" | ".join(row) for row in cells), cells, 1, paths,
                            f"page-{number:04d}-panel-{i+1:03d}.csv", requires_review=i not in approved))
        for j, note in enumerate(panel.get("notes", [])):
            if note.strip():
                blocks.append(Block(number, f"{locator}:note:{j}", None, note, role="footnote"))
        if i in approved:
            kind = "card" if panel["kind"] == "cards" else panel["kind"]
            panel_method = "repeated_full_page_review_with_native_values" if i in record.get("confirmed_panels", []) else method
            if "pending_cells" in panel:
                panel_method = "positioned_color_legend"
            records.append({"locator": locator, "task": kind, "status": "verified", "model": record.get("model"),
                            "page": number, "scope": "page", "image_sha256": record.get("image_sha256"),
                            "verified_grid": {"locator": locator, "source_kind": kind, "method": panel_method, "cells": cells}})
    retained = _keep_local_tables(page, blocks)
    records[0]["retained_local_tables"] = [table.locator for table in retained]
    blocks.extend(retained)
    printed = page.printed_page
    for i, text in enumerate(result.get("text", [])):
        if text.strip().isdigit() and len(text.strip()) <= _MAX_NUMERIC_PANEL_TITLE_LENGTH:
            printed = int(text.strip())
        elif text.strip():
            blocks.append(Block(number, f"{prefix}:text:{i}", None, text))
    # A single compressed source view preserves the visual context of the whole page.
    pix = native.get_pixmap(matrix=pymupdf.Matrix(_SUPPLEMENT_RENDER_SCALE, _SUPPLEMENT_RENDER_SCALE), colorspace=pymupdf.csRGB, alpha=False)
    blocks.append(Image(number, f"{prefix}:source", tuple(native.rect), "", f"page-{number:04d}-visual-source.jpg",
                        pix.width, pix.height, pix.tobytes("jpeg", jpg_quality=83), role="page_preview"))
    plan = {**page.processing, "visual_page_review": {**page.processing.get("visual_page_review", {}),
            "required": not complete, "status": records[0]["status"], "panels": len(panels), "verified_panels": len(approved),
            "warnings": warnings, "pending_cells": pending}}
    return replace(page, blocks=blocks, text="\n\n".join(b.text for b in blocks if b.text), printed_page=printed, processing=plan), records


def supplement_visuals(native: pymupdf.Page, page: Page, reader: VLLM, targets: list[Record]) -> tuple[Page,list[Record]]:
    """Keep native grids on mixed pages. Ask only for unbound printed observations."""
    zoom = min(_MAX_PAGE_RENDER_SCALE,_PAGE_RENDER_EDGE_PIXELS/max(native.rect.width,native.rect.height))
    image = native.get_pixmap(matrix=pymupdf.Matrix(zoom,zoom),alpha=False).tobytes("png")
    number = page.page_idx+1
    record:Record = {"locator":f"page:{number}:visual-page-review","page":number,"task":"visual_page",
        "image_sha256":hashlib.sha256(image).hexdigest(),"model":reader.model,"scope":"page","supplement":True,
        "requires_review":True,"status":"incomplete"}
    try:
        response = usage.model_request("page",number,lambda:reader.review_visual_page(image,supplement=True))
    except (OSError, RuntimeError, ValueError) as exc:
        return page,[{**record,"reason":"request_failed","error":type(exc).__name__}]
    record["result"]=response
    if not isinstance(response,dict) or not isinstance(response.get("panels"),list):
        return page,[record]
    panels=response["panels"]
    if not panels or not all(isinstance(p,dict) and _panel_valid(p) for p in panels):
        return page,[{**record,"reason":"no_printed_observations" if not panels else "invalid_panel_grid"}]
    valid=[]
    for panel in panels:
        if panel["kind"]=="table":
            continue
        bounds=_box(panel,native.rect)
        if any((bounds & _box(other,native.rect)).get_area()>_MIN_DUPLICATE_SUPPLEMENT_OVERLAP*bounds.get_area() and
               panel["rows"]==other["rows"] for other in valid):
            continue
        if any(t.bbox and ":native:" in t.locator and (bounds&Rect(t.bbox)).get_area()>_MIN_NATIVE_TABLE_SUPPLEMENT_OVERLAP*bounds.get_area()
               for t in page.tables):
            continue
        valid.append(panel)
    if not valid:
        return page,[{**record,"reason":"no_additional_panel"}]
    from .visual_bindings import verify_bindings

    check=verify_bindings(native,reader,valid,list(range(len(valid))))
    accepted=set(check.get("confirmed_panels",[]))
    # Retain conflicting readings for audit. Do not replace a local table by a
    # model restatement or restore an observation contradicted by the legend.
    _,conflicts=_verified_panels(native,page,valid)
    accepted-=conflicts
    from .vector_evidence import reconcile_unplaced

    for i in sorted(accepted):
        if response.get("uncertain"):
            valid[i]=reconcile_unplaced(native,valid[i],_box(valid[i],native.rect))
        panel=valid[i]
        if len(panel["headers"])==_COMPARISON_CHART_HEADERS and re.search(r"\brate\b|نسبة",panel["title"],re.I):
            repeat=check["readings"][f"panel_{i}"]["values"]
            if len(repeat)==len(panel["rows"]) and all(s.endswith("%") for s in repeat):
                valid[i]={**panel,"rows":[[row[0],s] for row,s in zip(panel["rows"],repeat,strict=True)]}
    record.update(status="candidate",confirmed_panels=sorted(accepted),panel_confirmation=check,
                  result={**response,"panels":valid},original_response=response)
    if not accepted:
        return page,[record]
    # Per-panel checks isolate uncertain siblings. Only release individually
    # re-read cells with unambiguous labels and complete literal support.
    clean={**record,"result":{**record["result"],"uncertain":[],"headings":[],"text":[]}}
    built,logs=apply_visual_page(native,replace(page,blocks=[]),clean,approved=accepted)
    logs[0].update(original_blocks=[b.to_dict() for b in page.blocks],original_text=page.text,result=record["result"])
    for r in logs[1:]:
        panel=valid[int(r["locator"].rsplit(":",1)[1])-1]
        if panel.get("vector_links"):
            r["verified_grid"].update(method="native_vector_area_and_legend_with_printed_values", vector_links=panel["vector_links"])
    verified={r["locator"] for r in logs[1:]}
    extra=[b for b in built.blocks if any(b.locator==loc or b.locator.startswith(loc+":") for loc in verified)]
    covered=[Rect(b.bbox) for b in extra if isinstance(b,Table) and b.bbox]
    remove={a["locator"] for a in targets if a.get("bbox") and
            (a["role"]=="chart" or "no_data_rows" in a.get("review_reasons",[])) and
            any((Rect(a["bbox"])&box).get_area()>_MIN_COVERED_VISUAL_OVERLAP*min(Rect(a["bbox"]).get_area(),box.get_area()) for box in covered)}
    if len(accepted)==len(valid):
        remove.update(b.locator for b in page.images if b.role=="chart" and b.bbox and
                      any((Rect(b.bbox)&box).get_area()>_MIN_COVERED_BLOCK_OVERLAP*Rect(b.bbox).get_area() for box in covered))
    blocks=[b for b in page.blocks if b.locator not in remove]+extra
    plan={**page.processing,"visual_page_review":built.processing["visual_page_review"]}
    if response.get("uncertain"):
        plan["visual_page_review"].update(required=True,warnings=response["uncertain"])
        logs[0].update(status="partial",requires_review=True)
    return replace(page,blocks=blocks,text="\n\n".join(b.text for b in blocks if b.text),processing=plan),logs
