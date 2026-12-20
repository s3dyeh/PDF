"""Close a review only with corroborating source evidence. Keep the original decision."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pymupdf

    from .pdf import Page, ParseResult, Table
from calendar import month_abbr
from copy import deepcopy
from dataclasses import replace

from .defaults import BYTE_MAX
from .pdf import Block, Image
from .statistical_audit import number

# Extraction tolerances and evidence requirements.
_SPLIT_LABEL_COLUMN_SPAN = 2
_MIN_SPLIT_LABEL_PEERS = 2
_MIN_MULTI_COLUMN_NATIVE_LABEL_SPAN = 3
_MIN_NATIVE_LABEL_PEERS = 2
_MIN_REPAIR_LABEL_COLUMN_INDEX = 3
_MIN_VECTOR_MATCH_ROW_COLUMNS = 2
_MIN_VECTOR_MATCH_LINKS = 2
_MIN_MONTH_MATCH_WORDS = 2
_MIN_AXIS_TABLE_ROWS = 2
_MIN_AXIS_TABLE_COLUMNS = 3
_MIN_REVIEW_LINE_WORDS = 3
_MIN_REVIEW_PANEL_HEADERS = 3
_MIN_REVIEW_LABEL_GAP_POINTS = 3
_MIN_REPEATED_RASTER_SAMPLES = 3
_MAX_PEER_VALUE_X_DELTA_POINTS = 4
_MIN_REVIEW_POINTS = 4

_MAX_REVIEW_LABEL_OFFSET_SPREAD_POINTS = 10
_MAX_CHART_TABLE_EDGE_DELTA_POINTS = 10
_MIN_REVIEW_SAMPLE_CONTRAST = 50
_MIN_LIGHT_PIXEL_CHANNEL_VALUE = 190
_MARK_BASELINE_TOLERANCE_POINTS = 1.5
_SECTION_HEADER_HEIGHT_RATIO = 0.1
_PAGE_HEADER_MAX_BOTTOM_RATIO = 0.1



def _close(review: dict, reason: str, **evidence: object) -> None:
    review["resolution"] = dict(method=reason, prior_status=review["status"], **evidence)
    for field in ("uncertain", "reason"):
        if field in review:
            review["resolution"][field] = review.pop(field)
    review.update(status="verified", requires_review=False)


def split_label_spans(table: Table, readings: dict) -> Table:
    """Only split an edge label if neighbours establish both roles and another reader confirms the number."""
    cells = deepcopy(table.cells)
    removed = []
    for span in table.cell_spans:
        i, j, h, w = span
        if h != 1 or w != _SPLIT_LABEL_COLUMN_SPAN or not j or j + 2 != len(cells[i]) or cells[i][-1] or (i, j) not in readings:
            continue
        label, sep, value = cells[i][j].rpartition("\n")
        if not sep or not re.search("[ء-ي]", label) or not re.search("[a-zA-Z]", cells[i][0]):
            continue
        peers = sum(
            1
            for row in cells
            if len(row) == j + 2 and re.search("[ء-ي]", row[-1]) and re.fullmatch(r"-?[\d,.]+", row[j])
        )
        if peers < _MIN_SPLIT_LABEL_PEERS or not re.fullmatch(r"-?[\d,.]+", value) or number(value) != number(readings[i, j]):
            continue
        cells[i][j:] = [value, label]
        removed.append(span)
    if not removed:
        return table
    return replace(
        table,
        cells=cells,
        cell_spans=[s for s in table.cell_spans if s not in removed],
        original_text=table.original_text or table.text,
        text="\n".join(" | ".join(r) for r in cells),
    )


def repair_native_label_spans(native: pymupdf.Page, page: Page) -> Page:
    """Use the printed row and neighbouring baselines to recover an edge value."""
    from collections import defaultdict

    from .pdf import Table
    from .statistical_panels import marks

    if not any(t.cell_spans for t in page.tables):
        return page
    positioned = list(marks(native))
    blocks = []
    for block in page.blocks:
        if not isinstance(block, Table) or not block.bbox or not block.cell_spans or block.value_boxes:
            blocks.append(block)
            continue
        x0, y0, x1, y1 = block.bbox
        lines = defaultdict(list)
        for mark in sorted(positioned, key=lambda s: s.y):
            if mark.number is None or not (x0 < mark.x < x1 and y0 < mark.y < y1):
                continue
            baseline = next((y for y in lines if abs(y - mark.y) < _MARK_BASELINE_TOLERANCE_POINTS), mark.y)
            lines[baseline].append(mark)
        rows = [sorted(line, key=lambda s: s.x) for line in lines.values()]

        def locate(values: list[str]) -> list:
            try:
                expected = [number(v) for v in values]
            except ValueError:
                return []
            hits = [
                line[start : start + len(expected)]
                for line in rows
                for start in range(len(line) - len(expected) + 1)
                if [m.number for m in line[start : start + len(expected)]] == expected
            ]
            return hits[0] if len(hits) == 1 else []

        readings = {}
        packed = {}
        for i, j, h, w in block.cell_spans:
            row = block.cells[i]
            if (
                h == 1
                and w >= _MIN_MULTI_COLUMN_NATIVE_LABEL_SPAN
                and i >= block.header_row_count
                and j == 1
                and j + w == len(row) - 1
                and re.search("[a-zA-Z]", row[0])
                and re.search("[ء-ي]", row[-1])
                and not any(row[j + 1 : j + w])
            ):
                # A single collapsed numeric band must be detected even when
                # every other row is rectangular.
                fragment, _, values = row[j].rpartition("\n")
                values = values.split()
                if len(values) == w and (not fragment or re.fullmatch("[ء-ي]", fragment.strip())):
                    hit = locate(values)
                    if hit:
                        peers = [
                            locate(peer[j : j + w])
                            for peer in block.cells[block.header_row_count :]
                            if len(peer) == len(row) and peer is not row
                        ]
                        if (
                            sum(
                                bool(peer) and all(abs(a.x - b.x) < _MAX_PEER_VALUE_X_DELTA_POINTS for a, b in zip(hit, peer, strict=True))
                                for peer in peers
                            )
                            >= _MIN_NATIVE_LABEL_PEERS
                        ):
                            corrected = list(row)
                            corrected[j : j + w] = values
                            if fragment:
                                from .book import normalize_for_search

                                source = normalize_for_search(native.get_text())
                                labels = row[-1].splitlines()
                                possible = [
                                    k
                                    for k, line in enumerate(labels)
                                    if len(line.split()) >= _MIN_REVIEW_LINE_WORDS
                                    and source.count(normalize_for_search(" ".join(line.split()[-3:]) + fragment)) == 1
                                ]
                                if len(possible) == 1:
                                    labels[possible[0]] += fragment
                                    corrected[-1] = "\n".join(labels)
                                else:
                                    continue
                            packed[i] = (corrected, [i, j, h, w])
                            continue
            if h != 1 or w != _SPLIT_LABEL_COLUMN_SPAN or j < _MIN_REPAIR_LABEL_COLUMN_INDEX or j + 2 != len(block.cells[i]) or block.cells[i][-1]:
                continue
            label, separator, value = block.cells[i][j].rpartition("\n")
            if not separator or not re.search("[ء-ي]", label):
                continue
            hit = locate([*block.cells[i][1:j], value])
            if not hit:
                continue
            peers = 0
            for row in block.cells[block.header_row_count :]:
                if len(row) != j + 2 or not re.search("[ء-ي]", row[-1]):
                    continue
                peer = locate(row[1 : j + 1])
                if peer and all(abs(a.x - b.x) < _MAX_PEER_VALUE_X_DELTA_POINTS for a, b in zip(hit, peer, strict=True)):
                    peers += 1
                if peers >= _MIN_NATIVE_LABEL_PEERS:
                    readings[i, j] = hit[-1].text
                    break
        fixed = split_label_spans(block, readings)
        if packed:
            cells = deepcopy(fixed.cells)
            spans = list(fixed.cell_spans)
            for i, (row, span) in packed.items():
                cells[i] = row
                spans.remove(span)
            fixed = replace(
                fixed,
                cells=cells,
                cell_spans=spans,
                original_text=fixed.original_text or fixed.text,
                text="\n".join(" | ".join(row) for row in cells),
            )
        blocks.append(fixed)
    if all(old is new for old, new in zip(page.blocks, blocks, strict=True)):
        return page
    return replace(page, blocks=blocks, text="\n\n".join(b.text for b in blocks if b.text))


def _vector_matches(page: Page, review: dict, reviews: dict) -> list:
    plan = page.processing.get("visual_page_review", {})
    result = review.get("result", {})
    warnings = result.get("uncertain")
    if (
        not warnings
        or len(warnings) != 1
        or warnings != plan.get("warnings")
        or plan.get("pending_cells")
        or review.get("pending_cells")
        or plan.get("verified_panels") != len(result.get("panels", []))
    ):
        return []
    message = warnings[0]
    links = []
    for t in page.tables:
        child = reviews.get(t.locator, {})
        grid = child.get("verified_grid", {})
        if child.get("status") != "verified" or grid.get("cells") != t.cells or t.requires_review:
            continue
        for row in grid.get("vector_links", []):
            if (
                row in t.cells
                and len(row) >= _MIN_VECTOR_MATCH_ROW_COLUMNS
                and row[1] in message
                and any(x.strip() in message for x in row[0].split("/") if x.strip())
            ):
                links.append(row)
    if len(links) < _MIN_VECTOR_MATCH_LINKS or len({x[1] for x in links}) != len(links):
        return []
    # A warning about another amount or an unrelated uncertainty must survive.
    if not re.fullmatch(r"[^.;!?]*\bassociations?\b[^.;!?]*\bambiguous\.?", message, re.I):
        return []
    if set(re.findall(r"\d[\d,]*", message)) != {v.strip("%") for row in links for v in row[1:]}:
        return []
    return links


def matched_months(panel: dict, records: list) -> list[str]:
    headers = panel.get("headers", [])
    if len(headers) < _MIN_REVIEW_PANEL_HEADERS or not panel.get("rows") or panel.get("notes"):
        return []
    result = []
    for row in panel["rows"]:
        if len(row) != len(headers):
            return []
        words = set(re.findall("[ء-ي]+", row[0]))
        if len(words) < _MIN_MONTH_MATCH_WORDS:
            return []
        for header, value in zip(headers[1:], row[1:], strict=True):
            months = [m for m in range(1, 13) if re.search(r"\b" + month_abbr[m] + r"\b", header)]
            years = re.findall(r"\b20\d\d\b", header)
            if len(months) != 1 or len(years) != 1:
                return []
            period = f"{years[0]}-{months[0]:02d}"
            matches = [
                f
                for f in records
                if f["period_label"] == period
                and f["unit"] in {"count", "No."}
                and words == set(re.findall("[ء-ي]+", f["subject_ar"].split(" / ")[0]))
            ]
            if len(matches) != 1 or number(matches[0]["readback"]) != number(value):
                return []
            result.append(matches[0]["ref"])
    return result if len(set(result)) == len(result) else []


def local_review_records(doc: ParseResult) -> dict:
    """Index released monthly cells by their explicit source headers for reconciliation."""
    from collections import defaultdict

    evidence = doc.pre_ingest(extract_sentences=False, build_index=False, build_graph=False)
    tables = {t["id"]: t for t in evidence.tables}
    records = defaultdict(list)
    for fact in evidence.table_facts:
        if "numeric_value" not in fact:
            continue
        table = tables[fact["table_id"]]
        if table.get("requires_review"):
            continue
        group = records[table["page"]]
        path = " ".join(fact.get("column_path", []))
        if re.search(r"\b(?:total|changes?|end)\b|نهاية|التغير", path, re.I):
            continue
        subject = fact.get("subject_ar", "")
        date = path + " " + subject
        years = set(re.findall(r"\b20\d\d\b", date))
        if fact.get("year"):
            years.add(str(fact["year"]))
        months = {m for m in range(1, 13) if re.search(r"\b" + month_abbr[m] + r"\b", date, re.I)}
        if len(years) != 1 or len(months) != 1 or fact.get("unit_kind") != "count":
            continue
        group.append(
            dict(
                subject_ar=subject,
                unit="count",
                readback=fact["numeric_value"],
                period_label=f"{years.pop()}-{months.pop():02d}",
                ref=fact["id"],
            )
        )
    return records


def _ticks(image: Image, native: pymupdf.Page, section: str) -> list[str]:
    from .statistical_panels import marks

    a, b, c, d = image.bbox
    points = [s for s in marks(native) if s.number is not None and a < s.x < c and b < s.y < d]
    points = [
        s
        for s in points
        if not (s.y < b + (d - b) * _SECTION_HEADER_HEIGHT_RATIO and re.search(r"[A-Za-z]" + re.escape(s.text) + r"\b", section))
    ]
    if len(points) < _MIN_REVIEW_POINTS:
        return []
    points.sort(key=lambda p: number(p.text))
    vals = [number(p.text) for p in points]
    steps = {v - u for u, v in zip(vals, vals[1:])}
    if len(steps) != 1 or not min(steps):
        return []
    for pos, align in (("x", "y"), ("y", "x")):
        offsets = [getattr(p, align) for p in points]
        coords = [getattr(p, pos) for p in points]
        gaps = [j - i for i, j in zip(coords, coords[1:])]
        if max(offsets) - min(offsets) < _MAX_REVIEW_LABEL_OFFSET_SPREAD_POINTS and max(gaps) - min(gaps) < 1 and abs(min(gaps)) > _MIN_REVIEW_LABEL_GAP_POINTS:
            return [p.text for p in points]
    return []


def _unlabelled_axis(review: dict) -> bool:
    warnings = review.get("uncertain", [])
    return bool(warnings) and all(
        re.search(r"\b(?:no|not|without)\b", warning, re.I)
        and re.search(r"\b(?:printed|print|estimating|estimation)\b", warning, re.I)
        and re.search(r"\b(?:values?|bars?|labels?)\b", warning, re.I)
        and not re.search(r"\b(?:unreadable|illegible|ambiguous|obscured)\b", warning, re.I)
        for warning in warnings
    )


def _axes(page: Page, native: pymupdf.Page, reviews: dict) -> Page:
    charts = sorted((b for b in page.images if b.role == "chart"), key=lambda b: b.bbox[0])
    if not charts or any(b.chart_data or b.visual_rows for b in charts):
        return page
    for t in page.tables:
        review = reviews.get(t.locator, {})
        cells = review.get("cells", [])
        if (
            not review.get("requires_review")
            or review.get("task") != "table"
            or not _unlabelled_axis(review)
            or len(cells) < _MIN_AXIS_TABLE_ROWS
            or "Value" not in cells[0]
            or len(cells[0]) < _MIN_AXIS_TABLE_COLUMNS
            or any(len(row) != len(cells[0]) for row in cells[1:])
            or cells[0][0] != "Section"
            or any(row[cells[0].index("Value")] for row in cells[1:])
        ):
            continue
        sections = list(dict.fromkeys(r[0] for r in cells[1:]))
        if len(sections) != len(charts) or any(s not in t.text for s in sections):
            continue
        if any(abs(chart.bbox[1] - t.bbox[1]) > _MAX_CHART_TABLE_EDGE_DELTA_POINTS or abs(chart.bbox[3] - t.bbox[3]) > _MAX_CHART_TABLE_EDGE_DELTA_POINTS for chart in charts):
            continue
        replacements = {}
        for chart, section in zip(charts, sections, strict=True):
            item = reviews.get(chart.locator, {})
            if (
                item.get("reason") not in {"no_printed_observations", "no_rectangular_data_grid"}
                or not _unlabelled_axis(item)
                or item.get("cells")
                or item.get("image_sha256") != review.get("image_sha256")
            ):
                break
            ticks = _ticks(chart, native, section)
            if not ticks or not all(x in t.text for x in ticks):
                break
            replacements[chart.locator] = replace(
                chart,
                chart_data=dict(
                    method="axis_only",
                    title=section,
                    verified_ticks=ticks,
                    series=[],
                    categories=list(dict.fromkeys(row[2] for row in cells[1:] if row[0] == section)),
                ),
            )
        if len(replacements) != len(charts):
            continue
        for loc, b in replacements.items():
            _close(reviews[loc], "axis_only", ticks=b.chart_data["verified_ticks"])
        _close(review, "chart_labels_only", source_grid=t.to_dict())
        replacements[t.locator] = Block(
            t.page_number,
            t.locator,
            t.bbox,
            "\n".join(dict.fromkeys(" · ".join(v for v in row if v) for row in cells[1:])),
            role="caption",
            original_text=t.text,
        )
        return replace(page, blocks=[replacements.get(b.locator, b) for b in page.blocks])
    return page


def _repeating_header(pdf: pymupdf.Document, native: pymupdf.Page, segments: list) -> bool:
    import pymupdf

    if not segments:
        return False

    def raster(pg: pymupdf.Page, box: list) -> bytes:
        return pg.get_pixmap(matrix=pymupdf.Matrix(3, 3), clip=pymupdf.Rect(box), colorspace=pymupdf.csGRAY).samples

    for seg in segments:
        box = seg["bbox"]
        if box[3] > _PAGE_HEADER_MAX_BOTTOM_RATIO * native.rect.height or re.search(r"\d", seg["text"]):
            return False
        sample = raster(native, box)
        if not sample or max(sample) - min(sample) < _MIN_REVIEW_SAMPLE_CONTRAST:
            return False
        if sum(raster(pdf[i], box) == sample for i in range(min(len(pdf), 32)) if i != native.number) < _MIN_REPEATED_RASTER_SAMPLES:
            return False
    return True


def resolve(doc: ParseResult, pdf: pymupdf.Document, records: dict) -> ParseResult:
    import pymupdf

    reviews = {r["locator"]: deepcopy(r) for r in doc.vision_reviews}
    pages = []
    for page in doc.pages:
        n = page.page_idx + 1
        native = pdf[n - 1]
        plan = deepcopy(page.processing)
        view = reviews.get(f"page:{n}:visual-page-review", {})
        if n in records and view.get("requires_review") and view.get("supplement"):
            result = view.get("result", {})
            panels = result.get("panels", [])
            links = _vector_matches(page, view, reviews)
            if links:
                _close(view, "vector_links", links=links, warnings=result.pop("uncertain"))
            elif (
                view.get("reason") == "no_additional_panel"
                and len(panels) == 1
                and not any(result.get(k) for k in ("uncertain", "text", "headings"))
            ):
                refs = matched_months(panels[0], records[n])
                if refs:
                    _close(view, "existing_monthly_cells", sources=refs)
            if not view["requires_review"]:
                plan["visual_page_review"] = dict(status="verified", required=False, **view["resolution"])
        if n in records:
            page = _axes(page, native, reviews)
        text = reviews.get(f"page:{n}:text-review", {})
        if (
            page.status == "needs_ocr"
            and text.get("requires_review")
            and not text.get("uncertain")
            and not text.get("invalid_segments")
        ):
            if (
                text.get("reason") == "no_additional_text"
                and not native.get_text().strip()
                and not native.get_images()
                and not list(native.annots())
                and not any(b.role != "source_page" for b in page.blocks)
            ):
                pix = native.get_pixmap(matrix=pymupdf.Matrix(3, 3))
                interior = native.get_pixmap(clip=native.rect + (2, 2, -2, -2))
                if min(pix.samples) > _MIN_LIGHT_PIXEL_CHANNEL_VALUE and min(interior.samples) == BYTE_MAX:
                    _close(text, "blank_interior")
                    page = replace(page, status="blank")
            elif (
                n in records
                and set(plan.get("issues", [])) == {"weak_line"}
                and not any(b.requires_review for b in page.tables + page.images if b.role != "source_page")
                and _repeating_header(pdf, native, text.get("segments"))
            ):
                _close(text, "repeated_header")
                headers = [
                    Block(n, f"page:{n}:verified-header:{i}", tuple(seg["bbox"]), seg["text"], role="header")
                    for i, seg in enumerate(text["segments"])
                ]
                page = replace(page, status="ocr_extracted", blocks=page.blocks + headers)
            if not text["requires_review"]:
                plan["recovery"] = text["resolution"]["method"]
                page = replace(
                    page,
                    blocks=[
                        replace(b, role="page_preview") if isinstance(b, Image) and b.role == "source_page" else b
                        for b in page.blocks
                    ],
                )
        pages.append(replace(page, processing=plan))
    return replace(doc, pages=pages, vision_reviews=tuple(reviews.values()))
