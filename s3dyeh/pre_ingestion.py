"""Passage-aligned evidence built from a ParseResult without repeating OCR."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import defaults, usage
from .analytics import discover, wide_label_origins
from .book import normalize_for_search, search_key
from .chart_review import point_audit
from .charts import chart_period
from .comparison import compare
from .digits import normalize_digits, number_text
from .evidence_chunks import build_chunks
from .evidence_review import quarantine_copies, reconcile, screen_suggestion
from .evidence_search import prepare_search_text, search_facts, search_passages
from .evidence_text import extract_relations, passages, sentence_spans
from .hierarchy import continuation_heading, flat_continuation, numbered_hierarchy, table_part
from .knowledge_graph import Graph, build_knowledge_graph, related_facts
from .layout_review import LayoutReview, apply_sections
from .outline import _DEPTH, _typed_heading
from .pdf import Block, Formula, Image, Page, ParseResult, QRCode, Table
from .periodic_layout import refine_periods, split_change_period
from .rag_markdown import SEPARATOR, rag_markdown
from .rag_partition import RagChunking
from .resources import VOCABULARY, YEAR_PATTERN, message
from .retrieval import prepare_context, retrieval_export
from .review_plan import plan_statistical_review
from .semantic_facts import enrich_facts, monetary_unit
from .semantic_links import semantic_links
from .statistical_checks import (
    annual_percentages,
    arithmetic,
    column_context,
    contradictory_total,
    distribution_columns,
    literal_number,
    table_context,
    year,
)
from .table_metadata import table_profiles
from .table_quality import CONFIDENCE_POLICY, TableQuality, assess_tables
from .table_sections import (
    complete_year_spans,
    currency_sections,
    range_dimensions,
    repair_headers,
    section_paths,
    wrapped_sections,
)

# Extraction tolerances and evidence requirements.
_MIN_VISION_CANDIDATE_ROWS = 2
_MIN_VISION_CANDIDATE_COLUMNS = 2
_MIN_HEADER_RANGE_YEARS = 2
_TRANSLATED_HEADING_COLUMNS = 3
_MIN_TRANSLATED_HEADING_ROWS = 2
_BILINGUAL_LABEL_COUNT = 2
_MIN_PAIRED_MEASURE_COLUMNS = 2
_BILINGUAL_CAPTION_LINES = 2
_SMALL_LABEL_ROWS = 2
_MIN_SMALL_LABEL_COLUMNS = 2
_MAX_SMALL_LABEL_COLUMNS = 3
_MIN_POPULATED_DESCRIPTION_COLUMNS = 2
_MIN_INHERITED_DESCRIPTION_ROWS = 2
_MIN_ACTIVITY_TABLE_COLUMNS = 3
_PAIRED_LABEL_COLUMN_SPAN = 2
_MIN_DUPLICATE_MERGED_PATH_DEPTH = 2
_MIN_PAIRED_LABEL_BODY_ROWS = 2
_MIN_VALUE_BOX_TABLE_COLUMNS = 3
_MIN_REPEATED_SECTION_MEASURES = 2
_MAX_REPEATED_SECTION_HEADER_ROWS = 3
_MIN_REPEATED_SECTION_INDICES = 2
_SECTION_TITLE_SIGNATURE_LENGTH = 3
_MIN_REPEATED_SECTION_TITLE_OCCURRENCES = 2
_MIN_INLINE_TOTAL_PERIODS = 2
_INLINE_TOTAL_LABEL_PARTS = 2
_MIN_INLINE_TOTAL_GROUPS = 2
_MIN_SECTION_LABEL_ROW_SPAN = 2
_MIN_SECTION_PERIOD_GROUPS = 2
_MIN_ANNUAL_GRID_LAST_COLUMN_INDEX = 3
_MIN_BILINGUAL_AGE_END_COLUMN_INDEX = 2
_MIN_BILINGUAL_AGE_ROW_PAIRS = 2
_MIN_PERIOD_DATA_ROW_COLUMNS = 3
_MIN_DISTINCT_SECTION_PERIODS = 2
_MIN_HIERARCHY_ROW_COLUMNS = 4
_FIGURE_SERIES_PAIR_COUNT = 2
_FIGURE_COMPARISON_ROW_COLUMNS = 4
_MIN_POPULATED_CANDIDATE_CELLS = 3
_MIN_ALPHA_CANDIDATE_CELLS = 3
_MIN_ANALYSIS_BODY_ROWS = 3
_MIN_RANGE_BAND_COUNT = 3
_MIN_WIDE_TABLE_BODY_ROWS = 3
_MIN_REPEATED_SHORT_TITLE_OCCURRENCES = 3
_MAX_FRAGMENTED_LINE_WORDS = 3
_MIN_PAGE_FIGURE_LABEL_EVIDENCE = 3
_MIN_CANDIDATE_CELL_COUNT = 5
_MIN_NONEMPTY_CANDIDATE_CELLS = 4
_MIN_CONTINUATION_WIDTH = 5
_MIN_NONEMPTY_CONTINUATION_CELLS = 5
_MIN_PAIRED_GRID_REMAINING_ROWS = 4
_MIN_PAGE_CALLOUTS = 5

_MAX_ROW_OVERLAP_POINTS = 3
_MIN_CANDIDATE_ROW_COLUMNS = 6
_MIN_WIDE_CANDIDATE_ROW_COLUMNS = 7
_MIN_PAIRED_GRID_PATHS = 6
_CONTINUATION_COLUMN_CENTER_TOLERANCE = 0.1


_ID_DIGEST_LENGTH = 32
_MAX_CAPTION_LENGTH = 450
_MIN_FRAGMENTED_LINES = 25
_SHORT_LINE_RATIO = 0.4
_UNIT_LABEL_LENGTH_LIMIT = 60

# Navigation tables are identified from their printed header and identifier
# columns. These are semantic roles shared across documents and languages.
_CONTENTS_HEADERS = {"contents", "المحتويات"}
_CHAPTER_INDEX_HEADERS = {"chapter - index", "دليل الفصول"}
_SYMBOL_EXPLANATION_HEADERS = {"explanation of symbols", "تفسير الرموز"}
_NAVIGATION_IDENTIFIER_HEADERS = {"page no", "رقم الصفحة", "رقم الصفحة page no", "table no", "رقم الجدول"}
_SYMBOL_IDENTIFIER_HEADERS = {"symbol", "الرمز"}

if TYPE_CHECKING:
    from .vision import RegionReader

Record = dict[str, Any]
_COLLECTIONS = ("passages", "sentences", "triples", "tables", "table_facts", "figures", "sections", "chunks")
_SCHEMA = {"schema": "s3dyeh.pre_ingestion", "schema_version": "1.0"}


def _key(*parts: Any) -> str:
    data = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()[:_ID_DIGEST_LENGTH]


@dataclass
class PreIngestionDocument:
    """JSON-ready evidence. The original result supplies binary assets for directory exports."""

    document: Record
    _source: ParseResult = field(repr=False)
    passages: list[Record] = field(default_factory=list)
    sentences: list[Record] = field(default_factory=list)
    triples: list[Record] = field(default_factory=list)
    tables: list[Record] = field(default_factory=list)
    table_facts: list[Record] = field(default_factory=list)
    figures: list[Record] = field(default_factory=list)
    index: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    quality_report: Record = field(default_factory=dict)
    sections: list[Record] = field(default_factory=list)
    chunks: list[Record] = field(default_factory=list)
    knowledge_graph: Graph = field(default_factory=lambda: {"nodes": [], "edges": []})
    analytics: Record = field(default_factory=dict)
    semantic: Record = field(default_factory=dict)
    text_reviews: list[Record] = field(default_factory=list)
    text_merge: list[Record] = field(default_factory=list)
    visual_reviews: list[Record] = field(default_factory=list)

    @property
    def usage(self) -> Record:
        """Per-file parse and pre-ingestion usage, separate from query-time costs."""
        return self.document.get("usage", {})

    def to_dict(self) -> Record:
        return {
            **_SCHEMA,
            "document": self.document,
            **{name: getattr(self, name) for name in _COLLECTIONS},
            "index": self.index,
            "knowledge_graph": self.knowledge_graph,
            "analytics": self.analytics,
            "semantic": self.semantic,
            "quality_report": self.quality_report,
            **({"text_reviews": self.text_reviews} if self.text_reviews else {}),
            **({"visual_reviews": self.visual_reviews} if self.visual_reviews else {}),
        }

    def retrieval_dict(self) -> Record:
        """Clean JSON for statistical retrieval. The default to_dict retains the full audit."""
        return retrieval_export(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)

    def rag_markdown(
        self,
        *,
        title: str = "",
        source_name: str = "",
        separator: str = SEPARATOR,
        detailed: bool = True,
        include_review: bool = False,
        chunking: RagChunking | None = None,
    ) -> str:
        """Export released passages and comparable annual series as standalone Markdown."""
        return rag_markdown(
            self.to_dict(),
            title=title,
            source_name=source_name,
            separator=separator,
            detailed=detailed,
            include_review=include_review,
            chunking=chunking,
        )

    def retrieval_passages(self) -> Iterator[Record]:
        """Yield only passages that passed structural checks, in source order."""
        return (p for p in self.passages if not p.get("requires_review"))

    def search(self, query: str) -> list[Record]:
        """Search only evidence eligible for retrieval, returning original offsets and citations."""
        return search_passages(self, query)

    def search_facts(self, query: str) -> list[Record]:
        """Find released numeric cells with matching labels, units and periods."""
        return search_facts(self, query)

    def label_conflicts(self) -> list[Record]:
        """Locate complete annual series repeated under permuted labels for source review."""
        from .label_review import label_conflicts

        return label_conflicts(self.table_facts)

    def compare(
        self, measure_id: str, *, by: str, filters: Record | None = None, baseline: str | int | None = None
    ) -> list[Record]:
        """Compare eligible values with all other dimensions fixed."""
        return compare(self.to_dict(), measure_id, by=by, filters=filters, baseline=baseline)

    def related_facts(
        self, fact_id: str, relation: str = "same_series", *, rule: str | None = None, limit: int | None = None
    ) -> list[Record]:
        """Follow a graph relation from one numeric fact to other eligible facts."""
        return related_facts(self, fact_id, relation, rule, limit)

    def visual_targets(self) -> dict[str, Record]:
        """Only flagged tables and charts can be submitted for visual review."""
        return {t["locator"]: t for t in [*self.tables, *self.figures]
                if t.get("requires_review") and t["role"] in {"table", "chart"}}

    def vision_candidates(self, reader: RegionReader, *, locators: list[str], limit: int = 4,
                          on_progress: Callable[[int, int], None] | None = None,
                          _previews: dict[str, bytes] | None = None) -> list[Record]:
        """Read selected flagged previews. Never replace or index model suggestions."""
        from .vision import _cells

        selected = list(dict.fromkeys(locators))
        flagged = self.visual_targets()
        if limit < 1 or len(selected) > limit or any(key not in flagged for key in selected):
            raise ValueError(message("error.select_only_flagged_table_or_chart"))
        previews = {t.locator: t.preview for t in self._source.tables if t.locator in flagged}
        previews.update({b.locator: b.data for p in self._source.pages for b in p.images if b.locator in flagged})
        if _previews:
            previews.update(_previews)
        results = []
        model = getattr(reader, "model", None)
        for key in selected:
            if on_progress:
                on_progress(len(results), len(selected))
            item = flagged[key]
            task = item["role"]
            candidate = {
                "locator": key,
                "task": task,
                ("table_id" if task == "table" else "figure_id"): item["id"],
                "citation": item["citation"],
                "requires_review": True,
            }
            if isinstance(model, str):
                candidate["model"] = model
            preview = previews.get(key)
            if not preview:
                results.append({**candidate, "status": "missing_preview"})
                continue
            candidate["image_sha256"] = hashlib.sha256(preview).hexdigest()
            try:
                rows = _cells(usage.recognize(reader, preview, task, item["page"]))
            except (RuntimeError, ValueError, OSError) as exc:
                results.append({**candidate, "status": "error", "error": type(exc).__name__})
                continue
            if len(rows) < _MIN_VISION_CANDIDATE_ROWS or len(rows[0]) < _MIN_VISION_CANDIDATE_COLUMNS:
                results.append({**candidate, "status": "incomplete", "cells": []})
                continue
            original = item.get("cells") or item.get("visual_rows")
            comparison = "no_reference" if not original else "agrees" if original == rows else "differs"
            results.append(screen_suggestion(item, {**candidate, "status": "candidate", "comparison": comparison, "cells": rows}))
        if on_progress:
            on_progress(len(results), len(selected))
        return results

    def save(
        self,
        target: str | Path,
        *,
        source_name: str = "",
        separator: str = SEPARATOR,
        detailed: bool = True,
        include_review: bool = False,
        chunking: RagChunking | None = None,
    ) -> Path:
        """Write a new .json or .md file or an empty directory with UTF-8 JSONL and assets."""
        path = Path(target)
        if path.suffix.lower() == ".md":
            content = self.rag_markdown(
                source_name=source_name, separator=separator, detailed=detailed,
                include_review=include_review, chunking=chunking
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(content)
            return path
        if path.suffix.lower() == ".json":
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as stream:
                json.dump(self.to_dict() if detailed else self.retrieval_dict(), stream, ensure_ascii=False, allow_nan=False)
            return path
        path.mkdir(parents=True, exist_ok=True)
        if any(path.iterdir()):
            raise FileExistsError(message("error.choose_an_empty_export_directory_path", path=path))

        def write(name: str, data: bytes) -> None:
            file = path / name
            file.parent.mkdir(exist_ok=True)
            with file.open("xb") as output:
                output.write(data)

        self._source._write_assets(write)
        write("markdown.md", self._source.markdown().encode())
        collections = {name: getattr(self, name) for name in _COLLECTIONS}
        if self.text_reviews:
            collections["text_reviews"] = self.text_reviews
        if self.visual_reviews:
            collections["visual_reviews"] = self.visual_reviews
        collections["retrieval_passages"] = self.retrieval_passages()
        collections.update({f"graph_{name}": rows for name, rows in self.knowledge_graph.items()})
        for name, records in collections.items():
            with (path / f"{name}.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
                for row in records:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        for name, value in (
            ("document", {**_SCHEMA, **self.document}),
            ("evidence_index", self.index),
            ("analytics", self.analytics),
            ("semantic", self.semantic),
            ("quality_report", self.quality_report),
            (
                "visual_verification",
                [
                    {
                        key: f[key]
                        for key in ("id", "page", "locator", "bbox", "citation", "role", "requires_review", "verification", "vision_review")
                        if key in f
                    }
                    for f in self.figures
                    if "verification" in f
                ],
            ),
            (
                "table_review",
                [
                    {
                        **{
                            key: t[key]
                            for key in ("id", "page", "printed_page", "locator", "citation", "review_reasons", "bbox")
                        },
                        "caption": t.get("caption_text", []),
                        **({"vision_review": t["vision_review"]} if "vision_review" in t else {}),
                        "review_scope": t["review_scope"],
                        "confidence": t["confidence"],
                        "row_quality": [r for r in t["row_quality"] if r["status"] != "ready"],
                        "linked_checks": t.get("linked_checks", []),
                        "conflicts": [check for check in t["checks"] if check["status"] == "mismatch"],
                    }
                    for t in self.tables
                    if t["requires_review"]
                ],
            ),
        ):
            with (path / f"{name}.json").open("x", encoding="utf-8") as stream:
                json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        return path

    def _passage(self, source: Record, text: str, **details: Any) -> str:
        pid = "p_" + _key(source["evidence_id"], text, details.get("row"), details.get("start"))
        self.passages.append({"id": pid, **source, "text": text, **details})
        if self.document["build_index"]:
            self.index[pid] = {"sentences": [], "triples": [], "table_facts": []}
        return pid

    def _attach(self, pid: str, collection: str, record: Record) -> None:
        getattr(self, collection).append({"passage_id": pid, **record})
        if self.document["build_index"]:
            self.index[pid][collection].append(record["id"])


def _header_range(table: Table, full_rows: set[int]) -> tuple[int, int]:
    """Look beyond a ruled title only when the next row is a complete text header."""
    start = 0
    while start < len(table.cells) and (start in full_rows or (start and not any(table.cells[start]))):
        start += 1
    if 0 < start < len(table.cells) - 1:
        if table.header_row_count > start:
            return start, table.header_row_count
        candidate = table.cells[start]
        if (
            len(candidate) >= _MIN_CANDIDATE_CELL_COUNT
            and sum(bool(v.strip()) for v in candidate) >= _MIN_NONEMPTY_CANDIDATE_CELLS
            and sum(year(v) is not None for v in candidate) >= _MIN_HEADER_RANGE_YEARS
            and candidate[0]
            and candidate[-1]
        ):
            return start, start + 1
        if (
            len(candidate) >= _MIN_CANDIDATE_CELL_COUNT
            and not candidate[0]
            and not candidate[-1]
            and start + 2 < len(table.cells)
            and table.cells[start + 1][0]
            and table.cells[start + 1][-1]
            and sum(bool(v) for v in candidate) >= _MIN_POPULATED_CANDIDATE_CELLS
            and all(
                not v or (j < len(table.cells[start + 1]) and any(x.isalpha() for x in table.cells[start + 1][j]))
                for j, v in enumerate(candidate)
            )
        ):
            return start, start + 2
        if len(candidate) >= _MIN_ALPHA_CANDIDATE_CELLS and all(any(ch.isalpha() for ch in v) for v in candidate):
            return start, start + 1
    return 0, table.header_row_count


def _headers(table: Table, start: int, end: int) -> list[list[str]]:
    """Complete a leaf-only path only when an explicit header span supplies its parents."""
    width = max(map(len, table.cells), default=0)
    rows = [row + [""] * (width - len(row)) for row in table.cells[:end]]
    grouped = set()
    for r, c, height, span in table.cell_spans:
        if 0 <= r < len(rows) and 0 <= c < width:
            if (start <= r < end - 1 and 1 < span < width and c + span <= width
                    and rows[r][c].strip() and not any(rows[r][c + 1:c + span])):
                grouped.update(range(c, c + span))
            for row in rows[r : r + height]:
                for col in range(c, min(c + span, width)):
                    if not row[col]:
                        row[col] = rows[r][c]
    paths = []
    for i in range(width):
        path = (
            table.column_header_paths[i]
            if not start and end == table.header_row_count and i < len(table.column_header_paths)
            else []
        )
        physical = list(dict.fromkeys(row[i].strip() for row in rows[start:] if row[i].strip()))
        labels = [label.strip() for label in path if label.strip()] or physical
        if i in grouped and len(physical) > len(labels) and physical[-len(labels):] == labels:
            labels = physical
        paths.append(list(dict.fromkeys(labels)))
    return paths


def _heading_script(value: str) -> str:
    latin = bool(re.search("[A-Za-z]", value))
    arabic = bool(re.search("[ء-ي]", value))
    return "ar" if arabic and not latin else "en" if latin and not arabic else ""


def _translated_heading(paths: list[list[str]], rows: list[list[str]]) -> None:
    """Split a bilingual heading only for a consistent pair of script-specific columns."""
    if len(paths) != _TRANSLATED_HEADING_COLUMNS or len(paths[0]) != 1 or paths[1] or len(rows) < _MIN_TRANSLATED_HEADING_ROWS:
        return

    labels = paths[0][0].splitlines()
    if len(labels) != _BILINGUAL_LABEL_COUNT or {_heading_script(v) for v in labels} != {"ar", "en"}:
        return
    if not all(len(row) == _TRANSLATED_HEADING_COLUMNS and _heading_script(row[0]) == "en" and _heading_script(row[1]) == "ar" for row in rows):
        return
    paths[:2] = [[v] for v in sorted(labels, key=_heading_script, reverse=True)]


def _paired_measures(paths: list[list[str]]) -> dict[int, int]:
    """Pair repeated percent headings only within the same parent and a complete alternating sequence."""
    groups: dict[tuple[str, ...], list[int]] = {}
    for i, path in enumerate(paths):
        if path and path[-1] in ("%", "٪"):
            groups.setdefault(tuple(path[:-1]), []).append(i)
    result = {}
    for parent, cols in groups.items():
        if len(cols) < _MIN_PAIRED_MEASURE_COLUMNS or cols != list(range(cols[0], cols[-1] + 1, 2)) or cols[-1] + 1 >= len(paths):
            continue
        partners = [paths[i + 1] for i in cols]
        if any(
            not p
            or tuple(p[:-1]) != parent
            or not re.search(VOCABULARY["paired_measures_pattern"], p[-1], re.I)
            for p in partners
        ):
            continue
        if len({search_key(p[-1]) for p in partners}) == len(cols):
            result.update({i: i + 1 for i in cols})
    return result


_DIMENSIONS = frozenset(VOCABULARY["dimensions"])
_PACKED = re.compile(r"[-+−]?\d[\d,.٬٫]*(?:\s+[-+−]?\d[\d,.٬٫]*){2,}")
_PAIR = re.compile(r"\d[\d,.٬٫]*\s+\d[\d,.٬٫]*")
_INVALID_DECIMAL = re.compile(r"[+−-]?\d+[.,٫٬]{2,}\d+")
_TABLE_NUMBER = re.compile(r"^\s*\d{1,3}\s*[-–ـ]\s*\d{1,3}(?:\s|$)")


def _table_caption_start(blocks: list[Block], left: int, table: Table) -> int:
    """Prefer numbered captions. Accept a tightly centred bilingual pair just above a grid."""
    lines: list[str] = []
    fallback = left
    edge = table.bbox
    for j in range(left - 1, max(-1, left - 6), -1):
        block = blocks[j]
        if block.role in {"header", "page_number"}:
            continue
        if (
            block.kind != "text"
            or block.role not in {"", "text", "paragraph_title", "caption"}
            or len(block.text) > _MAX_CAPTION_LENGTH
        ):
            break
        if _TABLE_NUMBER.match(block.text) or continuation_heading(block.text):
            return j
        if not edge or not block.bbox or len(lines) >= _BILINGUAL_CAPTION_LINES:
            edge = None
            continue
        x0, top, x1, _ = edge
        a, y, b, end = block.bbox
        edge = None
        if abs(a + b - x0 - x1) <= (x1 - x0) * _CONTINUATION_COLUMN_CENTER_TOLERANCE and -_MAX_ROW_OVERLAP_POINTS <= top - end <= 2 * (end - y):
            edge = block.bbox
            lines.extend(block.text.strip().splitlines())
            if len(lines) == _BILINGUAL_CAPTION_LINES and {_heading_script(line) for line in lines} == {"ar", "en"}:
                fallback = j
    return fallback


def _cell_context(path: list[str], dimensions: dict[int, tuple[int, str]], column: int, value: str) -> Record:
    """Add only explicit dimensions. Preserve the literal cell, including separators."""
    context: Record = {}
    if column not in dimensions and len(dimensions) == 1:
        entity_column, (entity_row, entity) = next(iter(dimensions.items()))
        context.update(entity=entity, entity_column=entity_column, entity_row=entity_row)
    elif column not in dimensions and dimensions:
        context["row_labels"] = [{"row": r, "column": c, "value": v} for c, (r, v) in dimensions.items()]
    years = [label for label in path if year(label) is not None]
    if len(years) == 1:
        context["year"] = year(years[0])
    if column not in dimensions:
        measures = [label for label in path if label not in years]
        if measures:
            context["measure"] = " / ".join(measures)
    if value.strip().endswith(("%", "٪")):
        context["unit"] = value.strip()[-1]
    return context


def _small_label(table: Table) -> bool:
    return (
        len(table.cells) == _SMALL_LABEL_ROWS
        and _MIN_SMALL_LABEL_COLUMNS <= len(table.cells[0]) <= _MAX_SMALL_LABEL_COLUMNS
        and any(value.strip().isdigit() for value in table.cells[0])
    )


@dataclass
class _TablePlan:
    position: int
    source: Record
    quality: TableQuality
    dimensions: list[int]
    inherited: dict[tuple[int, int], int]
    context: list[str]
    ancestors: dict[int, list[int]]
    years_at_edges: bool
    pending_layout: tuple[LayoutReview, Table, int, int] | None = None


def _descriptive_columns(
    cells: list[list[str]], paths: list[list[str]], body: list[int], inherited: dict[tuple[int, int], int],
    dimensions: list[int], spacers: list[int],
) -> list[int]:
    """Find row labels from repeated text lanes without using them as arithmetic assumptions."""
    populated = [j for j, path in enumerate(paths) if path and j not in spacers]
    if len(populated) < _MIN_POPULATED_DESCRIPTION_COLUMNS or len(body) < _MIN_ANALYSIS_BODY_ROWS or any(len(cells[r]) != len(paths) for r in body):
        return []
    edges = {populated[0], populated[-1]}
    merged = {c for _, c in inherited}
    candidates = []
    for c in populated:
        heading = " ".join(paths[c])
        if c in dimensions or any(year(label) for label in paths[c]):
            continue
        if c in edges and re.search(r"\bage\s+groups?\b|فئة عمر", heading, re.I):
            bands = [normalize_digits(cells[r][c]) for r in body]
            if sum(bool(re.fullmatch(r"\s*\d+\s*[-–]\s*\d+\s*", v)) for v in bands) >= _MIN_RANGE_BAND_COUNT:
                candidates.append(c)
                continue
        adjacent = any(abs(c - j) == 1 for j in merged) or (
            c in merged and any(abs(c - j) == 1 for j in dimensions)
        )
        opposite = next((j for j in dimensions if j in edges and j != c), None) if c in edges else None
        bilingual = False
        if opposite is not None:
            pairs = (
                (cells[inherited.get((r, c), r)][c], cells[inherited.get((r, opposite), r)][opposite])
                for r in body
            )
            bilingual = all(
                bool(re.search("[ء-ي]{2}", a) and re.search("[a-zA-Z]{2}", b))
                or bool(re.search("[a-zA-Z]{2}", a) and re.search("[ء-ي]{2}", b))
                for a, b in pairs
            )
        if dimensions and not adjacent and not bilingual:
            continue
        if c not in edges and not adjacent and not re.search(r"\b(?:name|اسم)\b", heading, re.I):
            continue
        if re.search(VOCABULARY["ancillary_heading_pattern"], heading, re.I):
            continue
        measured = [
            r for r in body if any(literal_number(cells[r][j]) is not None for j in populated if j != c)
        ]
        values = [cells[inherited.get((r, c), r)][c].strip() for r in measured]
        # A pair of distinct, vertically merged labels is direct evidence
        # even when a short table has only two groups.
        minimum = 2 if c in merged and len({r for (_, j), r in inherited.items() if j == c}) >= _MIN_INHERITED_DESCRIPTION_ROWS else 3
        if len(set(values)) < minimum or not all(v in {"%", "٪"} or any(x.isalpha() for x in v) for v in values):
            continue
        candidates.append(c)
    return candidates


def _navigation_section(headings: set[str]) -> str | None:
    if headings & _SYMBOL_EXPLANATION_HEADERS and headings & _SYMBOL_IDENTIFIER_HEADERS:
        return "Explanation of Symbols"
    if headings & _NAVIGATION_IDENTIFIER_HEADERS:
        if headings & _CHAPTER_INDEX_HEADERS:
            return "Chapter Index"
        if any(re.fullmatch(VOCABULARY["contents_pattern"], heading) for heading in headings):
            return "Contents"
    return None


def _table_navigation_section(table: Table) -> str | None:
    headings = {search_key(value).rstrip(".") for row in table.cells[:max(1, table.header_row_count)] for value in row}
    headings.update(search_key(path[-1]).rstrip(".") for path in table.column_header_paths if path)
    return _navigation_section(headings)


def _table(
    out: PreIngestionDocument,
    source: Record,
    table: Table,
    ocr: bool,
    figure_labels: bool,
    units: list[str],
    reviewer: LayoutReview | None = None,
) -> _TablePlan:
    width = max(map(len, table.cells), default=0)
    full_rows = {
        r
        for r, c, h, w in table.cell_spans
        if c == 0
        and h == 1
        and w == width
        and width > 1
        and 0 <= r < len(table.cells)
        and sum(bool(v.strip()) for v in table.cells[r]) == 1
    }
    start, end = _header_range(table, full_rows)
    # A single parent over all measures can finish before its child
    # headings. A separate unit strip confirms that the second tier is text.
    if (
        end >= 1
        and end + 1 < len(table.cells)
        and width >= _MIN_CONTINUATION_WIDTH
        and [end - 1, 1, 1, width - 2] in table.cell_spans
        and any(r == end + 1 and w > 1 for r, _, _, w in table.cell_spans)
        and sum(bool(v) for v in table.cells[end + 1]) == 1
        and sum(bool(v) for v in table.cells[end]) >= _MIN_NONEMPTY_CONTINUATION_CELLS
        and all(not v or any(ch.isalpha() for ch in v) for v in table.cells[end])
    ):
        end += 1
    source_paths = _headers(table, start, end)
    paths = split_change_period(repair_headers(source_paths))
    review = {}
    if reviewer and not ocr and not figure_labels:
        paths, review = reviewer.suggest(table, start, end, paths)
    # When a code and its name always share one physical body cell,
    # preserve both headings on that label. A row with distinct cells
    # must keep its two original columns.
    if width >= _MIN_ACTIVITY_TABLE_COLUMNS and [list(map(search_key, path)) for path in paths[:2]] == [[term] for term in VOCABULARY["activity_headers"]]:
        merged = {r for r, c, h, w in table.cell_spans if c == 0 and h == 1 and w == _PAIRED_LABEL_COLUMN_SPAN}
        if merged and all(
            i in merged
            for i, row in enumerate(table.cells)
            if i >= end and any(literal_number(v) is not None for v in row[2:])
        ):
            paths[0] = [*paths[0], *paths[1]]
    # A split rule under one leaf can introduce an entirely empty spacer.
    for r, c, h, w in table.cell_spans:
        if (
            r == end - 1
            and h == 1
            and w == _PAIRED_LABEL_COLUMN_SPAN
            and c + 1 < width
            and len(paths[c]) >= _MIN_DUPLICATE_MERGED_PATH_DEPTH
            and paths[c] == paths[c + 1]
            and all(c + 1 < len(row) and not row[c + 1].strip() for row in table.cells)
        ):
            paths[c + 1] = []
    _translated_heading(paths, table.cells[end:])
    percentage_pairs = annual_percentages(paths) or _paired_measures(paths)
    for pct, adjacent in percentage_pairs.items():
        paths[pct] = [*paths[adjacent], paths[pct][-1]]
    normalized = [tuple(map(search_key, path)) for path in paths]
    if not source["section_path"]:
        navigation = _navigation_section({path[-1].rstrip(".") for path in normalized if path}) or _table_navigation_section(table)
        if navigation:
            source["section_path"] = [navigation]
    counts = Counter(normalized)
    # Keep physical indices intact. Ignore empty separators only when the
    # entire raw column, including the header, is blank.
    populated = {c for row in table.cells for c, v in enumerate(row) if v.strip()}
    spacers = [c for c, path in enumerate(paths) if not path and c not in populated]
    dimensions = [i for i, path in enumerate(normalized) if len(path) == 1 and path[0] in _DIMENSIONS]
    if normalized and normalized[0] == tuple(VOCABULARY["activity_headers"]):
        dimensions.insert(0, 0)
    # Financial statements often indent labels into physical subcolumns
    # covered by one heading. They must be mutually exclusive, never measures.
    label_columns = set()
    raster_grid = width > 1 and len(table.column_edges) == width + 1 and ":scanned-table:" in table.locator
    if raster_grid:
        widths = [b - a for a, b in zip(table.column_edges, table.column_edges[1:])]
        typical = sorted(widths)[len(widths) // 2]
        stubs = {c for c, w in enumerate(widths) if w > 1.7 * typical
                 and any(c < len(row) and any(ch.isalpha() for ch in row[c]) for row in table.cells[end:])}
        dimensions = sorted(set(dimensions) | stubs)
        label_columns.update(stubs)
    for r, c, h, w in table.cell_spans:
        group = range(c, c + w)
        edge_group = c == 0 or c + w == width
        merged_labels = any(rr >= end and cc in group and hh > 1 and ww == 1 for rr, cc, hh, ww in table.cell_spans)
        if (
            start <= r < end
            and edge_group
            and h == 1
            and 1 < w < width
            and all(j in dimensions for j in group)
            and len(set(normalized[c:c + w])) == 1
            and all(
                (merged_labels or c == 0 and sum(bool(v.strip()) for v in row[c:c + w]) <= 1)
                and all(not v.strip() or any(ch.isalpha() for ch in v) for v in row[c:c + w])
                for row in table.cells[end:]
            )
        ):
            label_columns.update(group)
    inherited = {}
    for r, c, h, w in table.cell_spans:
        if (
            r >= end
            and w == 1
            and h > 1
            and r + h <= len(table.cells)
            and 0 <= c < len(table.cells[r])
            and (c in dimensions or any(ch.isalpha() for ch in table.cells[r][c]))
            and all(c < len(row) and not row[c].strip() for row in table.cells[r + 1:r + h])
        ):
            for row_number in range(r + 1, r + h):
                inherited[row_number, c] = r
    # A unit strip often spans only the numeric columns between two labels.
    strips = {
        r
        for r, c, h, w in table.cell_spans
        if r == end
        and r < len(table.cells)
        and h == 1
        and w > 1
        and 0 <= c < len(table.cells[r])
        and sum(bool(v.strip()) for v in table.cells[r]) == 1
        and any(ch.isalpha() for ch in table.cells[r][c])
    }
    context_rows = sorted({r for r in full_rows if r < start or r >= end} | strips)
    if end < len(table.cells):
        # Require every nonblank cell to describe the same unit, with no values.
        labels = [v.strip() for v in table.cells[end] if v.strip()]
        if labels and monetary_unit(" ".join(labels)):
            context_rows.append(end)
    if (
        table.cells
        and sum(bool(v.strip()) for v in table.cells[-1]) == 1
        and re.fullmatch(VOCABULARY["provisional_footnote_pattern"], table.cells[-1][0].strip(), re.I)
    ):
        context_rows.append(len(table.cells) - 1)
    context_rows = sorted(set(context_rows))
    body_rows = [
        i for i, row in enumerate(table.cells) if i >= end and i not in context_rows and any(v.strip() for v in row)
    ]
    context = [*source.get("caption_text", []), *source.get("unit_text", [])]
    context.extend(
        " ".join(v.strip() for v in table.cells[i] if v.strip()) for i in context_rows if body_rows and i < body_rows[0]
    )
    reasons = []
    uncertain = {(r, c) for r, c in table.ocr_unverified_cells if r in body_rows and 0 <= c < width}
    local_ocr_review = raster_grid and bool(table.ocr_unverified_cells) and all(
        (r, c) in uncertain or (r < end and c in label_columns) for r, c in table.ocr_unverified_cells
    )
    if local_ocr_review:
        from .scanned_tables import _period

        local_ocr_review = all(any(_period(value) for value in path) for c, path in enumerate(paths)
                               if c not in label_columns and c not in spacers)
    if table.requires_review and (not local_ocr_review or source.get("completeness", {}).get("status") in {
        "conflict", "ruling_gap", "missing_band", "collapsed_rows", "collapsed_columns"
    }):
        reasons.append("parser_flag")
    if width == 1 and out._source.file_suffix == "pdf":
        reasons.append("single_column_fragment")
    if figure_labels and _small_label(table):
        reasons.append("possible_figure_labels")
    years_at_edges = (
        width >= _MIN_CANDIDATE_ROW_COLUMNS
        and normalized[0] == normalized[1]
        and normalized[-1] == normalized[-2]
        and (
            all(i in dimensions for i in (0, 1, width - 2, width - 1))
            or (
                all(any(start <= r < end and c == edge and h == 1 and w == _PAIRED_LABEL_COLUMN_SPAN
                        for r, c, h, w in table.cell_spans) for edge in (0, width - 2))
                and all(sum(len(table.cells[r]) == width and any(ch.isalpha() for ch in table.cells[r][c])
                            for r in body_rows) >= _MIN_PAIRED_LABEL_BODY_ROWS for c in (0, width - 1))
            )
        )
        and len(body_rows) >= _MIN_WIDE_TABLE_BODY_ROWS
        and all(
            len(table.cells[r]) == width
            and year(table.cells[r][1]) is not None
            and table.cells[r][1] == table.cells[r][-2]
            for r in body_rows
        )
    )
    coded = (
        bool(table.value_boxes) and width >= _MIN_WIDE_CANDIDATE_ROW_COLUMNS
        and all(p and year(p[-1]) for p in paths[2:-2])
        and all(paths[c] and not year(paths[c][-1]) for c in (1, width - 2))
        and len(table.value_boxes) == len(body_rows) * (width - 4)
        and all(f"{i}:{j}" in table.value_boxes for i in body_rows for j in range(2, width - 2))
    )
    completeness = source.get("completeness", {})
    segmented = completeness.get("method") in {"paired_border_segments", "aligned_year_series"}
    if segmented:
        dimensions = list(range(completeness["first_value_column"]))
        label_columns.update(dimensions)
    if completeness.get("status") == "recovered":
        column = completeness["label_column"]
        if 0 <= column < width and column not in dimensions:
            dimensions.append(column)
        label_columns.add(column)
    if years_at_edges:
        dimensions = sorted(set(dimensions) | {0, 1, width - 2, width - 1})
    if years_at_edges or coded:
        label_columns.update((0, 1, width - 2, width - 1))
    if any(
        (not path or not all(path) or counts[path] > 1) and i not in spacers and i not in label_columns
        for i, path in enumerate(normalized)
    ):
        reasons.append("ambiguous_headers")
    if any(len(row) != len(paths) for row in table.cells):
        reasons.append("uneven_rows")
    packed = {
        (r, c)
        for r, row in enumerate(table.cells)
        for c, v in enumerate(row)
        if _PACKED.fullmatch(v.strip()) or _PAIR.fullmatch(v.strip())
    }
    if packed:
        reasons.append("packed_numbers")
    invalid = {(r, c) for r in body_rows for c, v in enumerate(table.cells[r])
               if c not in dimensions and _INVALID_DECIMAL.fullmatch(v.strip())}
    invalid.update(uncertain)
    if segmented:
        invalid.update((r, c) for r in body_rows for c, v in enumerate(table.cells[r])
                       if c not in dimensions and re.fullmatch(r"[+-]?\d+(?:\.\d+){2,}", v.strip()))
    if invalid:
        reasons.append("invalid_numeric_cell")
    shared = {(r, c) for r, c, h, w in table.cell_spans if r in body_rows and h > 1 and w == 1
              and 0 < c < width - 1 and c not in dimensions and c < len(table.cells[r]) and literal_number(table.cells[r][c]) is not None}
    if shared:
        reasons.append("shared_numeric_cell")
    if not body_rows:
        reasons.append("no_data_rows")
    elif contradictory_total(table.cells[body_rows[-1]]):
        reasons.append("conflicting_total_labels")
    metadata = table_context(context, paths)
    distributions = distribution_columns(table.cells, paths, body_rows)
    if distributions:
        metadata["distribution_columns"] = sorted(distributions)
    heading = next(iter(source.get("caption_text", [])), "")
    part = table_part(heading, units, paths, source["page"], out.tables)
    hierarchy = None
    checks = []
    if not set(reasons) - {"packed_numbers", "invalid_numeric_cell", "shared_numeric_cell", "uneven_rows"}:
        # A damaged row must not disable independent checks elsewhere. Mask
        # ragged rows entirely so shifted values never become operands.
        matrix = [[v if (r, c) not in shared else "" for c, v in enumerate(row)] if len(row) == width else [""] * width
                  for r, row in enumerate(table.cells)]
        hierarchy = numbered_hierarchy(matrix, paths, body_rows, dimensions, context, part, out.tables)
        checks = arithmetic(matrix, paths, body_rows, dimensions, context, flat_columns=hierarchy is None)
        if hierarchy is None:
            if "previous_table_id" in part:
                checks = flat_continuation(matrix, paths, body_rows, dimensions, context, part, out.tables, checks)
        else:
            checks.extend(hierarchy.checks)
            if hierarchy.issue:
                reasons.append(hierarchy.issue)
    if any(check["status"] == "mismatch" for check in checks):
        reasons.append("arithmetic_mismatch")
    table_id = "table_" + source["evidence_id"]
    info = {
        **table.to_dict(),
        **source,
        "id": table_id,
        "column_paths": paths,
        "percentage_pairs": [[i, j] for i, j in percentage_pairs.items()],
        **metadata,
        "checks": checks,
        "header_rows": list(range(start, min(end, len(table.cells)))),
        "context_rows": context_rows,
        "spacer_columns": spacers,
        "label_columns": sorted(label_columns),
        "requires_review": bool(reasons),
        "review_reasons": reasons,
        "passage_ids": [],
    }
    if review:
        info["layout_review"] = review
    if paths is not source_paths:
        info["source_column_paths"] = source_paths
    if part:
        info["part"] = part
    if hierarchy and hierarchy.metadata:
        info["hierarchy"] = hierarchy.metadata
    if segmented:
        info["assignment_method"] = completeness["method"]
    elif raster_grid:
        info["assignment_method"] = "scanned_cell_ocr"
        info["label_columns"] = sorted(label_columns)
    elif table.value_boxes and width >= _MIN_VALUE_BOX_TABLE_COLUMNS:
        # A single right-hand stub leaves column zero available for measurements.
        if completeness.get("first_value_column") == 0:
            dimensions = sorted(set(dimensions) | {width - 1})
            label_columns.add(width - 1)
        elif coded:
            info["identifier_columns"] = [0, width - 1]
            dimensions = [1, width - 2]
            label_columns.update((0, 1, width - 2, width - 1))
        else:
            dimensions = sorted(set(dimensions) | {0, width - 1})
            label_columns.update((0, width - 1))
        info["label_columns"] = sorted(label_columns)
        info["assignment_method"] = "minimum_cost_rows"
    out.tables.append(info)
    year_columns = [
        j
        for j, path in enumerate(normalized)
        if path
        and path[-1]
        in frozenset(VOCABULARY["year_labels"])
    ]
    info["year_columns"] = year_columns
    inferred = _descriptive_columns(table.cells, paths, body_rows, inherited, dimensions, spacers)
    if inferred:
        dimensions = sorted(set(dimensions + inferred))
        info["inferred_label_columns"] = inferred
    identities = set(dimensions + year_columns) | label_columns
    if hierarchy:
        identities.update(hierarchy.metadata.get("label_columns", []))
    quality = TableQuality(info, body_rows, packed, identities, ocr, invalid=invalid, shared=shared)
    return _TablePlan(
        len(out.passages),
        source,
        quality,
        dimensions,
        inherited,
        context,
        hierarchy.ancestors if hierarchy else {},
        years_at_edges,
        (reviewer, table, start, end) if reviewer and not review and not ocr and not figure_labels else None,
    )


def _repeated_sections(info: Record, dimensions: list[int]) -> dict[int, list[Record]]:
    """Disambiguate repeated categories under separate, possibly wrapped headings."""
    if len(dimensions) != 1:
        return {}
    col = dimensions[0]
    rows = info["cells"]
    measures = [c for c, path in enumerate(info["column_paths"]) if c != col and any(year(s) for s in path)]
    if len(measures) < _MIN_REPEATED_SECTION_MEASURES:
        return {}
    groups = []
    headings, members = [], []
    for q in info["row_quality"]:
        r = q["row"]
        row = rows[r]
        available = q["status"] == "ready" and bool(row[col].strip())
        title = available and all(not v.strip() for c, v in enumerate(row) if c != col)
        observation = available and all(literal_number(row[c]) is not None for c in measures)
        if members and not observation:
            groups.append((headings, members))
            headings, members = [], []
        if title:
            headings.append(r)
        elif observation:
            members.append(r)
        else:
            headings = []
    groups.append((headings, members))
    result = {}
    # Count independent headings sharing a child prefix. Two children need
    # three distinct headings to distinguish a repeated pair from coincidence.
    titles = {}
    candidates = []
    for header, indices in groups:
        if not 1 <= len(header) <= _MAX_REPEATED_SECTION_HEADER_ROWS or len(indices) < _MIN_REPEATED_SECTION_INDICES:
            continue
        title_text = tuple(search_key(rows[r][col]) for r in header)
        sequence = tuple(search_key(rows[i][col]) for i in indices)
        candidates.append((header, indices, sequence))
        for size in (2, 3):
            if len(set(sequence[:size])) == size:
                titles.setdefault(sequence[:size], set()).add(title_text)
    for header, indices, sequence in candidates:
        length = 0
        if len(sequence) >= _SECTION_TITLE_SIGNATURE_LENGTH and len(titles.get(sequence[:_SECTION_TITLE_SIGNATURE_LENGTH], ())) >= _MIN_REPEATED_SECTION_TITLE_OCCURRENCES:
            length = 3
            peers = [s for h, _, s in candidates if h != header and s[:3] == sequence[:3]]
            while length < len(sequence):
                peers = [s for s in peers if len(s) > length and s[length] == sequence[length]]
                if not peers:
                    break
                length += 1
        elif len(titles.get(sequence[:2], ())) >= _MIN_REPEATED_SHORT_TITLE_OCCURRENCES:
            length = 2
        for i in indices[:length]:
            result[i] = [{"row": j, "column": col, "value": rows[j][col]} for j in header]
    return result


def _inline_totals(info: Record, dimensions: list[int]) -> dict[int, list[Record]]:
    """A label and its total can occupy separate lines in the same edge cell."""
    if len(dimensions) != 1:
        return {}
    col = dimensions[0]
    rows = info["cells"]
    ready = {q["row"] for q in info["row_quality"] if q["status"] == "ready"}
    periods = [
        j for j, path in enumerate(info["column_paths"])
        if j != col and any(year(s) or re.fullmatch(r"\d{4}\s*/\s*\d{4}", s) for s in path)
    ]
    if len(periods) < _MIN_INLINE_TOTAL_PERIODS:
        return {}
    groups = {}
    for i in sorted(ready):
        if not {i + 1, i + 2} <= ready or any(len(r) <= max(col, *periods) for r in rows[i:i + 3]):
            continue
        parts = rows[i][col].splitlines()
        if len(parts) != _INLINE_TOTAL_LABEL_PARTS or not parts[0].strip() or search_key(parts[1]) not in VOCABULARY["total_tokens"]:
            continue
        children = {search_key(rows[j][col]) for j in (i + 1, i + 2)}
        if not children.intersection(VOCABULARY["female_labels"]) or not children.intersection(VOCABULARY["male_labels"]):
            continue
        for j in periods:
            total, a, b = (literal_number(rows[k][j]) for k in (i, i + 1, i + 2))
            if total is None or a is None or b is None or a + b != total:
                break
        else:
            groups[i] = parts[0].strip()
    if len(set(groups.values())) < _MIN_INLINE_TOTAL_GROUPS:
        return {}
    return {
        j: [{"row": i, "column": col, "source_line": 0, "value": label}]
        for i, label in groups.items() for j in range(i, i + 3)
    }


def _section_periods(info: Record, dimensions: list[int]) -> dict[int, tuple[int, int]]:
    """Join a numbered heading and a description spanning the rest of a repeated year cycle."""
    rows = info["cells"]
    last = len(info["column_paths"]) - 1
    if len(info["year_columns"]) != 1 or dimensions != [0, last]:
        return {}
    col = info["year_columns"][0]
    spans = {tuple(span) for span in info["cellSpans"]}
    ready = {q["row"] for q in info["row_quality"] if q["status"] == "ready"}
    cycles = {}
    for r, c, h, w in sorted(spans):
        if c or w != 1 or h < _MIN_SECTION_LABEL_ROW_SPAN or (r, last, h, 1) not in spans or r < 1 or r + h > len(rows):
            continue
        start = r - 1
        indices = range(start, r + h)
        if any(i not in ready or len(rows[i]) != last + 1 for i in indices):
            continue
        en = re.fullmatch(r"section\s+(\d+)", rows[start][0].strip(), re.I)
        ar = re.fullmatch(r"القسم\s+(\d+)", normalize_digits(rows[start][last].strip()))
        if not en or not ar or en[1] != ar[1] or not all(rows[r][j].strip() for j in (0, last)):
            continue
        if any(rows[i][j].strip() for i in range(r + 1, r + h) for j in (0, last)):
            continue
        periods = tuple(year(rows[i][col]) for i in indices)
        if None in periods or len(set(periods)) != len(periods):
            continue
        cycles.setdefault(periods, []).append((start, r))
    return {
        i: pair for periods, groups in cycles.items() if len(groups) >= _MIN_SECTION_PERIOD_GROUPS
        for pair in groups for i in range(pair[0], pair[0] + len(periods))
    }


def _changed_measure(info: Record) -> tuple[int, dict[int, list[str]]] | None:
    """Detect a second, additive panel under paired annual columns.

    Each pair must collapse to one value. Both the new heading and the
    sum of the following observations must be present in every period.
    """
    paths, rows = info["column_paths"], info["cells"]
    if len(paths) < _MIN_PAIRED_GRID_PATHS or len(paths) % 2:
        return None
    years = {}
    for c in range(1, len(paths) - 1, 2):
        a = [s for s in paths[c] if year(s)]
        b = [s for s in paths[c + 1] if year(s)]
        if len(a) != 1 or a != b or paths[c] == paths[c + 1]:
            return None
        years[c] = a[0]
    if len(set(years.values())) != len(years):
        return None
    ready = {q["row"] for q in info["row_quality"] if q["status"] == "ready"}
    for i in sorted(ready):
        row = rows[i]
        if len(row) != len(paths) or len(rows) - i < _MIN_PAIRED_GRID_REMAINING_ROWS or i - 1 not in ready:
            continue
        if not re.match(r"^total\s+\w", row[0].strip(), re.I) or not row[0].strip().endswith(":"):
            continue
        if not row[-1].strip().endswith(":") or any(j not in ready or len(rows[j]) != len(paths) for j in range(i - 1, len(rows))):
            continue
        if any(literal_number(v) is None for v in rows[i - 1][1:-1]):
            continue
        chosen = {}
        for c, period in years.items():
            active = [j for j in (c, c + 1) if row[j].strip()]
            if len(active) != 1:
                break
            j = active[0]
            if any(r[2 * c + 1 - j].strip() for r in rows[i:]):
                break
            values = [literal_number(r[j]) for r in rows[i:]]
            if any(v is None or v < 0 or v != v.to_integral_value() for v in values):
                break
            if not values[0] or values[0] != sum(values[1:]):
                break
            chosen[j] = [period, row[-1].strip(" :") + "\n" + row[0].strip(" :")]
        else:
            return i, chosen
    return None


def _emit_table(out: PreIngestionDocument, plan: _TablePlan, facts: bool) -> None:
    source = plan.source
    info = plan.quality.table
    table_id = info["id"]
    cells, paths = info["cells"], info["column_paths"]
    expanded = info.get("expandedCells",cells)
    expanded_origins = info.get("expandedCellOrigins",{})
    quality_by_row = {entry["row"]:entry for entry in info.get("row_quality",[])}
    normalized = [tuple(map(search_key, path)) for path in paths]
    attributes = [column_context(path) for path in paths]
    for col in info.get("distribution_columns", []):
        attributes[col]["unit"] = "%"
    labels = [" / ".join(path) for path in paths]
    if plan.years_at_edges:
        labels[1] = labels[-2] = "Year"
        complete_year_spans(info, plan.inherited)
    year_columns = info["year_columns"]
    card_columns = {path[0]: i for i, path in enumerate(normalized) if len(path) == 1} if ":visual-panel:" in source["locator"] else {}
    card_grid = {"المؤشر", "القيمة", "الوحدة", "الفترة", "المقارنة"} <= card_columns.keys()
    headings_set = {path[-1].rstrip(".") for path in normalized if path}
    identifiers = set(info.get("identifier_columns", []))
    if headings_set & (_CONTENTS_HEADERS | _CHAPTER_INDEX_HEADERS):
        identifiers.update(
            j for j, path in enumerate(normalized)
            if path and path[-1].rstrip(".") in _NAVIGATION_IDENTIFIER_HEADERS
        )
    if headings_set & _SYMBOL_EXPLANATION_HEADERS:
        identifiers.update(j for j, path in enumerate(normalized) if path and path[-1] in _SYMBOL_IDENTIFIER_HEADERS)
    if ":visual-panel:" in source["locator"]:
        identifiers.update(j for j, path in enumerate(normalized) if path and path[-1] in {"الترتيب", "rank"})
    if identifiers:
        info["identifier_columns"] = sorted(identifiers)
    # A stacked panel can repeat its period headings with different side labels.
    annual = {j: path[0] for j, path in enumerate(normalized) if len(path) == 1 and year(path[0])}
    last = max((j for j, path in enumerate(paths) if path), default=0)
    annual_grid = last >= _MIN_ANNUAL_GRID_LAST_COLUMN_INDEX and set(annual) == set(range(1, last)) and len(set(annual.values())) == last - 1
    # Mirrored identifiers spanning the same period rows are labels, even
    # when their literal tokens are numbers and a table-wide unit is printed.
    end_col = len(paths) - 1
    # A mirrored age key describes a row. A school-age table may also
    # contain overlapping subtotals, so this does not establish additivity.
    fact_dimensions = plan.dimensions
    if range_dimensions(cells, len(paths)):
        fact_dimensions = sorted(set(plan.dimensions) | {0, end_col})
        info["label_columns"] = sorted(set(info["label_columns"]) | {0, end_col})
    if end_col >= _MIN_BILINGUAL_AGE_END_COLUMN_INDEX and {normalized[0], normalized[-1]} == {("age",), ("العمر",)}:
        pairs = [(row[0], row[-1]) for row in cells if len(row) == len(paths) and row[0].strip().isdigit()]
        if len(pairs) >= _MIN_BILINGUAL_AGE_ROW_PAIRS and all(search_key(a) == search_key(b) for a, b in pairs):
            fact_dimensions = sorted(set(plan.dimensions) | {0, end_col})
            info["label_columns"] = sorted(set(info["label_columns"]) | {0, end_col})
    spans = {(r, c, h) for r,c,h,w in info.get("cellSpans",[]) if w==1 and h>1}
    code_rows = {
        r for r,c,h in spans if c==0 and (r,end_col,h) in spans
        and len(year_columns)==1 and 0<year_columns[0]<end_col and r+h<=len(cells)
        and len(cells[r])>end_col and normalize_digits(cells[r][0].strip()) == normalize_digits(cells[r][end_col].strip())
        and all(len(cells[j])>year_columns[0] and year(cells[j][year_columns[0]]) for j in range(r,r+h))
    }
    section_period = None
    # If every section begins with the same year on both edges, retain
    # that row as evidence and carry the period into its following rows.
    periods = {
        r: normalize_digits(cells[r][0].strip())
        for r in plan.quality.body
        if len(cells[r]) >= _MIN_PERIOD_DATA_ROW_COLUMNS
        and normalize_digits(cells[r][0].strip()) == normalize_digits(cells[r][-1].strip())
        and re.fullmatch(YEAR_PATTERN, cells[r][0].strip())
    }
    if len(set(periods.values())) < _MIN_DISTINCT_SECTION_PERIODS or any(
        re.fullmatch(YEAR_PATTERN, label) for path in paths for label in path
    ):
        periods.clear()
    section_row = None
    parent_row = None
    value_boxes = info.get("valueBoxes", {})
    headings = {}
    if value_boxes:
        for q in info["row_quality"]:
            i = q["row"]
            if q["status"] == "ready" and len(cells[i]) >= _MIN_PERIOD_DATA_ROW_COLUMNS and not any(cells[i][1:-1]):
                headings[i] = cells[i][0], cells[i][-1]
    repeated = Counter(headings.values())
    scoped = _repeated_sections(info, plan.dimensions)
    scoped.update(_inline_totals(info, plan.dimensions))
    scoped.update(currency_sections(info))
    nested = section_paths(info)
    wrapped, subjects = wrapped_sections(info, nested)
    scoped.update(wrapped)
    edge = max((j for j in range(len(paths)) if j not in info["spacer_columns"]), default=0)
    wide = wide_label_origins(info)
    cycles = _section_periods(info, plan.dimensions)
    panel = _changed_measure(info)
    if panel:
        info["measure_panel"] = {"start_row": panel[0], "columns": {str(k): v for k, v in panel[1].items()}}
    for i, (heading, _) in cycles.items():
        scoped[i] = [{"row": heading, "column": j, "value": cells[heading][j]} for j in (0, end_col)]
    refine_periods(info, nested, scoped)
    if plan.pending_layout and not info.get("hierarchy") and not info["requires_review"]:
        resolver, original, start, end = plan.pending_layout
        _, audit = resolver.suggest(original, start, end, paths, info=info, nested=nested, scoped=scoped)
        if audit:
            info["layout_review"] = audit
    apply_sections(info, nested, scoped)
    for review in info["row_quality"]:
        r = review["row"]
        row = cells[r]
        held = review["status"] == "withheld"
        excluded = set(review["excluded_columns"])
        if (
            not held
            and (len(row) >= _MIN_HIERARCHY_ROW_COLUMNS or r in headings)
            and not any(row[1:-1])
            and all(any(ch.isalpha() for ch in v) for v in (row[0], row[-1]))
        ):
            if r in headings:
                # Keep consecutive headings together. Repeated subheadings
                # (e.g. Male/Female) may share the same enclosing heading.
                if r - 1 in headings:
                    parent_row = r - 1
                elif repeated[headings[r]] == 1:
                    parent_row = None
            section_row = r
            if row[0].strip().endswith((":-", ":")) and row[-1].strip().endswith((":-", "-:", ":")):
                parent_row = r
        if r in periods and not held:
            section_period = {"year": int(periods[r]), "year_row": r}
        period = section_period
        if plan.years_at_edges:
            period = {"year": year(row[1]), "year_row": r}
        elif len(year_columns) == 1:
            j = year_columns[0]
            if j < len(row) and year(row[j]) is not None:
                period = {"year": year(row[j]), "year_row": r}
        entities = {}
        display = row.copy()
        changed = panel[1] if panel and r >= panel[0] else {}
        repeated_header = (
            annual_grid and len(row) > last
            and all(any(ch.isalpha() for ch in row[j]) for j in (0, last))
            and all(search_key(row[j]) == v for j, v in annual.items())
        )
        for c in fact_dimensions:
            if c >= len(row):
                continue
            if (r, c) in wide:
                i, j = wide[r, c]
                entities[j] = (i, cells[i][j])
                display[j] = cells[i][j]
                continue
            origin = r if row[c].strip() else plan.inherited.get((r, c), r)
            if r in cycles:
                origin = cycles[r][1]
            display[c] = cells[origin][c]
            if display[c].strip():
                entities[c] = (origin, display[c])
        if r in subjects:
            entities.update(subjects[r])
            for j, (_, subject) in subjects[r].items():
                display[j] = subject
        for c in range(len(row)):
            origins=expanded_origins.get(f"{r}:{c}",[])
            if not origins or c in excluded or any(
                quality_by_row.get(rr,{}).get("status") not in {"ready","partial"}
                or cc in quality_by_row[rr].get("excluded_columns",[])
                for rr,cc in origins
            ):
                continue
            if len(origins)>1:
                if r in cycles:
                    display[c]=expanded[r][c]
            elif c in fact_dimensions or c in identifiers:
                display[c]=expanded[r][c]
        row_labels = [" / ".join(changed[c]) if c in changed else label for c, label in enumerate(labels)] if changed else labels
        line = " | ".join(
            f"{row_labels[c]}: {v}" if row_labels[c] else v
            for c, v in enumerate(display)
            if c not in info["spacer_columns"] and (held or c not in excluded) and (not changed or v.strip())
        )
        prefix = [str(period["year"])] if period and r not in periods else []
        ancestors = plan.ancestors.get(r, [])
        chain = nested.get(r)
        if chain is None:
            chain = list(dict.fromkeys(i for i in (parent_row, section_row) if i is not None and i != r))
        for ancestor in ancestors:
            prefix.append(" / ".join(cells[ancestor][c] for c in info["hierarchy"]["label_columns"]))
        section_labels = scoped.get(r)
        if info.get("assignment_method") in {"paired_border_segments", "aligned_year_series"}:
            provenance = info["completeness"]
            col = provenance["label_column"]
            chain = []
            section_labels = [
                {"row": i, "column": col, "value": cells[i][col]}
                for i in provenance["sections"].get(str(r), [])
                if 0 <= i < r and col < len(cells[i])
            ]
        if section_labels:
            prefix.append(" ".join(s["value"] for s in section_labels))
        elif chain:
            section_labels = []
            for i in chain:
                # A subtotal contributes its edge labels, never its numeric values.
                refs = [{"row": i, "column": j, "value": cells[i][j]}
                        for j in (0, edge) if j < len(cells[i]) and cells[i][j].strip()]
                section_labels.extend(refs)
                prefix.append(" / ".join(s["value"] for s in refs))
        if section_period and r not in periods and not held:
            # A mirrored year on a separate line is the outermost printed
            # section. Keep its source row as well as the normalized period.
            origin = section_period["year_row"]
            section_labels = [
                {"row": origin, "column": 0, "value": cells[origin][0]},
                *(s for s in section_labels or [] if origin < s["row"]),
            ]
        text = "\n".join([*plan.context, *prefix, line])
        row_context = {"ancestor_rows": ancestors} if ancestors else {}
        pid = out._passage(
            source,
            text,
            table_id=table_id,
            row=r,
            requires_review=held,
            confidence=review["confidence"],
            review_status=review["status"],
            excluded_columns=review["excluded_columns"],
            **row_context,
            **(period or {}),
        )
        info["passage_ids"].append(pid)
        if not held:
            out.passages[-1]["row_context"] = [*plan.context, *prefix]
        if held or not facts:
            continue
        if card_grid:
            indicator = row[card_columns["المؤشر"]]
            value = row[card_columns["القيمة"]]
            unit = row[card_columns["الوحدة"]]
            printed_period = row[card_columns["الفترة"]]
            comparison = row[card_columns["المقارنة"]]
            if comparison or literal_number(value) is None:
                details = [indicator, printed_period, comparison or " ".join(filter(None, (value, unit)))]
                out._passage(source, " · ".join(filter(None, details)), role="text", kind="text", visual_card_row=r)
        for c, value in enumerate(row):
            if not value.strip() or c in excluded:
                continue
            active_path = changed.get(c, paths[c])
            fields = _cell_context(active_path, entities, c, value)
            number = literal_number(value)
            if (r in periods and c in {0, end_col}) or (plan.years_at_edges and c in {1, end_col - 1}) or (repeated_header and c in annual):
                fields["period_label"] = True
            elif (r in code_rows and c in {0, end_col}) or c in identifiers:
                fields["identifier"] = True
            elif annual_grid and c == last and number is not None and re.fullmatch(
                r"[A-Za-z]+[- ]" + re.escape(normalize_digits(value.strip())), normalize_digits(row[0].strip())
            ):
                fields["identifier"] = True
            elif number is not None and c not in fact_dimensions and c not in year_columns:
                fields.update(column_context(active_path) if c in changed else attributes[c], numeric_value=str(number))
                if card_grid and c == card_columns["القيمة"]:
                    if printed_unit := row[card_columns["الوحدة"]].strip():
                        fields["unit"] = printed_unit
                    explicit_years = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", row[card_columns["الفترة"]]))
                    if len(explicit_years) == 1:
                        fields["year"] = int(next(iter(explicit_years)))
                if r in subjects:
                    for label in fields.get("row_labels", []):
                        if label["column"] in subjects[r]:
                            label["source_line"] = 1
                if c in changed:
                    fields["source_column_path"] = paths[c]
                    fields["measure_row"] = panel[0]
                if note := info.get("numberNotes", {}).get(f"{r}:{c}"):
                    fields["value_note"] = note
                if section_labels:
                    fields["section_labels"] = section_labels
                    levels = list(dict.fromkeys(s["row"] for s in section_labels))
                    fields["section_row"] = levels[-1]
                    if len(levels) > 1:
                        fields["parent_section_row"] = levels[-2]
                if box := value_boxes.get(f"{r}:{c}"):
                    fields["value_bbox"] = box
                elif repair := info.get("completeness", {}).get("verified_repairs", {}).get(f"{r}:{c}"):
                    fields["value_bbox"] = repair["bbox"]
                if any(label.strip() in {"%", "٪"} for _, label in entities.values()):
                    fields["unit"] = "%"
                if "unit_label" in info and "unit" not in fields and c not in changed:
                    fields["unit"] = info["unit_label"]
                if "reference_year" in info and not period:
                    fields.setdefault("year", info["reference_year"])
                if (r, c) in plan.quality.validated:
                    fields["arithmetic_status"] = plan.quality.validated[r, c]
                for col, (_, label) in entities.items():
                    if normalized[col] and normalized[col][0] in frozenset(VOCABULARY["age_headers"]):
                        fields["age_group"] = label
                        break
            if (canonical := number_text(value)) != value:
                fields["ascii_value"] = canonical
            out._attach(
                pid,
                "table_facts",
                {
                    "id": f"{pid}:c{c}",
                    "table_id": table_id,
                    "row": r,
                    "column": c,
                    "column_path": active_path,
                    "value": value,
                    "confidence": review["cell_confidence"][c],
                    **row_context,
                    **(period if period and c not in year_columns else {}),
                    **fields,
                },
            )
    if not info["passage_ids"]:
        text = info["text"].strip() or "\n".join(" | ".join(row) for row in cells).strip()
        if text:
            info["passage_ids"].append(
                out._passage(
                    source, text, table_id=table_id, requires_review=True, confidence=0.0, review_status="withheld"
                )
            )


def _text_children(out: PreIngestionDocument, generate: Callable[[str], str] | None, calls: list[Record]) -> None:
    # Wait until all table checks (including later pages) have propagated.
    for source in out.passages:
        if "start" not in source or source.get("requires_review"):
            continue
        pid, text = source["id"], source["text"]
        group = []
        for i, (a, b) in enumerate(sentence_spans(text, out.document["languages"])):
            sentence = {"id": f"{pid}:s{i}", "text": text[a:b], "start": a, "end": b}
            out._attach(pid, "sentences", sentence)
            group.append(sentence)
        if generate is not None and source["role"] not in {"doc_title", "paragraph_title", "unit"}:
            measured = partial(usage.generate_text, generate, page=source["source_page"], events=calls)
            relations, rejected = extract_relations(group, measured)
            if rejected:
                out.quality_report["rejected_triples"] += rejected
                out.quality_report["triple_review_passages"].append(pid)
            for relation in relations:
                out._attach(pid, "triples", {"id": "t_" + _key(pid, relation), **relation})

def _position(block: Block) -> tuple:
    return (block.kind, *(round(v, 2) for v in block.bbox or ()))


def _fragmented_overlay(page: Page, block: Block) -> bool:
    """Flag dense, disconnected OCR fragments inside an unstructured scan."""
    if (
        page.status != "ocr_extracted"
        or page.processing.get("route") != "overlay"
        or not isinstance(block, Image)
        or block.role not in ("", "image")
        or block.visual_rows
    ):
        return False
    lines = [line.strip() for line in block.text.splitlines() if line.strip()]
    # An isolated character, tick or number is not sufficient to flag a scan.
    return len(lines) >= _MIN_FRAGMENTED_LINES and sum(len(line) <= _MAX_FRAGMENTED_LINE_WORDS for line in lines) >= _SHORT_LINE_RATIO * len(lines)


def _page_outlines(pages: list[Page]) -> list[tuple[str, ...]]:
    """Bridge missing saved outlines only between adjacent, agreeing section anchors."""
    outlines = [tuple(page.outline) for page in pages]
    anchor = None
    for i, page in enumerate(pages):
        if i and page.page_idx != pages[i - 1].page_idx + 1:
            anchor = None
        if not outlines[i]:
            continue
        if anchor is not None and outlines[anchor] == outlines[i]:
            outlines[anchor + 1:i] = [outlines[i]] * (i - anchor - 1)
        anchor = i
    return outlines


def _page(
    out: PreIngestionDocument,
    page: Page,
    plans: list[_TablePlan],
    reviewer: LayoutReview | None,
    outline: tuple[str, ...],
    inherited: tuple[tuple[int | None, str], ...],
) -> tuple[tuple[int | None, str], ...]:
    doc = out._source
    n = page.page_idx + 1
    prefix = f"doc:{doc.document_id}/tier:{doc.tier}/" if doc.document_id else ""
    book = search_key(out.document.get("title", ""))
    navigation_page = any(_table_navigation_section(table) for table in page.tables)
    local = [] if outline or navigation_page else list(inherited)
    section = [label for label in outline if search_key(label) != book] if outline else [label for _, label in local]
    blocks = page.blocks or [Block(n, f"page:{n}", None, page.text)]
    positions = Counter(map(_position, blocks))
    # A vector map may be stored as one image with many two-line callouts.
    # Their first numbers are series values, not column titles.
    callouts = [
        t for t in page.tables if _small_label(t)
        and any(re.search(r"[ء-ي]", v) for v in t.cells[0])
        and any(re.search(r"[a-zA-Z]", v) for v in t.cells[1])
        and any(a.strip().isdigit() and b.strip().isdigit()
                for a, b in zip(*t.cells, strict=False))
    ]
    figure_labels = (len(page.images) >= _MIN_PAGE_FIGURE_LABEL_EVIDENCE and sum(map(_small_label, page.tables)) >= _MIN_PAGE_FIGURE_LABEL_EVIDENCE) or (
        bool(page.images) and len(callouts) >= _MIN_PAGE_CALLOUTS and len(callouts) * 2 > len(page.tables)
    )
    for i, block in enumerate(blocks, 1):
        if block.role in {"header", "footer", "page_number"}:
            continue
        text = block.text.strip()
        typed = (_typed_heading(text) if not outline and not navigation_page and block.kind == "text"
                 and block.role in {"", "text", "paragraph", "body", "doc_title", "paragraph_title"} else None)
        if text and (block.role in {"doc_title", "paragraph_title"} or typed):
            if (block.role == "doc_title" and not out.document.get("title")
                    and (out._source.file_suffix != "pdf" or page.page_idx == 0)):
                out.document["title"] = text
                book = search_key(block.text)
            # Keep the book title on the document and the original source block.
            if book and search_key(block.text) == book:
                section = [label for label in outline if search_key(label) != book] if outline else [label for _, label in local]
                continue
            if outline:
                section = [label for label in outline if search_key(label) != book]
                if not section or section[-1] != text:
                    section.append(text)
            elif typed:
                kind, title = typed
                depth = _DEPTH[kind]
                local = [(level, label) for level, label in local if level is not None and level < depth]
                local.append((depth, title))
                section = [label for _, label in local]
            else:
                local = [(level, label) for level, label in local if level is not None]
                local.append((None, text))
                section = [label for _, label in local]
        # Keep citations navigable in this specific export. Identity follows
        # the physical region, independent of tier and detector block order.
        position = _position(block)
        fallback = block.locator if not block.bbox or positions[position] > 1 else None
        source = {
            "evidence_id": _key(out.document["id"], n, position, fallback),
            "page": n,
            "printed_page": page.printed_page,
            "source_page": doc.page_sources[n - 1][0] if doc.page_sources else n,
            "locator": block.locator,
            "citation": prefix + f"page:{n}" + (f"/block:{i}" if page.blocks else ""),
            "bbox": list(block.bbox) if block.bbox else None,
            "section_path": section,
            "kind": block.kind,
            "role": block.role or block.kind,
        }
        if isinstance(block, QRCode):
            out._passage(source, block.text, qr_code=block.payload())
            continue
        if isinstance(block, (Table, Image)):
            # Match the caption/footnote adjacency convention of the structured export.
            left, right = i - 1, i
            while left and blocks[left - 1].role in {"caption", "unit"}:
                left -= 1
            while right < len(blocks) and blocks[right].role in {"footnote", "unit"}:
                right += 1
            leading = blocks[left : i - 1]
            if isinstance(block, Table):
                # On rotated pages the unit inside a grid can precede it in
                # model order, with a running margin between unit and caption.
                if block.bbox:
                    x0, y0, x1, y1 = block.bbox
                    units = [
                        b
                        for b in blocks[max(0, left - 1) : left] + blocks[i : i + 4]
                        if b.kind == "text"
                        and b.bbox
                        and len(b.text) < _UNIT_LABEL_LENGTH_LIMIT
                        and x0 <= b.bbox[0]
                        and b.bbox[2] <= x1
                        and y0 <= b.bbox[1]
                        and b.bbox[3] <= y1
                        and table_context([b.text], []).get("unit_label")
                    ]
                    if len(units) == 1:
                        source["unit_text"] = [units[0].text]
                        source["unit_locator"] = units[0].locator
                        if left and blocks[left - 1] is units[0]:
                            left -= 1
                            while left and blocks[left - 1].role in {"header", "footer", "page_number", "caption"}:
                                left -= 1
                left = _table_caption_start(blocks, left, block)
                leading = [b for b in blocks[left : i - 1] if b.role not in {"header", "footer", "page_number"}]
                captions = [
                    b.text.strip() for b in leading if b.text.strip() and b.locator != source.get("unit_locator")
                ]
                if captions:
                    source["caption_text"] = captions
            source["context_locators"] = [b.locator for b in leading + blocks[i:right]]
        if isinstance(block, Table):
            unit_lines = [b.text for b in leading if b.role == "unit"] + source.get("unit_text", [])
            from_ocr = page.status == "ocr_extracted" or bool(block.column_edges and ":scanned-table:" in block.locator)
            if page.processing.get("route") == "mixed":
                from_ocr = ":grid:" in block.locator or ":vision-table:" in block.locator
            if check := page.processing.get("table_completeness", {}).get(block.locator):
                source["completeness"] = check
            if block.locator in page.processing.get("periodic_layout", ()):
                source["periodic_layout"] = page.processing["periodic_layout"][block.locator]
            plans.append(_table(out, source, block, from_ocr, figure_labels, unit_lines, reviewer))
        elif isinstance(block, (Image, Formula)):
            fid = "fig_" + source["evidence_id"]
            info = {**block.to_dict(), **source, "id": fid}
            if _fragmented_overlay(page, block):
                info["requires_review"] = True
                info["verification"] = {"reasons": ["fragmented_overlay_ocr"]}
            out.figures.append(info)
            text = block.text.strip()
            if isinstance(block, Image) and block.visual_rows:
                text = "\n".join([text, *(" | ".join(row) for row in block.visual_rows)]).strip()
            if text:
                info["passage_id"] = out._passage(
                    source, text, figure_id=fid, requires_review=info.get("requires_review", False)
                )
        elif (
            figure_labels
            and block.bbox
            and re.search(r"\d", block.text)
            and any(
                t.bbox
                and max(t.bbox[0], block.bbox[0]) < min(t.bbox[2], block.bbox[2])
                and max(t.bbox[1], block.bbox[1]) < min(t.bbox[3], block.bbox[3])
                for t in page.tables
                if _small_label(t)
            )
        ):
            # Text extraction can repeat a map's unbound numeric callouts.
            out._passage(source, block.text, requires_review=True)
        else:
            review = [*page.processing.get("arabic_book_ocr", {}).get("unverified_locators", []),
                      *page.processing.get("nuqta_primary", {}).get("unverified_locators", [])]
            book_text = bool(review) and (":book-line:" in block.locator or ":arabic-book-model" in block.locator)
            ocr_model = ":arabic-book-model" in block.locator or ":nuqta-text" in block.locator
            for spans in passages(block.text, out.document["languages"], out.document["max_passage_chars"]):
                start, end = spans[0][0], spans[-1][1]
                out._passage(source, block.text[start:end], start=start, end=end,
                             **({"confidence": CONFIDENCE_POLICY["ocr_cap"]} if ocr_model else {}),
                             **({"requires_review": True} if book_text or block.locator in review else {}))
    return () if outline or navigation_page else tuple(local)


def _verify_figures(out: PreIngestionDocument) -> None:
    """A chart cannot bypass a quarantined source table, even across pages."""
    by_locator = {t["locator"]: t for t in out.tables}
    passages = {p["id"]: p for p in out.passages}
    for f in out.figures:
        if f["role"] not in {"map", "chart"}:
            continue
        data = f.get("chart_data", {})
        series = data.get("series", [])
        reasons = set()
        checked = 0
        for locator in f.get("source_tables", []):
            if locator not in by_locator or by_locator[locator]["requires_review"]:
                reasons.add("unverified_source_table")
        if f["role"] == "map":
            source = f.get("source_tables", [])
            table = by_locator.get(source[0]) if len(source) == 1 else None
            observations = data.get("observations", [])
            if not table or not observations:
                reasons.add("missing_map_source")
            else:
                # Check the display rows as well as the observations. The
                # display rows are what the searchable passage actually uses.
                legend = data.get("legend", [])
                displayed = f.get("visual_rows", [])
                names = [item["label"] for item in legend]
                labels = [item["arabic"] + " / " + item["label"] for item in legend]
                entries = {(item["region"], item["sector"]): item["value"] for item in observations}
                if (
                    not displayed
                    or len(names) != _FIGURE_SERIES_PAIR_COUNT
                    or displayed[0][1:-1] != labels
                    or len(entries) != len(observations)
                    or len(entries) != 2 * (len(displayed) - 1)
                    or len({row[0] for row in displayed[1:] if row}) != len(displayed) - 1
                    or any(
                        len(row) != _FIGURE_COMPARISON_ROW_COLUMNS or row[1:-1] != [entries.get((row[0], name)) for name in names]
                        for row in displayed[1:]
                    )
                ):
                    reasons.add("map_display_conflict")
                for item in observations:
                    r, c = item["source_row"], item["source_column"]
                    if (
                        not 0 <= r < len(table["cells"])
                        or not 0 <= c < len(table["cells"][r])
                        or table["cells"][r][c] != item["value"]
                        or search_key(table["cells"][r][0]) != search_key(item["region"])
                    ):
                        reasons.add("map_value_conflict")
                    else:
                        checked += 1
        for s in series:
            if s.get("method") == "source_table" and f.get("visual_rows"):
                rows = f["visual_rows"]
                values = s.get("values", [])
                if not any(
                    all(len(row) > i and row[i] == v for row, v in zip(rows[1:], values, strict=True))
                    for i, name in enumerate(rows[0])
                    if i and name == s.get("label") and len(rows) == len(values) + 1
                ):
                    reasons.add("series_display_conflict")
            if s.get("method") in {"geometry", "unresolved"}:
                reasons.add("estimated_or_unresolved")
            if s.get("incomplete"):
                reasons.add("incomplete_labels")
            if s.get("axis_warning"):
                reasons.add("axis_conflict")
            if s.get("discrepancies"):
                reasons.add("value_conflict")
            if s.get("kind") == "pie" and abs(s.get("printed_sum", 0) - defaults.PERCENT) > defaults.PIE_TOLERANCE:
                reasons.add("percentage_total")
            if s.get("method") == "source_table":
                refs = s.get("sources", [])
                years = data.get("categories", [])
                if not refs or len(refs) != len(years) or len(refs) != len(s.get("values", [])):
                    reasons.add("missing_series_sources")
                    continue
                for ref, period, value in zip(refs, years, s["values"], strict=True):
                    table = by_locator.get(ref["locator"])
                    r = ref["row"] - 1
                    if (
                        not table
                        or table["requires_review"]
                        or not 0 <= r < len(table["cells"])
                        or not any(
                            c < len(table["cells"][r])
                            and table["cells"][r][c] == value
                            and any((chart_period(label) or str(year(label))) == period for label in path)
                            for c, path in enumerate(table["column_paths"])
                        )
                    ):
                        reasons.add("unverified_series_value")
                    else:
                        checked += 1
        if f.get("requires_review") and not reasons:
            reasons.add("parser_review")
        f["verification"] = {
            "kind": data.get("kind"),
            "source_values_checked": checked,
            "reasons": sorted(reasons),
            "legends": [s["legend"] for s in series if s.get("legend")],
        }
        if reasons:
            if f["role"]=="chart":
                f["verification"]["point_audit"]=point_audit(f,out.tables)
            f["requires_review"] = True
            if f.get("passage_id") in passages:
                passages[f["passage_id"]]["requires_review"] = True


def prepare(
    doc: ParseResult,
    languages: tuple[str, ...] | list[str],
    max_passage_chars: int,
    extract_sentences: bool,
    extract_table_facts: bool,
    generate: Callable[[str], str] | None,
    build_index: bool,
    max_chunk_tokens: int = defaults.EVIDENCE_TOKENS,
    build_graph: bool = True,
    *,
    table_resolver: Callable[[str], str] | None = None,
    max_table_reviews: int = 8,
) -> PreIngestionDocument:
    from . import __version__

    if not languages or set(languages) - {"ar", "en"}:
        raise ValueError(message("error.invalid_sentence_languages"))
    if max_passage_chars < 1:
        raise ValueError(message("error.max_passage_chars_must_be_positive"))
    if type(max_chunk_tokens) is not int or max_chunk_tokens < 1:
        raise ValueError(message("error.invalid_chunk_tokens"))
    pages = [{"page": p.page_idx + 1, "status": p.status, "processing": p.processing} for p in doc.pages]
    total = doc.total_pages or len(pages)
    out = PreIngestionDocument(
        {
            "id": doc.document_id or _key([p.to_dict() for p in doc.pages]),
            **({"title": doc.source_title} if doc.source_title else {}),
            "file_suffix": doc.file_suffix,
            "tier": doc.tier,
            "parse_mode": doc.parse_mode,
            "usage": doc.exported_usage,
            "parser_version": __version__,
            "total_pages": total,
            "pages": pages,
            "page_sources": [list(span) for span in doc.page_sources],
            "languages": list(languages),
            "max_passage_chars": max_passage_chars,
            "max_chunk_tokens": max_chunk_tokens,
            "extract_sentences": extract_sentences,
            "extract_table_facts": extract_table_facts,
            "extract_triples": generate is not None,
            "build_index": build_index,
            "build_graph": build_graph,
        },
        doc,
    )
    report = out.quality_report
    if table_resolver is not None and not callable(table_resolver):
        raise TypeError("table_resolver must be callable")
    calls: list[Record] = []

    def resolve(prompt: str) -> str:
        page = json.loads(prompt.rsplit("\n", 1)[1])["page"]
        physical = doc.page_sources[page - 1][0] if doc.page_sources else page
        return usage.generate_text(table_resolver, prompt, physical, calls, task="table_layout")

    reviewer = LayoutReview(resolve, max_table_reviews) if table_resolver is not None and extract_table_facts else None
    report.update(rejected_triples=0, triple_review_passages=[])
    unresolved = []
    plans: list[_TablePlan] = []
    previous_page = None
    inherited: tuple[tuple[int | None, str], ...] = ()
    for page, outline in zip(doc.pages, _page_outlines(doc.pages), strict=True):
        if previous_page is None or page.page_idx != previous_page + 1:
            inherited = ()
        start, plans_before = len(out.passages), len(plans)
        inherited = _page(out, page, plans, reviewer, outline, inherited)
        previous_page = page.page_idx
        has_text = len(out.passages) > start
        if page.status == "ocr_extracted":
            has_text = any(not p.get("requires_review") for p in out.passages[start:])
        if page.status != "blank" and (
            page.status not in {"extracted", "ocr_extracted"}
            or (len(plans) == plans_before and not has_text)
        ):
            unresolved.append(page.page_idx + 1)
    # Later totals can implicate earlier cells. Emit table rows only after
    # resolving the complete chain, preserving physical passage order.
    assess_tables([plan.quality for plan in plans])
    for t in out.tables:
        reconcile(t)
    report["reconciliation"] = dict(Counter(
        check["reconciliation"]["classification"]
        for t in out.tables for check in t["checks"] if "reconciliation" in check
    ))
    report["statistical_review"] = plan_statistical_review(out.to_dict())
    report["quarantined_text_copies"] = quarantine_copies(out.tables, out.passages)
    if extract_sentences:
        _text_children(out, generate, calls)
    other, out.passages = out.passages, []
    cursor = 0
    for plan in plans:
        out.passages.extend(other[cursor:plan.position])
        _emit_table(out, plan, extract_table_facts)
        cursor = plan.position
    out.passages.extend(other[cursor:])
    if reviewer:
        report["layout_review"] = {
            "calls": max_table_reviews - reviewer.remaining,
            "outcomes": dict(Counter(t["layout_review"]["status"] for t in out.tables if "layout_review" in t)),
        }
    if calls:
        stats = out.document.setdefault("usage", {})
        stats["vllm"] = usage.merge_model_usage(stats.get("vllm", usage.model_usage([])), usage.model_usage(calls))
    _verify_figures(out)
    if extract_table_facts:
        enrich_facts(out.passages, out.table_facts, out.tables)
        if any(p.processing.get("statistical_audit") for p in doc.pages):
            from .statistical_audit import apply_audits
            apply_audits(doc, out)
    for passage in out.retrieval_passages():
        passage["normalized_text"] = normalize_for_search(passage["text"])
    build_chunks(out, _key)
    out.analytics = discover(out, _key)
    out.semantic = semantic_links(out, _key)
    report["analytics"] = {
        **{name: len(rows) for name, rows in out.analytics.items() if isinstance(rows, list)},
        "issues": out.analytics["issues"],
        "eligible_observations": sum("issue" not in row for row in out.analytics["observations"]),
    }
    report["semantic"] = {name: len(rows) for name, rows in out.semantic.items()}
    if build_graph:
        out.knowledge_graph = build_knowledge_graph(out, _key)
    profiles = table_profiles(out.to_dict())
    for table in out.tables:
        table["retrieval_metadata"] = profiles[table["id"]]
    prepare_context(out.tables, out.passages, out.document.get("title", ""))
    prepare_search_text(out)
    for chunk in out.chunks:
        if chunk["chunk_type"]=="table_row":
            chunk["table_ref"]=profiles[chunk["parent_id"]]["ref"]
    report["table_profiles"] = sum(p["status"] != "withheld" for p in profiles.values())
    report["graph_nodes"] = len(out.knowledge_graph["nodes"])
    report["graph_edges"] = len(out.knowledge_graph["edges"])
    node_ids = {node["id"] for node in out.knowledge_graph["nodes"]}
    report["dangling_edges"] = sum(
        e["source"] not in node_ids or e["target"] not in node_ids for e in out.knowledge_graph["edges"]
    )
    report["graph_relations"] = dict(Counter(edge["type"] for edge in out.knowledge_graph["edges"]))
    if doc.vision_reviews:
        out.text_reviews = [dict(r) for r in doc.vision_reviews if r.get("task") == "text"]
        out.visual_reviews = [dict(r) for r in doc.vision_reviews if r.get("task") != "text"]
        if out.text_reviews:
            report["text_reviews"] = dict(Counter(r["status"] for r in out.text_reviews))
        reviews = {r["locator"]: r for r in doc.vision_reviews}
        verified = {r["verified_grid"]["locator"]: r for r in doc.vision_reviews if r.get("verified_grid")}
        for table in out.tables:
            review = verified.get(table["locator"])
            if review and review["verified_grid"].get("cells") == table["cells"]:
                table["source_recovery"] = {"task": review["verified_grid"].get("source_kind", review["task"]), "source_locator": review["locator"],
                    "model": review.get("model"), "method": review["verified_grid"].get("method")}
        outcomes = Counter()
        for item in [*out.tables, *out.figures]:
            if item.get("requires_review") and item["locator"] in reviews:
                review = reviews[item["locator"]]
                parent = review.get("table_id", review.get("figure_id"))
                if parent and parent != item["id"]:
                    outcomes["stale"] += 1
                    continue
                item["vision_review"] = screen_suggestion(item, review)
                outcomes[item["vision_review"]["status"]] += 1
        report["vision_reviews"] = dict(outcomes)
    flagged = [t["id"] for t in out.tables if t["requires_review"]]
    charts = [f["id"] for f in out.figures if f.get("requires_review")]
    parents = {s["id"]: s["passage_id"] for s in out.sentences}
    orphans = sum(
        any(parents.get(ref) != triple["passage_id"] for ref in triple["sentence_ids"]) for triple in out.triples
    )
    partial = len(pages) != total
    rows = [row for t in out.tables for row in t["row_quality"]]
    visual_pages = [p.page_idx + 1 for p in doc.pages if p.processing.get("visual_page_review", {}).get("required")]
    if visual_pages:
        out.document["visual_pages_requiring_review"] = visual_pages
    review = unresolved or flagged or charts or visual_pages or report["rejected_triples"] or orphans or not out.passages
    report.update(
        confidence_policy=CONFIDENCE_POLICY.copy(),
        page_routes=dict(Counter(p.processing["route"] for p in doc.pages if "route" in p.processing)),
        ocr_issues=dict(Counter(issue for p in doc.pages for issue in p.processing.get("issues", []))),
        ocr_recovery=dict(Counter(p.processing["recovery"] for p in doc.pages if "recovery" in p.processing)),
        tables_partially_released=sum(t["review_scope"] == "partial" for t in out.tables),
        tables_withheld=sum(t["review_scope"] == "table" for t in out.tables),
        rows_partially_released=sum(row["status"] == "partial" for row in rows),
        rows_withheld=sum(row["status"] == "withheld" for row in rows),
        cells_withheld=sum(len(row["excluded_columns"]) for row in rows),
        arithmetic_checks=dict(Counter(check["status"] for t in out.tables for check in t["checks"])),
        tables_checked=sum(bool(t["checks"]) for t in out.tables),
        numeric_cells=sum("numeric_value" in f for f in out.table_facts),
        assigned_tables=sum(bool(t.get("valueBoxes")) for t in out.tables),
        assigned_numeric_cells=sum("value_bbox" in f for f in out.table_facts),
        normalized_cells=sum("normalized_value" in f for f in out.table_facts),
        cells_with_status=sum("data_status" in f for f in out.table_facts),
        oversized_chunks=sum(bool(c.get("oversized")) for c in out.chunks),
        cells_checked=sum("arithmetic_status" in f for f in out.table_facts),
        status="needs_review" if review else "partial" if partial else "ready",
        total_pages=total,
        selected_pages=len(pages),
        partial=partial,
        extracted_pages=sum(p.status in {"extracted", "ocr_extracted"} for p in doc.pages),
        blank_pages=[p.page_idx + 1 for p in doc.pages if p.status == "blank"],
        unresolved_pages=unresolved,
        visual_pages_requiring_review=visual_pages,
        tables_requiring_review=len(flagged),
        table_review_reasons=dict(Counter(reason for t in out.tables for reason in t["review_reasons"])),
        retrieval_passages=sum(1 for _ in out.retrieval_passages()),
        review_table_ids=flagged,
        review_figure_ids=charts,
        visual_review_reasons=dict(
            Counter(reason for f in out.figures for reason in f.get("verification", {}).get("reasons", []))
        ),
        orphan_triples=orphans,
        **{name: len(getattr(out, name)) for name in _COLLECTIONS},
    )
    if out.usage:
        out.usage["pre_ingestion"] = {
            **{k: report[k] for k in ("passages", "chunks", "table_facts", "sentences", "triples")},
            "facts": report["numeric_cells"],
            "nodes": len(out.knowledge_graph.get("nodes", [])),
            "edges": len(out.knowledge_graph.get("edges", [])),
        }
    return out
