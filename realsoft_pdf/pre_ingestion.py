"""Passage-aligned evidence built from a ParseResult without repeating OCR."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .analytics import discover
from .book import normalize_for_search, search_key
from .chart_review import point_audit
from .charts import chart_period
from .comparison import compare
from .evidence_chunks import build_chunks
from .evidence_review import quarantine_copies, reconcile, screen_suggestion
from .evidence_search import prepare_search_text, search_facts, search_passages
from .evidence_text import extract_relations, passages, sentence_spans
from .hierarchy import continuation_heading, flat_continuation, numbered_hierarchy, table_part
from .knowledge_graph import Graph, build_knowledge_graph, related_facts
from .pdf import Block, Formula, Image, Page, ParseResult, Table
from .rag_markdown import SEPARATOR, rag_markdown
from .rag_partition import RagChunking
from .semantic_facts import enrich_facts
from .semantic_links import semantic_links
from .statistical_checks import (
    annual_percentages,
    arithmetic,
    column_context,
    contradictory_total,
    literal_number,
    table_context,
    year,
)
from .table_metadata import table_profiles
from .table_quality import CONFIDENCE_POLICY, TableQuality, assess_tables

if TYPE_CHECKING:
    from .vision import RegionReader

Record = dict[str, Any]
_COLLECTIONS = ("passages", "sentences", "triples", "tables", "table_facts", "figures", "sections", "chunks")
_SCHEMA = {"schema": "realsoft.pre_ingestion", "schema_version": "1.0"}


def _key(*parts: Any) -> str:
    data = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()[:32]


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
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)

    def rag_markdown(
        self,
        *,
        title: str = "",
        separator: str = SEPARATOR,
        detailed: bool = True,
        include_review: bool = False,
        chunking: RagChunking | None = None,
    ) -> str:
        """Export released passages and comparable annual series as standalone Markdown."""
        return rag_markdown(
            self.to_dict(),
            title=title,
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

    def vision_candidates(self, reader: RegionReader, *, locators: list[str], limit: int = 4,
                          on_progress: Callable[[int, int], None] | None = None) -> list[Record]:
        """Read selected flagged previews locally. Never replace or index model suggestions."""
        from .vision import _cells

        selected = list(dict.fromkeys(locators))
        flagged = {t["locator"]: t for t in [*self.tables, *self.figures]
                   if t.get("requires_review") and t["role"] in {"table", "chart"}}
        if limit < 1 or len(selected) > limit or any(key not in flagged for key in selected):
            raise ValueError("Select only flagged table or chart locators within the vision limit")
        previews = {t.locator: t.preview for t in self._source.tables if t.locator in flagged}
        previews.update({b.locator: b.data for p in self._source.pages for b in p.images if b.locator in flagged})
        results = []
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
            preview = previews.get(key)
            if not preview:
                results.append({**candidate, "status": "missing_preview"})
                continue
            candidate["image_sha256"] = hashlib.sha256(preview).hexdigest()
            try:
                rows = _cells(reader.recognize(preview, task))
            except (RuntimeError, ValueError, OSError) as exc:
                results.append({**candidate, "status": "error", "error": type(exc).__name__})
                continue
            if len(rows) < 2 or len(rows[0]) < 2:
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
        separator: str = SEPARATOR,
        detailed: bool = True,
        include_review: bool = False,
        chunking: RagChunking | None = None,
    ) -> Path:
        """Write a new .json or .md file or an empty directory with UTF-8 JSONL and assets."""
        path = Path(target)
        if path.suffix.lower() == ".md":
            content = self.rag_markdown(
                separator=separator, detailed=detailed, include_review=include_review, chunking=chunking
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(content)
            return path
        if path.suffix.lower() == ".json":
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as stream:
                json.dump(self.to_dict(), stream, ensure_ascii=False, allow_nan=False)
            return path
        path.mkdir(parents=True, exist_ok=True)
        if any(path.iterdir()):
            raise FileExistsError(f"Choose an empty export directory: {path}")

        def write(name: str, data: bytes) -> None:
            file = path / name
            file.parent.mkdir(exist_ok=True)
            with file.open("xb") as output:
                output.write(data)

        self._source._write_assets(write)
        write("markdown.md", self._source.markdown().encode())
        collections = {name: getattr(self, name) for name in _COLLECTIONS}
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
            len(candidate) >= 5
            and sum(bool(v.strip()) for v in candidate) >= 4
            and sum(year(v) is not None for v in candidate) >= 2
            and candidate[0]
            and candidate[-1]
        ):
            return start, start + 1
        if (
            len(candidate) >= 5
            and not candidate[0]
            and not candidate[-1]
            and start + 2 < len(table.cells)
            and table.cells[start + 1][0]
            and table.cells[start + 1][-1]
            and sum(bool(v) for v in candidate) >= 3
            and all(
                not v or (j < len(table.cells[start + 1]) and any(x.isalpha() for x in table.cells[start + 1][j]))
                for j, v in enumerate(candidate)
            )
        ):
            return start, start + 2
        if len(candidate) >= 3 and all(any(ch.isalpha() for ch in v) for v in candidate):
            return start, start + 1
    return 0, table.header_row_count


def _headers(table: Table, start: int, end: int) -> list[list[str]]:
    """Prefer parser-proven paths. Expand only explicit merges in physical header rows."""
    width = max(map(len, table.cells), default=0)
    rows = [row + [""] * (width - len(row)) for row in table.cells[:end]]
    for r, c, height, span in table.cell_spans:
        if 0 <= r < len(rows) and 0 <= c < width:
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
        labels = [label.strip() for label in path if label.strip()] or [
            row[i].strip() for row in rows[start:] if row[i].strip()
        ]
        paths.append(list(dict.fromkeys(labels)))
    return paths


def _translated_heading(paths: list[list[str]], rows: list[list[str]]) -> None:
    """Split a bilingual heading only for a consistent pair of script-specific columns."""
    if len(paths) != 3 or len(paths[0]) != 1 or paths[1] or len(rows) < 2:
        return

    def script(value: str) -> str:
        latin = bool(re.search("[A-Za-z]", value))
        arabic = bool(re.search("[ء-ي]", value))
        return "ar" if arabic and not latin else "en" if latin and not arabic else ""

    labels = paths[0][0].splitlines()
    if len(labels) != 2 or {script(v) for v in labels} != {"ar", "en"}:
        return
    if not all(len(row) == 3 and script(row[0]) == "en" and script(row[1]) == "ar" for row in rows):
        return
    paths[:2] = [[v] for v in sorted(labels, key=script, reverse=True)]


def _paired_measures(paths: list[list[str]]) -> dict[int, int]:
    """Pair repeated percent headings only within the same parent and a complete alternating sequence."""
    groups: dict[tuple[str, ...], list[int]] = {}
    for i, path in enumerate(paths):
        if path and path[-1] in ("%", "٪"):
            groups.setdefault(tuple(path[:-1]), []).append(i)
    result = {}
    for parent, cols in groups.items():
        if len(cols) < 2 or cols != list(range(cols[0], cols[-1] + 1, 2)) or cols[-1] + 1 >= len(paths):
            continue
        partners = [paths[i + 1] for i in cols]
        if any(
            not p
            or tuple(p[:-1]) != parent
            or not re.search(r"\b(?:quantity|qty|value|amount|count|number)\b|الكمية|القيمة|العدد", p[-1], re.I)
            for p in partners
        ):
            continue
        if len({search_key(p[-1]) for p in partners}) == len(cols):
            result.update({i: i + 1 for i in cols})
    return result


_DIMENSIONS = {
    "المحافظة",
    "المحافظات",
    "الولاية",
    "الولايات",
    "الدولة",
    "المدينة",
    "البيان",
    "الفئة",
    "governorate",
    "governorates",
    "country",
    "city",
    "item",
    "category",
    "age group",
    "age groups",
    "فئات السن age group",
    "educational level",
    "registered type",
    "commodity",
    "products",
    "المنتجات",
    "economic activity",
    "النشاط الاقتصادي",
    "wilayat",
    "المحافظة governorate",
    "region/country",
    "section",
    "destination",
    "الجهة",
    "الدول",
    "items",
    "البنود",
    "السلعة",
    "nationality",
    "الجنسية",
    "month",
    "الشهر",
    "specialization",
    "sector",
    "فئات السن",
}
_PACKED = re.compile(r"[-+−]?\d[\d,.٬٫]*(?:\s+[-+−]?\d[\d,.٬٫]*){2,}")
_PAIR = re.compile(r"\d[\d,.٬٫]*\s+\d[\d,.٬٫]*")
_TABLE_NUMBER = re.compile(r"^\s*\d{1,3}\s*[-–]\s*\d{1,3}(?:\s|$)")


def _table_caption_start(blocks: list[Block], left: int) -> int:
    """Bound untagged caption text by a numbered heading on this page."""
    for j in range(left - 1, max(-1, left - 6), -1):
        block = blocks[j]
        if block.role in {"header", "page_number"}:
            continue
        if (
            block.kind != "text"
            or block.role not in {"", "text", "paragraph_title", "caption"}
            or len(block.text) > 450
        ):
            break
        if _TABLE_NUMBER.match(block.text) or continuation_heading(block.text) or (
            block.role == "caption" and re.fullmatch(r"\s*\d{1,3}\s*[-–]\s*\d{1,3}\s*", block.text)
        ):
            return j
    return left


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
        len(table.cells) == 2
        and 2 <= len(table.cells[0]) <= 3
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


def _table(
    out: PreIngestionDocument,
    source: Record,
    table: Table,
    ocr: bool,
    figure_labels: bool,
    units: list[str],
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
        and width >= 5
        and [end - 1, 1, 1, width - 2] in table.cell_spans
        and any(r == end + 1 and w > 1 for r, _, _, w in table.cell_spans)
        and sum(bool(v) for v in table.cells[end + 1]) == 1
        and sum(bool(v) for v in table.cells[end]) >= 5
        and all(not v or any(ch.isalpha() for ch in v) for v in table.cells[end])
    ):
        end += 1
    paths = _headers(table, start, end)
    # When a code and its name always share one physical body cell,
    # preserve both headings on that label. A row with distinct cells
    # must keep its two original columns.
    if width >= 3 and [list(map(search_key, path)) for path in paths[:2]] == [["isic code"], ["economic activity"]]:
        merged = {r for r, c, h, w in table.cell_spans if c == 0 and h == 1 and w == 2}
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
            and w == 2
            and c + 1 < width
            and len(paths[c]) >= 2
            and paths[c] == paths[c + 1]
            and all(c + 1 < len(row) and not row[c + 1].strip() for row in table.cells)
        ):
            paths[c + 1] = []
    _translated_heading(paths, table.cells[end:])
    percentage_pairs = annual_percentages(paths) or _paired_measures(paths)
    for pct, adjacent in percentage_pairs.items():
        paths[pct] = [*paths[adjacent], paths[pct][-1]]
    normalized = [tuple(map(search_key, path)) for path in paths]
    counts = Counter(normalized)
    # Keep physical indices intact. Ignore empty separators only when the
    # entire raw column, including the header, is blank.
    populated = {c for row in table.cells for c, v in enumerate(row) if v.strip()}
    spacers = [c for c, path in enumerate(paths) if not path and c not in populated]
    dimensions = [i for i, path in enumerate(normalized) if len(path) == 1 and path[0] in _DIMENSIONS]
    if normalized and normalized[0] == ("isic code", "economic activity"):
        dimensions.insert(0, 0)
    # Financial statements often indent labels into physical subcolumns
    # covered by one heading. They must be mutually exclusive, never measures.
    label_columns = set()
    for r, c, h, w in table.cell_spans:
        if (
            start <= r < end
            and c == 0
            and h == 1
            and 1 < w < width
            and all(j in dimensions for j in range(w))
            and len(set(normalized[:w])) == 1
            and all(
                sum(bool(v.strip()) for v in row[:w]) <= 1
                and all(not v.strip() or any(ch.isalpha() for ch in v) for v in row[:w])
                for row in table.cells[end:]
            )
        ):
            label_columns.update(range(w))
    inherited = {}
    for r, c, h, w in table.cell_spans:
        if (
            r >= end
            and w == 1
            and h > 1
            and c in dimensions
            and r + h <= len(table.cells)
            and 0 <= c < len(table.cells[r])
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
    if end < len(table.cells) and {search_key(v) for v in table.cells[end] if v.strip()} == {"mn. r.o", "مليون ر.ع"}:
        context_rows.append(end)
    if (
        table.cells
        and sum(bool(v.strip()) for v in table.cells[-1]) == 1
        and re.fullmatch(r"\*\s*provisional", table.cells[-1][0].strip(), re.I)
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
    if table.requires_review:
        reasons.append("parser_flag")
    if width == 1 and out._source.file_suffix == "pdf":
        reasons.append("single_column_fragment")
    if figure_labels and _small_label(table):
        reasons.append("possible_figure_labels")
    years_at_edges = (
        width >= 6
        and normalized[0] == normalized[1]
        and normalized[-1] == normalized[-2]
        and all(i in dimensions for i in (0, 1, width - 2, width - 1))
        and len(body_rows) >= 3
        and all(
            len(table.cells[r]) == width
            and year(table.cells[r][1]) is not None
            and table.cells[r][1] == table.cells[r][-2]
            for r in body_rows
        )
    )
    if years_at_edges:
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
    if not body_rows:
        reasons.append("no_data_rows")
    elif contradictory_total(table.cells[body_rows[-1]]):
        reasons.append("conflicting_total_labels")
    metadata = table_context(context, paths)
    heading = next(iter(source.get("caption_text", [])), "")
    part = table_part(heading, units, paths, source["page"], out.tables)
    hierarchy = None
    checks = []
    if not set(reasons) - {"packed_numbers", "uneven_rows"}:
        # A damaged row must not disable independent checks elsewhere. Mask
        # ragged rows entirely so shifted values never become operands.
        matrix = [row if len(row) == width else [""] * width for row in table.cells]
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
    if part:
        info["part"] = part
    if hierarchy and hierarchy.metadata:
        info["hierarchy"] = hierarchy.metadata
    out.tables.append(info)
    year_columns = [
        j
        for j, path in enumerate(normalized)
        if path
        and path[-1]
        in {"year", "years", "السنة", "السنوات", "السنة year", "السنوات years", "year السنة", "years السنوات"}
    ]
    info["year_columns"] = year_columns
    identities = set(dimensions + year_columns) | label_columns
    if hierarchy:
        identities.update(hierarchy.metadata.get("label_columns", []))
    quality = TableQuality(info, body_rows, packed, identities, ocr)
    return _TablePlan(
        len(out.passages),
        source,
        quality,
        dimensions,
        inherited,
        context,
        hierarchy.ancestors if hierarchy else {},
        years_at_edges,
    )


def _emit_table(out: PreIngestionDocument, plan: _TablePlan, facts: bool) -> None:
    source = plan.source
    info = plan.quality.table
    table_id = info["id"]
    cells, paths = info["cells"], info["column_paths"]
    normalized = [tuple(map(search_key, path)) for path in paths]
    attributes = [column_context(path) for path in paths]
    labels = [" / ".join(path) for path in paths]
    if plan.years_at_edges:
        labels[1] = labels[-2] = "Year"
    year_columns = info["year_columns"]
    # Mirrored identifiers spanning the same period rows are labels, even
    # when their literal tokens are numbers and a table-wide unit is printed.
    end_col = len(paths) - 1
    spans = {(r, c, h) for r,c,h,w in info.get("cellSpans",[]) if w==1 and h>1}
    code_rows = {
        r for r,c,h in spans if c==0 and (r,end_col,h) in spans
        and len(year_columns)==1 and 0<year_columns[0]<end_col and r+h<=len(cells)
        and len(cells[r])>end_col and cells[r][0].strip()==cells[r][end_col].strip()
        and all(len(cells[j])>year_columns[0] and year(cells[j][year_columns[0]]) for j in range(r,r+h))
    }
    section_period = None
    # If every section begins with the same year on both edges, retain
    # that row as evidence and carry the period into its following rows.
    periods = {
        r: cells[r][0].strip()
        for r in plan.quality.body
        if len(cells[r]) >= 3
        and cells[r][0].strip() == cells[r][-1].strip()
        and re.fullmatch(r"(?:19|20)\d{2}", cells[r][0].strip())
    }
    if len(set(periods.values())) < 2 or any(
        re.fullmatch(r"(?:19|20)\d{2}", label) for path in paths for label in path
    ):
        periods.clear()
    section_row = None
    parent_row = None
    for review in info["row_quality"]:
        r = review["row"]
        row = cells[r]
        held = review["status"] == "withheld"
        excluded = set(review["excluded_columns"])
        if (
            not held
            and len(row) >= 4
            and not any(row[1:-1])
            and all(any(ch.isalpha() for ch in v) for v in (row[0], row[-1]))
        ):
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
        for c in plan.dimensions:
            if c >= len(row):
                continue
            origin = r if row[c].strip() else plan.inherited.get((r, c), r)
            display[c] = cells[origin][c]
            if display[c].strip():
                entities[c] = (origin, display[c])
        line = " | ".join(
            f"{labels[c]}: {v}" if labels[c] else v
            for c, v in enumerate(display)
            if c not in info["spacer_columns"] and (held or c not in excluded)
        )
        prefix = [str(period["year"])] if period and r not in periods else []
        ancestors = plan.ancestors.get(r, [])
        for ancestor in ancestors:
            prefix.append(" / ".join(cells[ancestor][c] for c in info["hierarchy"]["label_columns"]))
        if parent_row is not None and parent_row != section_row:
            prefix.append(" / ".join(v for v in cells[parent_row] if v.strip()))
        if section_row is not None and section_row != r:
            prefix.append(" / ".join(v for v in cells[section_row] if v.strip()))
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
        for c, value in enumerate(row):
            if not value.strip() or c in excluded:
                continue
            fields = _cell_context(paths[c], entities, c, value)
            number = literal_number(value)
            if r in code_rows and c in {0,end_col}:
                fields["identifier"] = True
            elif number is not None and c not in plan.dimensions and c not in year_columns:
                fields.update(attributes[c], numeric_value=str(number))
                if any(label.strip() in {"%", "٪"} for _, label in entities.values()):
                    fields["unit"] = "%"
                if "unit_label" in info and "unit" not in fields:
                    fields["unit"] = info["unit_label"]
                if "reference_year" in info and not period:
                    fields.setdefault("year", info["reference_year"])
                if (r, c) in plan.quality.validated:
                    fields["arithmetic_status"] = plan.quality.validated[r, c]
                for col, (_, label) in entities.items():
                    if normalized[col][0] in {"age group", "age groups", "فئات السن", "فئات السن age group"}:
                        fields["age_group"] = label
                        break
                if section_row is not None:
                    fields["section_row"] = section_row
                    if parent_row is not None and parent_row != section_row:
                        fields["parent_section_row"] = parent_row
            out._attach(
                pid,
                "table_facts",
                {
                    "id": f"{pid}:c{c}",
                    "table_id": table_id,
                    "row": r,
                    "column": c,
                    "column_path": paths[c],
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


def _text_children(out: PreIngestionDocument, generate: Callable[[str], str] | None) -> None:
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
            relations, rejected = extract_relations(group, generate)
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
    return len(lines) >= 25 and sum(len(line) <= 3 for line in lines) >= 0.4 * len(lines)


def _page(out: PreIngestionDocument, page: Page, plans: list[_TablePlan]) -> None:
    doc = out._source
    n = page.page_idx + 1
    prefix = f"doc:{doc.document_id}/tier:{doc.tier}/" if doc.document_id else ""
    book = search_key(out.document.get("title", ""))
    section = [label for label in page.outline if search_key(label) != book]
    blocks = page.blocks or [Block(n, f"page:{n}", None, page.text)]
    positions = Counter(map(_position, blocks))
    figure_labels = len(page.images) >= 3 and sum(map(_small_label, page.tables)) >= 3
    for i, block in enumerate(blocks, 1):
        if block.role in {"header", "footer", "page_number"}:
            continue
        if block.role in {"doc_title", "paragraph_title"} and block.text.strip():
            if block.role == "doc_title" and not out.document.get("title"):
                out.document["title"] = block.text.strip()
                book = search_key(block.text)
            section = [label for label in page.outline if search_key(label) != book]
            # Keep the book title on the document and the original source block.
            if book and search_key(block.text) == book:
                continue
            if not section or section[-1] != block.text.strip():
                section.append(block.text.strip())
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
                        and len(b.text) < 60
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
                left = _table_caption_start(blocks, left)
                leading = [b for b in blocks[left : i - 1] if b.role not in {"header", "footer", "page_number"}]
                captions = [
                    b.text.strip() for b in leading if b.text.strip() and b.locator != source.get("unit_locator")
                ]
                if captions:
                    source["caption_text"] = captions
            source["context_locators"] = [b.locator for b in leading + blocks[i:right]]
        if isinstance(block, Table):
            unit_lines = [b.text for b in leading if b.role == "unit"] + source.get("unit_text", [])
            from_ocr = page.status == "ocr_extracted"
            if page.processing.get("route") == "mixed":
                from_ocr = ":grid:" in block.locator or ":vision-table:" in block.locator
            plans.append(_table(out, source, block, from_ocr, figure_labels, unit_lines))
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
            for spans in passages(block.text, out.document["languages"], out.document["max_passage_chars"]):
                start, end = spans[0][0], spans[-1][1]
                out._passage(source, block.text[start:end], start=start, end=end)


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
                    or len(names) != 2
                    or displayed[0][1:-1] != labels
                    or len(entries) != len(observations)
                    or len(entries) != 2 * (len(displayed) - 1)
                    or len({row[0] for row in displayed[1:] if row}) != len(displayed) - 1
                    or any(
                        len(row) != 4 or row[1:-1] != [entries.get((row[0], name)) for name in names]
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
            if s.get("kind") == "pie" and abs(s.get("printed_sum", 0) - 100) > 0.51:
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
    max_chunk_tokens: int = 256,
    build_graph: bool = True,
) -> PreIngestionDocument:
    from . import __version__

    if not languages or set(languages) - {"ar", "en"}:
        raise ValueError("Choose ar, en or both for sentence splitting")
    if max_passage_chars < 1:
        raise ValueError("max_passage_chars must be positive")
    if type(max_chunk_tokens) is not int or max_chunk_tokens < 1:
        raise ValueError("max_chunk_tokens must be a positive integer")
    pages = [{"page": p.page_idx + 1, "status": p.status, "processing": p.processing} for p in doc.pages]
    total = doc.total_pages or len(pages)
    out = PreIngestionDocument(
        {
            "id": doc.document_id or _key([p.to_dict() for p in doc.pages]),
            **({"title": doc.source_title} if doc.source_title else {}),
            "file_suffix": doc.file_suffix,
            "tier": doc.tier,
            "parse_mode": doc.parse_mode,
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
    report.update(rejected_triples=0, triple_review_passages=[])
    unresolved = []
    plans: list[_TablePlan] = []
    for page in doc.pages:
        start, plans_before = len(out.passages), len(plans)
        _page(out, page, plans)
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
    report["quarantined_text_copies"] = quarantine_copies(out.tables, out.passages)
    if extract_sentences:
        _text_children(out, generate)
    other, out.passages = out.passages, []
    cursor = 0
    for plan in plans:
        out.passages.extend(other[cursor:plan.position])
        _emit_table(out, plan, extract_table_facts)
        cursor = plan.position
    out.passages.extend(other[cursor:])
    _verify_figures(out)
    if extract_table_facts:
        enrich_facts(out.passages, out.table_facts, out.tables)
    for passage in out.retrieval_passages():
        passage["normalized_text"] = normalize_for_search(passage["text"])
    build_chunks(out, _key)
    prepare_search_text(out)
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
        reviews = {r["locator"]: r for r in doc.vision_reviews}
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
    review = unresolved or flagged or charts or report["rejected_triples"] or orphans or not out.passages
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
    return out
