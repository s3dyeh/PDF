"""Structured pages and portable Markdown, JSON, CSV and image exports."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from base64 import b64encode
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from html import escape
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Protocol

import pymupdf

from . import defaults, usage
from .arabic_copy import repair_arabic_pdf
from .book import ParallelText, TableGroup, book_html, layout_items, normalize_for_search, table_groups
from .digits import number_text
from .extract import MAX_RENDERED_PAGE_BYTES, MAX_RENDERED_PAGE_EDGE, render_pdf_pages
from .layout import Region
from .pipeline import PDF_PARSE_TIMEOUT_SECONDS, extract_pdf_document
from .resources import YEAR_PATTERN, catalog, message, ui
from .rtl import bidi_html
from .runtime import use_pdf_runtime

# Extraction tolerances and evidence requirements.
_MIN_DISPLAY_TABLE_ROWS = 2
_YEAR_AFTER_TITLE_LINE_INDEX = 2


_ANNOTATION_BORDER = 0.8
_DEFAULT_ANNOTATION_COLOR = (0.07, 0.36, 0.7)
_ANNOTATION_COLORS = {
    "image": (0.83, 0.29, 0.09),
    "table": (0.0, 0.43, 0.28),
    "equation": (0.45, 0.15, 0.66),
}
_MIN_NORMALIZATION_EDGE = 0.001
_COORDINATE_PRECISION = 6
_MIN_FIGURE_OVERLAP = 0.65
_FULL_FIGURE_COVERAGE = 0.85

if TYPE_CHECKING:
    from .pre_ingestion import PreIngestionDocument
    from .vllm import VLLM

__all__ = [
    "MAX_RENDERED_PAGE_BYTES",
    "PDF_PARSE_TIMEOUT_SECONDS",
    "Block",
    "QRCode",
    "Table",
    "Image",
    "Page",
    "ParseResult",
    "extract_pdf_document",
    "render_pdf_pages",
    "repair_arabic_pdf",
    "use_pdf_runtime",
]


@dataclass(frozen=True)
class TextRun:
    """A logical run of text. Links resolve only to other parts of this book."""

    text: str
    bold: bool = False
    italic: bool = False
    target: str = ""

    def html(self, *, epub: bool = False) -> str:

        value = bidi_html(self.text).replace("\n", "<br/>")
        if self.bold:
            value = "<strong>" + value + "</strong>"
        if self.italic:
            value = "<em>" + value + "</em>"
        if re.fullmatch(r"p[1-9][0-9]*(?:-[a-f0-9]{16})?", self.target):
            page, sep, _ = self.target.partition("-")
            url = (page + ".xhtml" if epub else "") + ("#" + self.target if sep or not epub else "")
            value = f'<a href="{url}">{value}</a>'
        return value


@dataclass(frozen=True)
class Block:
    """A page item in display coordinates, measured in PDF points from the top left."""

    page_number: int
    locator: str
    bbox: tuple[float, float, float, float] | None
    text: str
    kind: ClassVar[str] = "text"
    role: str = field(default="", kw_only=True)
    runs: tuple[TextRun, ...] = field(default=(), kw_only=True)
    anchors: tuple[str, ...] = field(default=(), kw_only=True)
    original_text: str | None = field(default=None, kw_only=True)

    @property
    def repaired_text(self) -> str:
        return self.text

    @property
    def normalized_text(self) -> str:
        return normalize_for_search(self.text)

    def inline_html(self, *, epub: bool = False) -> str:

        anchors = "".join(
            f'<span id="{a}"></span>' for a in self.anchors if re.fullmatch(r"p[1-9][0-9]*-[a-f0-9]{16}", a)
        )
        return anchors + "".join(r.html(epub=epub) for r in self.runs or (TextRun(self.text),))

    def markdown(self) -> str:
        return number_text(self.text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            **({"original_text": self.original_text} if self.original_text is not None else {}),
            **({"runs": [asdict(r) for r in self.runs]} if self.runs else {}),
            **({"anchors": list(self.anchors)} if self.anchors else {}),
            "role": self.role or self.kind,
            "locator": self.locator,
            "page": self.page_number,
            "bbox": self.bbox,
            "text": self.text,
        }


@dataclass(frozen=True)
class QRCode(Block):
    """A decoded QR value. Binary payloads are represented losslessly as Base64."""

    kind: ClassVar[str] = "qr_code"
    encoding: str = field(default="text", kw_only=True)

    @property
    def value(self) -> str:
        return self.text

    def payload(self) -> dict[str, str]:
        data = {"value": self.value, "encoding": self.encoding}
        if self.original_text is not None:
            data["original_text"] = self.original_text
        return data

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), **self.payload()}

    @staticmethod
    def literal(value: str) -> str:
        # A payload is untrusted data, never executable Markdown or a remote image.
        if any(not ch.isprintable() for ch in value):
            value = json.dumps(value, ensure_ascii=False)
        fence = "`" * (1 + max((len(m) for m in re.findall(r"`+", value)), default=0))
        pad = " " if value.startswith(("`", " ")) or value.endswith(("`", " ")) else ""
        return f"{fence}{pad}{value}{pad}{fence}"

    def markdown(self) -> str:
        label = ui("ui.qr_code")
        if self.encoding != "text":
            label += f" ({self.encoding})"
        return f"**{label}** · {self.literal(self.value)}"


def _md_grid(rows: list[list[str]]) -> str:
    width = max(map(len, rows))

    def row(values: list[str]) -> str:
        fields = [
            escape(number_text(str(s)), quote=False).replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>") for s in values
        ]
        return "| " + " | ".join(fields + [""] * (width - len(fields))) + " |"

    return "\n".join([row(rows[0]), row(["---"] * width), *(row(r) for r in rows[1:])])


@dataclass(frozen=True)
class Table(Block):
    cells: list[list[str]]
    header_row_count: int
    column_header_paths: list[list[str]]
    filename: str
    kind: ClassVar[str] = "table"
    preview: bytes = field(default=b"", repr=False, compare=False)
    cell_styles: dict[str, str] = field(default_factory=dict, kw_only=True)
    cell_spans: list[list[int]] = field(default_factory=list, kw_only=True)
    value_boxes: dict[str, list[float]] = field(default_factory=dict, kw_only=True)
    number_notes: dict[str, str] = field(default_factory=dict, kw_only=True)
    requires_review: bool = field(default=False, kw_only=True)
    column_header_source: str | None = field(default=None, kw_only=True)
    column_edges: list[float] = field(default_factory=list, kw_only=True)
    ocr_unverified_cells: list[list[int]] = field(default_factory=list, kw_only=True)
    ocr_cross_checks: list[dict[str, Any]] = field(default_factory=list, kw_only=True)
    ocr_candidates: dict[str, dict[str, Any]] = field(default_factory=dict, kw_only=True)
    ocr_glyph_cells: list[list[int]] = field(default_factory=list, kw_only=True)

    @property
    def preview_path(self) -> str:
        return "images/" + Path(self.filename).stem + ".png"

    def _empty_display_columns(self) -> set[int]:
        """Hide unused fields of generated panels without changing source cell coordinates."""
        if self.cell_spans or self.header_row_count != 1 or len(self.cells) < _MIN_DISPLAY_TABLE_ROWS:
            return set()
        populated = {c for row in self.cells[1:] for c, value in enumerate(row) if value.strip()}
        return set(range(len(self.cells[0]))) - populated if populated else set()

    def html(self) -> str:
        hidden = self._empty_display_columns()
        spans = {(r, c): (h, w) for r, c, h, w in self.cell_spans}
        covered = set()
        rows = []
        for i, row in enumerate(self.cells):
            cells = []
            for j, text in enumerate(row):
                if j in hidden or (i, j) in covered:
                    continue
                height, width = spans.get((i, j), (1, 1))
                attrs = f' rowspan="{height}"' if height > 1 else ""
                if width > 1:
                    attrs += f' colspan="{width}"'
                if attrs:
                    covered.update((r, c) for r in range(i, i + height) for c in range(j, j + width))
                style = self.cell_styles.get(f"{i},{j}", "")
                value = bidi_html(text).replace("\n", "<br>")
                if "b" in style:
                    value = "<strong>" + value + "</strong>"
                if "i" in style:
                    value = "<em>" + value + "</em>"
                cells.append(f"<td{attrs}>" + value + "</td>")
            rows.append("<tr>" + "".join(cells) + "</tr>")
        return "<table><tbody>" + "".join(rows) + "</tbody></table>"

    def markdown(self) -> str:
        if not self.cells:
            return number_text(self.text)
        expanded, _ = self.expanded_cells()
        width = max(map(len, self.cells))
        headers = expanded[: self.header_row_count]
        labels = [
            "\n".join(self.column_header_paths[col])
            if col < len(self.column_header_paths) and self.column_header_paths[col]
            else "\n".join(dict.fromkeys(r[col] for r in headers if col < len(r) and r[col]))
            for col in range(width)
        ]
        rows = [labels, *expanded[self.header_row_count :]]
        if hidden := self._empty_display_columns():
            rows = [[value for c, value in enumerate(row) if c not in hidden] for row in rows]
        return _md_grid(rows)

    def expanded_cells(self) -> tuple[list[list[str]],dict[str,list[list[int]]]]:
        from .table_sections import expand_table_cells

        return expand_table_cells(self.cells,self.cell_spans,self.header_row_count)

    def segments(self) -> list[dict[str, Any]]:
        from .table_sections import table_segments

        return table_segments(self.cells,self.header_row_count,self.cell_spans,self.column_header_paths)

    def to_dict(self) -> dict[str, Any]:
        segments = self.segments()
        expanded, origins = self.expanded_cells()
        return {
            **super().to_dict(),
            "cells": self.cells,
            "headerRowCount": self.header_row_count,
            "columnHeaderPaths": self.column_header_paths,
            **({"columnHeaderSource": self.column_header_source} if self.column_header_source else {}),
            **({"columnEdges": self.column_edges} if self.column_edges else {}),
            **({"ocrUnverifiedCells": self.ocr_unverified_cells} if self.ocr_unverified_cells else {}),
            **({"ocrCrossChecks": self.ocr_cross_checks} if self.ocr_cross_checks else {}),
            **({"ocrCandidates": self.ocr_candidates} if self.ocr_candidates else {}),
            **({"ocrGlyphCells": self.ocr_glyph_cells} if self.ocr_glyph_cells else {}),
            "cellSpans": self.cell_spans,
            **({"expandedCells":expanded,"expandedCellOrigins":origins} if origins else {}),
            **({"tableSegments": segments} if segments else {}),
            **({"valueBoxes": self.value_boxes} if self.value_boxes else {}),
            **({"numberNotes": self.number_notes} if self.number_notes else {}),
            **({"cellStyles": self.cell_styles} if self.cell_styles else {}),
            "requires_review": self.requires_review,
            "path": "tables/" + self.filename,
        }


@dataclass(frozen=True)
class Image(Block):
    filename: str
    width: int
    height: int
    data: bytes = field(repr=False)
    kind: ClassVar[str] = "image"
    visual_rows: list[list[str]] = field(default_factory=list, kw_only=True)
    source_tables: list[str] = field(default_factory=list, kw_only=True)
    chart_data: dict = field(default_factory=dict, kw_only=True)
    visual_facts: list[dict] = field(default_factory=list, kw_only=True)

    @property
    def requires_review(self) -> bool:
        if self.role == "source_page":
            return True
        if self.role == "map":
            return self.chart_data.get("method") != "legend_and_table"
        if self.role != "chart":
            return False
        if (self.chart_data.get("method") == "axis_only"
                and self.chart_data.get("verified_ticks") and not self.chart_data.get("series")):
            return False
        return not self.chart_data.get("series") or any(s.get("requires_review") for s in self.chart_data["series"])

    @property
    def estimated_rows(self) -> list[list[str]]:
        lines = [s for s in self.chart_data.get("series", []) if s.get("estimates")]
        if not lines:
            return []
        return [
            [
                f'{catalog("ar")["evidence.category_bilingual"]}' if self.chart_data["kind"] == "pie" else f'{catalog("ar")["evidence.year_bilingual"]}',
                *[s["label"] + f' ({catalog("ar")["evidence.estimate_bilingual"]})' for s in lines],
            ],
            *[
                [label, *[str(s["estimates"][i]) for s in lines]]
                for i, label in enumerate(self.chart_data["categories"])
            ],
        ]

    def markdown(self) -> str:
        return f"![Page {self.page_number} image](images/{self.filename})"

    def to_dict(self) -> dict[str, Any]:
        data = {**super().to_dict(), "width": self.width, "height": self.height, "path": "images/" + self.filename}
        if self.role in {"chart", "map"}:
            data.update(
                chart_data=self.chart_data,
                visual_rows=self.visual_rows,
                source_tables=self.source_tables,
                requires_review=self.requires_review,
            )
        if self.visual_facts:
            data.update(visual_facts=self.visual_facts, visual_rows=self.visual_rows)
        if self.role == "source_page":
            data["requires_review"] = True
        return data


@dataclass(frozen=True)
class Formula(Block):
    filename: str = ""
    data: bytes = field(default=b"", repr=False)
    kind: ClassVar[str] = "equation"

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "path": "images/" + self.filename if self.data else None}

    def markdown(self) -> str:
        if self.text:
            return "$$\n" + number_text(self.text) + "\n$$"
        return f"![Equation](images/{self.filename})" if self.data else ""


@dataclass(frozen=True)
class Page:
    page_idx: int
    text: str
    status: str
    blocks: list[Block] = field(default_factory=list)
    width: float = 0
    height: float = 0
    printed_page: int | None = None
    outline: tuple[str, ...] = ()
    processing: dict[str, Any] = field(default_factory=dict, kw_only=True)

    @property
    def qr_codes(self) -> list[QRCode]:
        return [b for b in self.blocks if isinstance(b, QRCode)]

    @property
    def tables(self) -> list[Table]:
        return [b for b in self.blocks if isinstance(b, Table)]

    @property
    def images(self) -> list[Image]:
        return [b for b in self.blocks if isinstance(b, Image)]

    def markdown(
        self,
        *,
        page_breaks: bool = True,
        add_markers: bool = False,
        asset_base_url: str = "",
        joined: dict[str, str] | None = None,
        assets: dict[str, str] | None = None,
    ) -> str:
        number = self.page_idx + 1
        parts = [] if self.blocks or not self.text else [number_text(self.text)]
        if page_breaks:
            printed = (
                f" · {ui('ui.printed_page')} {self.printed_page}" if self.printed_page and self.printed_page != number else ""
            )
            parts.insert(0, f"## {ui('ui.page_start')} {number}{printed}")
        if add_markers:
            parts.insert(0, f"<!-- page {number} -->")
        if self.processing.get("visual_page_review", {}).get("required"):
            parts.append(f'> {ui("ui.visual_page_requires_review")}.')
        if self.processing.get("overlay_review") == "pending":
            parts.append(f'> {ui("ui.overlay_text_requires_review")}.')
        nuqta = self.processing.get("nuqta_primary", {})
        if nuqta.get("status") == "needs_review" and not self.text.strip():
            reason = nuqta.get("reading_status", "incomplete")
            parts.append(f'> {ui("ui.nuqta_reading_failed")} ({reason}).')
        for block in layout_items(self, include_margins=add_markers):
            if isinstance(block, ParallelText):
                parts.append(block.markdown())
            elif joined and block.locator in joined:
                if joined[block.locator]:
                    parts.append(joined[block.locator])
            elif isinstance(block, Image) or (isinstance(block, Formula) and not block.text and block.data):
                chart = block.role in {"chart", "map"} and isinstance(block, Image)
                label = ui("ui.chart") if chart else (ui("ui.image") if isinstance(block, Image) else ui("ui.formula"))
                if block.role == "map":
                    label = ui("ui.map")
                if block.role == "infographic":
                    label = ui("ui.infographic")
                if block.role == "source_page":
                    label = ui("ui.source_page_review")
                if chart:
                    lines = number_text(block.text).strip().splitlines()
                    title = escape(block.chart_data.get("title") or (lines[0] if lines else label), quote=False)
                    if len(lines) > _YEAR_AFTER_TITLE_LINE_INDEX and re.fullmatch(YEAR_PATTERN, lines[_YEAR_AFTER_TITLE_LINE_INDEX].strip()):
                        title += " · " + lines[_YEAR_AFTER_TITLE_LINE_INDEX].strip()
                    parts.append("### " + title)
                alt = f"{label} · {ui('ui.page')} {number}"
                if assets is not None and block.data:
                    ref = f"figure-{len(assets) + 1}"
                    mime = "jpeg" if block.data.startswith(b"\xff\xd8") else "png"
                    assets[ref] = f"data:image/{mime};base64," + b64encode(block.data).decode("ascii")
                    parts.append(f"![{alt}][{ref}]")
                elif asset_base_url:
                    parts.append(f"![{alt}]({_source('images/' + block.filename, asset_base_url)})")
                elif isinstance(block, Image) and block.text.strip() and not block.visual_rows:
                    # Preserve text that would otherwise only be readable in the image.
                    text = number_text(block.text).strip()
                    if chart and not block.chart_data.get("title"):
                        text = "\n".join(lines[1:]).strip()
                    if text:
                        parts.append(escape(text, quote=False))
                elif block.role == "source_page":
                    parts.append(f"> {label}")
                if chart:
                    if block.requires_review:
                        parts.append(f'> {ui("ui.check_the_chart_values_against_the")}.')
                if isinstance(block, Image) and block.visual_rows:
                    parts.append(_md_grid(block.visual_rows))
                if chart:
                    if block.estimated_rows:
                        parts.append(f'**{ui("ui.estimates_from_the_chart_may_differ")}**')
                        parts.append(_md_grid(block.estimated_rows))
            elif block.role in {"doc_title", "paragraph_title"}:
                parts.append(("# " if block.role == "doc_title" else "### ") + number_text(block.text))
            elif block.role == "caption":
                parts.append("**" + escape(number_text(block.text), quote=False).replace("\n", "<br>") + "**")
            else:
                if isinstance(block, Table) and block.requires_review and ":visual-panel:" in block.locator:
                    parts.append(f'> {ui("ui.vision_extracted_table_awaiting_review")}.')
                parts.append(block.markdown())
        if page_breaks:
            parts.append(f"**{ui('ui.page_end')} {number}**")
        if add_markers:
            parts.append(f"<!-- end page {number} -->")
        return "\n\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page": self.page_idx + 1,
            "page_idx": self.page_idx,
            "width": self.width,
            "height": self.height,
            "printed_page": self.printed_page,
            "outline": list(self.outline),
            "processing": self.processing,
            "status": self.status,
            "text": self.text,
            "blocks": [b.to_dict() for b in self.blocks],
        }


class DataWriter(Protocol):
    def write(self, path: str, data: bytes) -> None: ...


@dataclass(frozen=True)
class ParseResult:
    pages: list[Page]
    total_pages: int = 0
    tier: str = defaults.DEFAULT_TIER
    parse_mode: str = "auto"
    file_suffix: str = "pdf"
    document_id: str = ""
    page_sources: tuple[tuple[int, float, float], ...] = ()
    vision_reviews: tuple[dict[str, Any], ...] = ()
    source_title: str = ""
    usage: dict[str, Any] = field(default_factory=dict, compare=False, kw_only=True)
    file_name: str | None = field(default=None, kw_only=True)
    file_size_bytes: int | None = field(default=None, kw_only=True)
    source_properties: dict[str, str] = field(default_factory=dict, kw_only=True)
    document_profile: dict[str, Any] = field(default_factory=dict, compare=False, kw_only=True)

    @property
    def exported_usage(self) -> dict[str, Any]:
        """Keep volatile wall-clock timing out of reproducible evidence and archives."""
        return {key: value for key, value in self.usage.items() if key != "elapsed_ms"}

    @classmethod
    def load(cls, directory: str | Path) -> ParseResult:
        """Re-open a local export, keeping figure bytes and the original page locators."""
        root = Path(directory).resolve()

        def read(path: str) -> bytes:
            file = (root / path).resolve()
            if not file.is_relative_to(root):
                raise ValueError(message("error.asset_outside_the_export"))
            return file.read_bytes()

        data = json.loads(read("structured_content.json"))
        return cls._restore(data, json.loads(read("blocks.json")), read, lambda name: (root / name).is_file())

    @classmethod
    def from_json(cls, payload: str | bytes, assets: dict[str, bytes] | None = None) -> ParseResult:
        """Load a serialized intermediate result with its image assets."""
        return cls.from_dict(json.loads(payload), assets)

    @classmethod
    def from_dict(cls, data: dict[str, Any], assets: dict[str, bytes] | None = None) -> ParseResult:
        """Restore the intermediate form and explicitly supplied relative image assets."""
        records = data.get("extensions", {}).get("s3dyeh", {}).get("blocks")
        if not isinstance(records, list):
            raise ValueError(message("error.missing_source_blocks_in_intermediate_data"))
        media = assets or {}

        def read(name: str) -> bytes:
            if name not in media:
                raise ValueError(message("error.missing_image_asset") + name)
            return media[name]

        return cls._restore(data, records, read, media.__contains__)

    @classmethod
    def from_zip(cls, payload: bytes) -> ParseResult:
        from io import BytesIO
        from zipfile import ZipFile

        with ZipFile(BytesIO(payload)) as z:
            if len(z.filelist) > defaults.MAX_ARCHIVE_ENTRIES or sum(i.file_size for i in z.filelist) > defaults.MAX_ARCHIVE_BYTES:
                raise ValueError(message("error.export_too_large"))
            return cls._restore(
                json.loads(z.read("structured_content.json")),
                json.loads(z.read("blocks.json")),
                z.read,
                z.NameToInfo.__contains__,
            )

    @classmethod
    def _restore(cls, data: dict[str, Any], records: list[dict[str, Any]], read: Any, exists: Any) -> ParseResult:
        ext = data["extensions"]["s3dyeh"]
        sizes = {p["page_idx"] + 1: p for p in data["extensions"]["docvortex_layout"]["pages"]}
        groups: dict[int, list[Block]] = {n: [] for n in sizes}
        for b in records:
            n = b["page"]
            kind = b["kind"]
            info = dict(
                page_number=n,
                locator=b["locator"],
                bbox=tuple(b["bbox"]) if b["bbox"] else None,
                text=b["text"],
                original_text=b.get("original_text"),
                runs=tuple(TextRun(**run) for run in b.get("runs", [])),
                anchors=tuple(b.get("anchors", [])),
                role=b["role"] if b["role"] != kind else "",
            )
            path = b.get("path") or ""
            filename = Path(path).name
            if path and path != ("tables/" if kind == "table" else "images/") + filename:
                raise ValueError(message("error.invalid_asset_path"))
            if kind == "table":
                preview = "images/" + Path(filename).stem + ".png"
                block = Table(
                    **info,
                    cells=b["cells"],
                    header_row_count=b["headerRowCount"],
                    column_header_paths=b["columnHeaderPaths"],
                    column_header_source=b.get("columnHeaderSource"),
                    column_edges=b.get("columnEdges", []),
                    ocr_unverified_cells=b.get("ocrUnverifiedCells", []),
                    ocr_cross_checks=b.get("ocrCrossChecks", []),
                    ocr_candidates=b.get("ocrCandidates", {}),
                    ocr_glyph_cells=b.get("ocrGlyphCells", []),
                    cell_spans=b["cellSpans"],
                    value_boxes=b.get("valueBoxes", {}),
                    number_notes=b.get("numberNotes", {}),
                    cell_styles=b.get("cellStyles", {}),
                    requires_review=b.get("requires_review", False),
                    filename=filename,
                    preview=read(preview) if exists(preview) else b"",
                )
            elif kind == "image":
                block = Image(
                    **info,
                    filename=filename,
                    width=b["width"],
                    height=b["height"],
                    data=read(path),
                    visual_rows=b.get("visual_rows", []),
                    source_tables=b.get("source_tables", []),
                    chart_data=b.get("chart_data", {}),
                    visual_facts=b.get("visual_facts", []),
                )
            elif kind == QRCode.kind:
                block = QRCode(**info, encoding=b.get("encoding", "text"))
            elif kind == "equation":
                block = Formula(**info, filename=filename, data=read(path) if path else b"")
            else:
                block = Block(**info)
            groups[n].append(block)
        pages = []
        for row in ext["coverage"]:
            n = row["page"]
            blocks = groups[n]
            if row["locators"] != [b.locator for b in blocks]:
                raise ValueError(message("error.mismatched_page_locators"))
            pages.append(
                Page(
                    n - 1,
                    "\n\n".join(b.text for b in blocks if b.text),
                    row["status"],
                    blocks,
                    row.get("width", sizes[n]["width_pt"]),
                    row.get("height", sizes[n]["height_pt"]),
                    row.get("printed_page"),
                    tuple(row.get("outline", [])),
                    processing=row.get("processing", {}),
                )
            )
        return cls(
            pages,
            ext.get("total_pages", len(pages) if data["is_full_document"] else 0),
            ext["tier"],
            ext["parse_mode"],
            data["metadata"].get("file_suffix", "pdf"),
            ext.get("document_id", ""),
            tuple(tuple(v) for v in ext.get("page_sources", [])),
            tuple(ext.get("vision_reviews", [])),
            ext.get("source_title", ""),
            usage=usage.restore_report(ext.get("usage", {})),
            file_name=data["metadata"].get("file_name"),
            file_size_bytes=data["metadata"].get("file_size_bytes"),
            source_properties=data["metadata"].get("source_properties", {}),
            document_profile={key: data["metadata"][key] for key in ("publication", "contents") if key in data["metadata"]},
        )

    def metadata(self) -> dict[str, Any]:
        """Describe the original file, the parsed selection and its source locators."""
        from .metadata import document_metadata

        return document_metadata(self)

    def metadata_markdown(self) -> str:
        """Render the document's metadata and links to its standard export files."""
        from .metadata import metadata_markdown

        return metadata_markdown(self.metadata())

    @property
    def qr_codes(self) -> list[QRCode]:
        return [code for page in self.pages for code in page.qr_codes]

    @property
    def formulas(self) -> list[Formula]:
        return [b for page in self.pages for b in page.blocks if isinstance(b, Formula)]

    @property
    def charts(self) -> list[Image]:
        return [b for b in self.images if b.role == "chart"]

    def render(self, target: str, **options: Any) -> Any:
        """Render a saved or in-memory result without repeating recognition."""
        from .render import render

        return render(self, target, **options)

    def pre_ingest(
        self,
        *,
        languages: tuple[str, ...] | list[str] = ("ar", "en"),
        max_passage_chars: int = defaults.PASSAGE_CHARACTERS,
        max_chunk_tokens: int = defaults.EVIDENCE_TOKENS,
        extract_passages: bool = True,
        extract_sentences: bool = True,
        extract_table_facts: bool = True,
        extract_triples: bool | None = None,
        vllm: VLLM | None = None,
        source: str | Path | None = None,
        review_tables: bool = False,
        generate: Callable[[str], str] | None = None,
        table_resolver: Callable[[str], str] | None = None,
        max_table_reviews: int = 8,
        build_index: bool = True,
        build_graph: bool = True,
    ) -> PreIngestionDocument:
        """Build evidence. Optional table_resolver selects source-backed layout options only."""
        from .pre_ingestion import prepare

        if not extract_passages:
            raise ValueError(message("error.source_passages_are_required_for_pre"))
        if type(max_table_reviews) is not int or max_table_reviews < 0:
            raise ValueError("max_table_reviews must be a nonnegative integer")
        if vllm is not None:
            if generate is not None or table_resolver is not None:
                raise ValueError("Use vllm or individual task callbacks")
            generate = vllm.generate
            if review_tables and extract_table_facts and max_table_reviews > 0:
                if source is None:
                    raise ValueError("Visual table review requires the original source path")
                table_resolver = vllm.table_resolver(self, source)
        elif review_tables:
            raise ValueError("review_tables requires vllm")
        if extract_triples is None:
            extract_triples = generate is not None
        if extract_triples and (not extract_sentences or not callable(generate)):
            raise ValueError(message("error.triple_extraction_requires_sentences_and_a"))
        return prepare(
            self,
            languages,
            max_passage_chars,
            extract_sentences,
            extract_table_facts,
            generate if extract_triples else None,
            build_index,
            max_chunk_tokens,
            build_graph,
            table_resolver=table_resolver,
            max_table_reviews=max_table_reviews,
        )

    def window(
        self,
        *,
        page: int | None = None,
        locator: str = "",
        query: str = "",
        context: int = 0,
        offset: int = 0,
        limit: int = defaults.READ_CHARACTERS,
    ) -> dict[str, Any]:
        from .access import window

        return window(self, page, locator, query, context, offset, limit)

    def verify_source(self, source: str | Path) -> None:
        """Check the local input against the digest captured at parse time."""
        with Path(source).open("rb") as stream:
            if self.document_id and hashlib.file_digest(stream, "sha256").hexdigest() != self.document_id:
                raise ValueError(message("error.source_differs_from_the_parsed_file"))

    def crop(
        self, source: str | Path, locator: str, *, dpi: int = defaults.CROP_DPI,
        cell: tuple[int, int] | None = None,
    ) -> bytes:
        """Render source geometry, optionally for a zero-based numeric table cell."""
        from .access import crop

        return crop(self, Path(source), locator, dpi, cell=cell)

    def content_list(self) -> list[list[dict[str, Any]]]:
        """Group source blocks by page without collapsing caption or footnote positions."""
        return [[block.to_dict() for block in page.blocks] for page in self.pages]

    def annotate_pdf(self, source: str | Path, destination: str | Path) -> Path:
        """Write a separate visual audit of the selected physical pages, including blanks."""
        target = Path(destination)
        if target.exists():
            raise FileExistsError(target)
        with pymupdf.open(source) as src, pymupdf.open() as out:
            if not src.is_pdf or src.needs_pass or self.total_pages != len(src):
                raise ValueError(message("error.expected_the_original_readable_pdf"))
            for data in self.pages:
                if not 0 <= data.page_idx < len(src):
                    raise ValueError(message("error.invalid_physical_page"))
                out.insert_pdf(
                    src,
                    from_page=data.page_idx,
                    to_page=data.page_idx,
                    links=False,
                    annots=False,
                    widgets=False,
                    final=int(data is self.pages[-1]),
                )
                page = out[-1]
                for index, b in enumerate(data.blocks, 1):
                    if not b.bbox:
                        continue
                    visible = pymupdf.Rect(b.bbox) & page.rect
                    if visible.is_empty:
                        continue
                    bounds = visible * page.derotation_matrix
                    color = _ANNOTATION_COLORS.get(b.kind, _DEFAULT_ANNOTATION_COLOR)
                    note = page.add_rect_annot(bounds)
                    note.set_colors(stroke=color)
                    note.set_border(width=_ANNOTATION_BORDER)
                    note.set_info(title=b.role or b.kind, content=f"{index}  {b.locator}")
                    note.update()
                    pt = pymupdf.Point(visible.x0, max(8, visible.y0 - 1)) * page.derotation_matrix
                    page.insert_text(pt, str(index), fontsize=7, rotate=page.rotation, color=color)
            payload = out.tobytes(deflate=True)
            with target.open("xb") as stream:
                stream.write(payload)
        return target

    @property
    def table_groups(self) -> list[TableGroup]:
        return table_groups(self.pages)

    def search(self, query: str) -> list[Block]:
        needle = normalize_for_search(query)
        return [b for p in self.pages for b in p.blocks if needle and needle in b.normalized_text]

    def read(self, locator: str) -> Block:
        for page in self.pages:
            for block in page.blocks:
                if block.locator == locator:
                    return block
        raise KeyError(locator)

    def html(self) -> str:
        return book_html(self)

    @property
    def tables(self) -> list[Table]:
        return [t for page in self.pages for t in page.tables]

    @property
    def images(self) -> list[Image]:
        return [im for page in self.pages for im in page.images]

    def export_pages(self) -> list[Page]:
        return deepcopy(self.pages)

    def markdown(
        self,
        *,
        add_markers: bool = False,
        asset_base_url: str = "",
        join_tables: bool = False,
        page_breaks: bool | None = None,
        embed_images: bool = False,
    ) -> str:
        """Omit images unless a caller explicitly requests embedding or an asset base URL."""
        if page_breaks is None:
            page_breaks = (
                self.total_pages > 1
                or len(self.pages) > 1
                or (self.file_suffix == "pdf" and any(p.tables or p.images for p in self.pages))
            )
        assets = {} if embed_images and not asset_base_url else None
        joined = {}
        if join_tables:
            for group in self.table_groups:
                joined[group.parts[0].locator] = group.combined().markdown()
                joined.update({t.locator: "" for t in group.parts[1:]})
        separator = "\n\n---\n\n" if page_breaks else "\n\n"
        content = separator.join(
            page.markdown(
                page_breaks=page_breaks,
                add_markers=add_markers,
                asset_base_url=asset_base_url,
                joined=joined,
                assets=assets,
            )
            for page in self.pages
        )
        if assets:
            content += "\n\n" + "\n".join(f"[{ref}]: {url}" for ref, url in assets.items())
        return content

    def _serialize(self, structured: bool, asset_base_url: str = "", *, metadata: dict[str, Any] | None = None) -> dict[str, Any]:

        sizes = []
        pages = []
        for page in self.pages:
            sizes.append(
                {
                    "page_idx": page.page_idx,
                    "width_pt": max(1, int(page.width + 0.5)),
                    "height_pt": max(1, int(page.height + 0.5)),
                }
            )
            blocks = _serialize_page(page, structured, asset_base_url)
            pages.append({"page_idx": page.page_idx, "blocks": blocks})
        data = {
            "metadata": self.metadata() if metadata is None else metadata,
            "extensions": {
                "s3dyeh": {
                    **(
                        {}
                        if structured
                        else {
                            "blocks": [
                                dict(b.to_dict(), bbox=list(b.bbox) if b.bbox else None)
                                for p in self.pages
                                for b in p.blocks
                            ]
                        }
                    ),
                    "tier": self.tier,
                    "document_id": self.document_id,
                    **({"source_title": self.source_title} if self.source_title else {}),
                    "page_sources": [list(v) for v in self.page_sources],
                    "vision_reviews": list(self.vision_reviews),
                    "usage": self.exported_usage,
                    "total_pages": self.total_pages,
                    "parse_mode": self.parse_mode,
                    "coverage": [
                        {
                            "page": p.page_idx + 1,
                            "status": p.status,
                            "width": p.width,
                            "height": p.height,
                            "printed_page": p.printed_page,
                            "outline": list(p.outline),
                            "processing": p.processing,
                            "locators": [b.locator for b in p.blocks],
                        }
                        for p in self.pages
                    ],
                    "table_groups": [
                        {
                            "parts": [t.locator for t in g.parts],
                            "row_sources": [list(row) for row in g.row_sources],
                            "csv_source": _source("tables/" + g.combined().filename, asset_base_url),
                        }
                        for g in self.table_groups
                    ],
                },
                "docvortex_layout": {"version": 1, "pages": sizes},
            },
            "pages": pages,
            "is_full_document": self.total_pages == len(self.pages),
        }
        if not structured:
            data.update({"schema": "docvortex.middle", "schema_version": "2.0"})
        return data

    def to_dict(self) -> dict[str, Any]:
        return self._serialize(False)

    @property
    def middle_json(self) -> dict[str, Any]:
        return self.to_dict()

    def structured_content(self, *, asset_base_url: str = "") -> dict[str, Any]:
        return self._serialize(True, asset_base_url)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def save(self, directory: str | Path | DataWriter, *, join_tables: bool = False) -> Path | None:
        """Write to an empty directory or a writer accepting relative paths and bytes."""
        from .metadata import metadata_markdown

        root = None
        if isinstance(directory, (str, Path)):
            root = Path(directory)
            root.mkdir(parents=True, exist_ok=True)
            if any(root.iterdir()):
                raise FileExistsError(message("error.choose_an_empty_export_directory_path", path=root))

            def write(path: str, data: bytes) -> None:
                target = root / path
                target.parent.mkdir(exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(data)
        else:
            write = directory.write

        self._write_assets(write)
        write(
            "blocks.json",
            json.dumps(
                [dict(b.to_dict(), normalized_text=b.normalized_text) for p in self.pages for b in p.blocks],
                ensure_ascii=False,
            ).encode(),
        )
        write("markdown.md", self.markdown(join_tables=join_tables).encode())
        write("book.html", self.html().encode())
        if self.charts:
            write(
                "charts/index.json",
                json.dumps([c.to_dict() for c in self.charts], ensure_ascii=False, indent=2).encode(),
            )
        metadata = self.metadata()
        write("metadata.md", metadata_markdown(metadata).encode())
        write("middle_json.json", json.dumps(self._serialize(False, metadata=metadata), ensure_ascii=False, indent=2).encode())
        write("structured_content.json", json.dumps(self._serialize(True, metadata=metadata), ensure_ascii=False, indent=2).encode())
        return root

    def _write_assets(self, write: Callable[[str, bytes], None]) -> None:
        formulas = [f for f in self.formulas if f.data]
        for block in [*self.images, *self.tables, *formulas]:
            if (
                not block.filename
                or Path(block.filename).name != block.filename
                or any(c in block.filename for c in "/\\:")
                or block.filename in {".", ".."}
            ):
                raise ValueError(message("error.invalid_asset_name"))
        for image in [*self.images, *formulas]:
            write("images/" + image.filename, image.data)
            if isinstance(image, Image) and image.estimated_rows:
                stream = StringIO(newline="")
                csv.writer(stream).writerows(image.estimated_rows)
                write("charts/" + Path(image.filename).stem + "-estimates.csv", stream.getvalue().encode("utf-8-sig"))
            if isinstance(image, Image) and image.visual_rows:
                stream = StringIO(newline="")
                csv.writer(stream).writerows(image.visual_rows)
                write("charts/" + Path(image.filename).stem + ".csv", stream.getvalue().encode("utf-8-sig"))
        for table in [*self.tables, *(g.combined() for g in self.table_groups)]:
            stream = StringIO(newline="")
            expanded, _ = table.expanded_cells()
            if table.column_header_source and not table.header_row_count:
                expanded = [["\n".join(path) for path in table.column_header_paths], *expanded]
            csv.writer(stream).writerows(expanded)
            write("tables/" + table.filename, stream.getvalue().encode("utf-8-sig"))
            if table.preview:
                write(table.preview_path, table.preview)


def _source(path: str, base: str) -> str:
    return base.rstrip("/") + "/" + path if base else path


def _serialize_page(page: Page, structured: bool, base: str) -> list[dict]:
    """Nest adjacent captions and notes once, preserving their own positions."""
    items = [_serialize_block(b, page, i, structured, base) for i, b in enumerate(page.blocks)]
    nested = set()
    for i, block in enumerate(page.blocks):
        if block.role not in {"caption", "footnote"}:
            continue
        step = 1 if block.role == "caption" else -1
        j = i + step
        while 0 <= j < len(items) and page.blocks[j].role == block.role:
            j += step
        child = items[i]
        if not 0 <= j < len(items) or page.blocks[j].kind not in {"image", "table"}:
            child["type"] = "text"
            continue
        parent = items[j]
        if structured:
            parent[block.role + "s"].append({"bbox": child["bbox"], "content": child["content"]})
        else:
            child["type"] = parent["type"] + "_" + block.role
            parent["content"].append(child)
            parent["content"].sort(key=lambda b: b["index"])
        nested.add(i)
    return [item for i, item in enumerate(items) if i not in nested]


def _serialize_block(block: Block, page: Page, index: int, structured: bool, base: str) -> dict[str, Any]:
    bounds = block.bbox or (0, 0, page.width, page.height)
    size = (page.width, page.height) * 2
    bbox = [round(max(0.0, min(1.0, value / max(limit, _MIN_NORMALIZATION_EDGE))), _COORDINATE_PRECISION) for value, limit in zip(bounds, size, strict=True)]
    role = block.role or block.kind
    item = {"type": role, "bbox": bbox}
    if structured:
        item["locator"] = block.locator
        if block.runs:
            item["runs"] = [asdict(r) for r in block.runs]
        if block.anchors:
            item["anchors"] = list(block.anchors)
    if not structured:
        item["index"] = index
    if role in {"doc_title", "paragraph_title"}:
        item["level"] = 1 if role == "doc_title" else 2
    if isinstance(block, Formula):
        item["content"] = block.text
        if block.data:
            item["image_source" if structured else "image_path"] = _source("images/" + block.filename, base)
        return item
    if isinstance(block, QRCode):
        item.update(block.payload())
    if not isinstance(block, (Image, Table)):
        item["content"] = block.text if structured else [{"type": "text", "content": block.text}]
        return item
    source = "images/" + block.filename if isinstance(block, Image) else block.preview_path if block.preview else ""
    if structured:
        item.update(content=block.markdown() if isinstance(block, Table) else block.text, captions=[], footnotes=[])
        if source:
            item["image_source"] = _source(source, base)
        if isinstance(block, Image) and role == "chart":
            item.update(chart_data=block.chart_data, requires_review=block.requires_review)
            if block.estimated_rows:
                item["estimates_source"] = _source("charts/" + Path(block.filename).stem + "-estimates.csv", base)
        if isinstance(block, Image) and block.visual_rows:
            item.update(
                visual_rows=block.visual_rows,
                requires_review=block.requires_review,
                source_tables=block.source_tables,
                csv_source=_source("charts/" + Path(block.filename).stem + ".csv", base),
            )
        if isinstance(block, Image) and block.visual_facts:
            item["visual_facts"] = block.visual_facts
        if isinstance(block, Image) and role == "source_page":
            item["requires_review"] = True
        if isinstance(block, Table):
            item.update(
                cells=block.cells,
                requires_review=block.requires_review,
                header_row_count=block.header_row_count,
                column_header_paths=block.column_header_paths,
                cell_spans=block.cell_spans,
                cell_styles=block.cell_styles,
                csv_source=_source("tables/" + block.filename, base),
            )
            expanded, origins = block.expanded_cells()
            if origins:
                item.update(expanded_cells=expanded, expanded_cell_origins=origins)
            if block.column_header_source:
                item["column_header_source"] = block.column_header_source
            if block.column_edges:
                item["column_edges"] = block.column_edges
            if block.value_boxes:
                item["value_boxes"] = block.value_boxes
                item["value_box_coordinate_space"] = "pdf_points"
            if block.number_notes:
                item["number_notes"] = block.number_notes
            if block.ocr_unverified_cells:
                item["ocr_unverified_cells"] = block.ocr_unverified_cells
            if block.ocr_cross_checks:
                item["ocr_cross_checks"] = block.ocr_cross_checks
            if block.ocr_candidates:
                item["ocr_candidates"] = block.ocr_candidates
            if block.ocr_glyph_cells:
                item["ocr_glyph_cells"] = block.ocr_glyph_cells
        return item
    body = {
        "type": role + "_body",
        "index": index,
        "bbox": bbox,
        "content": block.html() if isinstance(block, Table) else block.text,
    }
    if source:
        body["image_path"] = source
    item["content"] = [body]
    return item


def _crop(page: pymupdf.Page, box: pymupdf.Rect, angle: int = 0, *, zoom: float = 2.0) -> pymupdf.Pixmap:
    scale = min(zoom, MAX_RENDERED_PAGE_EDGE / max(box.width, box.height))
    return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale).prerotate(angle), clip=box, alpha=False)


def _figure(page: pymupdf.Page, box: pymupdf.Rect, index: int) -> Image:
    pix = _crop(page, box)
    number = page.number + 1
    return Image(
        number,
        f"page:{number}:figure:{index}",
        tuple(box),
        "",
        f"page-{number:04d}-figure-{index:03d}.png",
        pix.width,
        pix.height,
        pix.tobytes("png"),
    )


def _compose_figures(page: pymupdf.Page, images: list[Image], regions: list[Region]) -> list[Image]:
    """Preserve a figure as one visible crop when it spans several embedded objects."""
    remaining = list(images)
    figures = []
    for region in regions:
        if region.label not in {"image", "chart", "seal"}:
            continue
        box = pymupdf.Rect(region.box)
        members = []
        for image in remaining:
            rect = pymupdf.Rect(image.bbox)
            if (rect & box).get_area() > _MIN_FIGURE_OVERLAP * min(rect.get_area(), box.get_area()):
                members.append(image)
        if (
            len(members) == 1
            and region.label != "chart"
            and pymupdf.Rect(members[0].bbox).get_area() >= _FULL_FIGURE_COVERAGE * box.get_area()
        ):
            continue
        for image in members:
            box |= pymupdf.Rect(image.bbox)
            remaining.remove(image)
        figures.append(box & page.rect)
    # Detector reading order varies between layout passes. Number the crops
    # by physical position, keeping the original order for caption matching.
    order = sorted(range(len(figures)), key=lambda i: (figures[i].y0, -figures[i].x0, figures[i].y1, figures[i].x1))
    numbers = {i: n for n, i in enumerate(order, 1)}
    return remaining + [_figure(page, box, numbers[i]) for i, box in enumerate(figures)]


def page_images(page: pymupdf.Page) -> list[Image]:
    """Keep visible raster placements, including inline, cropped and rotated images."""
    images = []
    seen = set()
    number = page.number + 1
    for info in page.get_image_info(xrefs=True):
        raw = pymupdf.Rect(info["bbox"]) * page.rotation_matrix
        box = raw & page.rect
        key = (info["digest"], tuple(box))
        if box.is_empty or box.is_infinite or key in seen:
            continue
        seen.add(key)
        xref = info.get("xref")
        a, b, c, d, *_ = info["transform"]
        # Keep native bytes when the entire untransformed image is visible.
        original = None
        if xref and raw == box and page.rotation == 0 and a > 0 and d > 0 and b == c == 0:
            original = page.parent.extract_image(xref)
        if (
            original
            and not original.get("smask")
            and original["ext"] in ("png", "jpeg", "jpg")
            and original["colorspace"] in (1, 3)
        ):
            data, ext = original["image"], original["ext"]
            width, height = original["width"], original["height"]
        else:
            scale = min(2.0, MAX_RENDERED_PAGE_EDGE / max(box.width, box.height))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box, alpha=True)
            data, ext = pix.tobytes("png"), "png"
            width, height = pix.width, pix.height
        index = len(images) + 1
        images.append(
            Image(
                number,
                f"page:{number}:image:{index - 1}",
                tuple(box),
                "",
                f"page-{number:04d}-image-{index:03d}.{ext}",
                width,
                height,
                data,
            )
        )
    return images
