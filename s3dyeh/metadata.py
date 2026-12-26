"""File metadata and source references for exports and graph imports."""

from __future__ import annotations

import re
from collections import Counter
from copy import deepcopy
from html import escape
from typing import TYPE_CHECKING, Any

from . import __version__

if TYPE_CHECKING:
    from .pdf import ParseResult


def document_metadata(result: ParseResult) -> dict[str, Any]:
    counts = dict.fromkeys((
        "characters", "words", "paragraphs", "text_blocks", "tables", "tables_requiring_review",
        "images", "charts", "formulas", "qr_codes",
    ), 0)
    pages = []
    outlines = {}
    headings = []
    tables = []

    def count_text(text: str) -> None:
        counts["characters"] += len(text)
        counts["words"] += sum(any(ch.isalnum() for ch in word) for word in text.split())

    for page in result.pages:
        number = page.page_idx + 1
        source_page = result.page_sources[page.page_idx][0] if result.page_sources else number
        pages.append({
            "page": number,
            "source_page": source_page,
            "printed_page": page.printed_page,
            "status": page.status,
            "requires_review": (
                page.status not in {"extracted", "ocr_extracted", "blank"}
                or bool(page.processing.get("visual_page_review", {}).get("required"))
                or page.processing.get("overlay_review") == "pending"
            ),
        })
        if page.outline:
            outlines.setdefault(page.outline, {"path": list(page.outline), "page": number, "source_page": source_page})
        for block in page.blocks:
            if block.kind == "text" and block.text.strip():
                if block.role in {"doc_title", "paragraph_title"}:
                    headings.append({"text": block.text, "page": number, "source_page": source_page, "locator": block.locator,
                                     "role": block.role})
                # Outline records duplicate a bookmark or contents entry in the block stream.
                if not block.locator.startswith(f"page:{number}:outline:"):
                    count_text(block.text)
                    counts["text_blocks"] += 1
                    if block.role in {"", "text", "paragraph"}:
                        counts["paragraphs"] += 1
            elif block.kind == "image" and block.role != "source_page":
                counts["images"] += 1
                counts["charts"] += block.role == "chart"
            elif block.kind == "equation":
                counts["formulas"] += 1
            elif block.kind == "qr_code":
                counts["qr_codes"] += 1

        for table in page.tables:
            for row in table.cells:
                for cell in row:
                    count_text(cell)
            counts["tables_requiring_review"] += table.requires_review
            tables.append({
                "locator": table.locator,
                "page": number,
                "source_page": source_page,
                "rows": len(table.cells),
                "columns": max(map(len, table.cells), default=0),
                "header_rows": table.header_row_count,
                "merged_cells": len(table.cell_spans),
                "requires_review": table.requires_review,
                "csv_path": "tables/" + table.filename if table.filename else None,
            })

    counts["tables"] = len(tables)
    publication = deepcopy(result.document_profile.get("publication", {}))
    if "title" not in publication:
        if result.source_title and not result.document_profile:
            publication["title"] = {"value": result.source_title, "source": "embedded_title"}
        elif title := next((heading for heading in headings if heading["role"] == "doc_title"
                            and (result.file_suffix != "pdf" or heading["source_page"] <= 2)), None):
            publication["title"] = {"value": title["text"], "source_page": title["source_page"], "locator": title["locator"]}
    title = publication.get("title", {}).get("value")
    contents = deepcopy(result.document_profile.get("contents", []))
    if not contents:
        seen = {title}
        for section in outlines.values():
            for depth, label in enumerate(section["path"], 1):
                if label not in seen:
                    contents.append({"title": label, "depth": depth, "kind": "section", "page": section["source_page"],
                                     "source_page": section["source_page"], "source": "page_outline"})
                    seen.add(label)
        if not contents:
            for heading in headings:
                if heading["text"] not in seen:
                    contents.append({"title": heading["text"], "depth": 1, "kind": "section", "page": heading["source_page"],
                                     "source_page": heading["source_page"], "source": "page_heading", "locator": heading["locator"]})
                    seen.add(heading["text"])
    return {
        "schema_version": 1,
        "document_id": result.document_id or None,
        "file_name": result.file_name,
        "file_suffix": result.file_suffix,
        "file_size_bytes": result.file_size_bytes,
        "title": title,
        "publication": publication,
        "contents": contents,
        "source_properties": dict(result.source_properties),
        "producer": {"name": "s3dyeh", "version": __version__},
        "tier": result.tier,
        "parse_mode": result.parse_mode,
        "coverage": {
            "total_pages": result.total_pages or None,
            "total_source_pages": result.page_sources[-1][0] if result.page_sources else result.total_pages or None,
            "parsed_pages": len(pages),
            "parsed_source_pages": len({page["source_page"] for page in pages}),
            "page_statuses": dict(sorted(Counter(page["status"] for page in pages).items())),
            "review_pages": [page["page"] for page in pages if page["requires_review"]],
        },
        "counts": counts,
        "pages": pages,
        "sections": list(outlines.values()),
        "headings": headings,
        "tables": tables,
    }


def _literal(value: Any) -> str:
    if value is None or value == "":
        return "Unavailable"
    text = " ".join(str(value).splitlines()).strip()
    fence = "`" * (max((len(run) for run in re.findall(r"`+", text)), default=0) + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}" if text else "Unavailable"


def _text(text: str) -> str:
    return re.sub(r"([\\`_*{}\[\]#!~])", r"\\\1", escape(" ".join(text.split()), quote=False))


def metadata_markdown(metadata: dict[str, Any]) -> str:
    coverage = metadata["coverage"]
    title = metadata["title"]
    lines = [f"# {_text(title)}" if title else "# Document metadata"]
    publication = []
    for key, label in (("publisher", "Publisher"), ("publication_date", "Published"), ("copyright_date", "Copyright date"),
                       ("reporting_period", "Data period"), ("issue", "Issue or edition")):
        if field := metadata["publication"].get(key):
            source = f' · source p. {field["source_page"]}' if field.get("source_page") else ""
            if field.get("source_region") == "cover_footer":
                source += " · cover footer"
            if corroboration := field.get("corroborating_source_page"):
                source += f" · corroborated by source p. {corroboration}"
            publication.append(f'- **{label}** {_text(field.get("display", field["value"]))}{source}')
    for key, label in (("subject", "Subject"), ("keywords", "Keywords")):
        if value := metadata["source_properties"].get(key):
            publication.append(f"- **{label}** {_text(value)}")
    if publication:
        lines.extend(("", "## Publication", "", *publication))

    if contents := metadata["contents"]:
        lines.extend(("", "## Chapters and sections" if any(entry["kind"] == "chapter" for entry in contents) else "## Sections", ""))
        depth = 0
        for entry in contents:
            depth = min(entry["depth"], depth + 1)
            number = entry.get("printed_page") or entry.get("page")
            location = f" · {'printed p.' if entry.get('printed_page') else 'p.'} {number}" if number else ""
            if end := entry.get("printed_page_end"):
                location += f"–{end}"
            heading = ""
            if entry["kind"] == "chapter" or entry.get("number"):
                label = f"{entry['kind'].capitalize()} {entry.get('number', '')}".strip()
                heading = f"**{_text(label)}** · "
            lines.append(f'{"  " * (depth - 1)}- {heading}{_text(entry["title"])}{location}')

    lines.extend(("", "## File", ""))
    if metadata["file_name"]:
        lines.append(f'- **File name** {_literal(metadata["file_name"])}')
    if metadata["file_suffix"]:
        lines.append(f'- **File type** {_literal(metadata["file_suffix"].upper())}')
    if (size := metadata["file_size_bytes"]) is not None:
        lines.append(f"- **File size** {size:,} bytes")
    if (total := coverage["total_source_pages"]) is not None:
        lines.append(f"- **Pages** {total:,}")

    lines.extend(("", "## Content counts", ""))
    if coverage["total_pages"] and coverage["total_pages"] != coverage["parsed_pages"]:
        lines.extend((f'Counts for {coverage["parsed_pages"]} selected pages.', ""))
    for key in ("characters", "words", "paragraphs", "tables", "images", "charts", "formulas", "qr_codes"):
        count = metadata["counts"][key]
        if count or key in {"characters", "words", "paragraphs", "tables"}:
            label = "QR codes" if key == "qr_codes" else key.capitalize()
            lines.append(f"- **{label}** {count:,}")
    lines.extend(("", "## Related exports", "", "- [Document Markdown](markdown.md)",
                  "- [Structured content and machine-readable metadata](structured_content.json)",
                  "- [HTML reader](book.html)"))
    return "\n".join(lines) + "\n"
