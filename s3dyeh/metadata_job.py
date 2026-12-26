"""On-demand descriptive metadata for an existing PDF extraction."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pymupdf

from .bibliography import PUBLICATION_DATES, PUBLICATION_IDENTITY, describe_pdf
from .bibliography_ocr import publication_reader
from .engine import _pdf_lock
from .nuqta_page_reader import NuqtaRun
from .runtime import load_pdf_runtime, use_pdf_runtime

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from .pdf import ParseResult
    from .runtime import Nuqta

MetadataNode = Literal["identity", "dates", "contents"]
METADATA_NODES: tuple[MetadataNode, ...] = ("identity", "dates", "contents")


def enrich_metadata(
    extraction: ParseResult,
    source: str | Path | bytes,
    *,
    nodes: Iterable[MetadataNode] = METADATA_NODES,
    ocr: bool = True,
    config: Path | None = None,
    nuqta: Nuqta | Literal[False] | None = None,
    auto_models: bool = True,
    on_ocr_progress: Callable[[int, int], None] | None = None,
) -> ParseResult:
    """Run the requested metadata nodes on the source of a completed extraction."""
    requested = set(nodes)
    if not requested or requested.difference(METADATA_NODES):
        raise ValueError("Select at least one metadata node from identity, dates, and contents.")
    if extraction.file_suffix != "pdf":
        raise ValueError("Descriptive metadata nodes require a PDF extraction.")
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    if extraction.document_id != sha256(data).hexdigest():
        raise ValueError("The PDF source does not match the completed extraction.")

    origins = extraction.page_sources
    selected = {origins[page.page_idx][0] if origins else page.page_idx + 1 for page in extraction.pages}
    identity, dates, contents = (node in requested for node in METADATA_NODES)
    previous = {
        page.page_idx + 1: "\n".join(block.text for block in page.blocks if block.kind == "text" and ":outline:" not in block.locator)
        for page in extraction.pages if page.status == "ocr_extracted"
    } if dates and ocr and not origins else {}

    with _pdf_lock, pymupdf.open(stream=data, filetype="pdf") as pdf:
        title = extraction.source_title
        if not identity:
            title = extraction.document_profile.get("publication", {}).get("title", {}).get("value", title)
        options = {"identity": identity, "dates": dates, "contents": contents}
        if dates and ocr:
            with use_pdf_runtime(config, auto_models=auto_models, nuqta=nuqta):
                runtime = load_pdf_runtime()
                run = NuqtaRun() if runtime.arabic_book_enabled else None
                reader = publication_reader(runtime, run, on_ocr_progress)
                profile = describe_pdf(pdf, title, selected, read=reader, prior_ocr=previous, **options)
        else:
            profile = describe_pdf(pdf, title, selected, **options)

    keep = (set() if identity else PUBLICATION_IDENTITY) | (set() if dates else PUBLICATION_DATES)
    existing = extraction.document_profile
    publication = {key: value for key, value in existing.get("publication", {}).items() if key in keep}
    publication.update(profile.get("publication", {}))
    return replace(extraction, document_profile={**existing, **profile, "publication": publication})
