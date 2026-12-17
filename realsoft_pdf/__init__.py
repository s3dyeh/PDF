"""S3dyeh PDF local parsing and OCR."""

__version__ = "1.4.1"

from .book import TableGroup, normalize_for_search
from .comparison import compare
from .deplot import DePlotReader
from .engine import DocumentParser, parse, parse_async, parse_many
from .library import Client, Library
from .pdf import (
    Block,
    Formula,
    Image,
    Page,
    ParseResult,
    Table,
    TextRun,
    extract_pdf_document,
    render_pdf_pages,
    repair_arabic_pdf,
    use_pdf_runtime,
)
from .pre_ingestion import PreIngestionDocument
from .rag_markdown import rag_markdown
from .rag_partition import RagChunking
from .render import render
from .vision import VisionReader

__all__ = [
    "Library",
    "Client",
    "DocumentParser",
    "Block",
    "Image",
    "Formula",
    "TableGroup",
    "VisionReader",
    "DePlotReader",
    "Table",
    "TextRun",
    "Page",
    "ParseResult",
    "PreIngestionDocument",
    "RagChunking",
    "compare",
    "rag_markdown",
    "normalize_for_search",
    "parse",
    "parse_async",
    "parse_many",
    "render",
    "extract_pdf_document",
    "render_pdf_pages",
    "repair_arabic_pdf",
    "use_pdf_runtime",
]
