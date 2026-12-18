"""S3dyeh PDF local parsing and OCR."""

__version__ = "1.4.1"

from .book import TableGroup, normalize_for_search
from .comparison import compare
from .digits import normalize_digits
from .engine import DocumentParser, parse, parse_async, parse_many
from .library import Client, Library
from .pdf import (
    Block,
    Formula,
    Image,
    Page,
    ParseResult,
    QRCode,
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
from .review_plan import plan_statistical_review
from .terra import TerraReader

__all__ = [
    "Library",
    "Client",
    "DocumentParser",
    "Block",
    "QRCode",
    "Image",
    "Formula",
    "TableGroup",
    "TerraReader",
    "Table",
    "TextRun",
    "Page",
    "ParseResult",
    "PreIngestionDocument",
    "RagChunking",
    "compare",
    "plan_statistical_review",
    "rag_markdown",
    "normalize_digits",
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
