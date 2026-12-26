"""S3dyeh PDF local parsing and OCR."""

__version__ = "1.5.20"

from .book import TableGroup, normalize_for_search
from .comparison import compare
from .digits import normalize_digits
from .documentation import documentation
from .engine import DocumentParser, parse, parse_async, parse_many
from .library import Client, Library
from .metadata_job import METADATA_NODES, MetadataNode, enrich_metadata
from .models import download_models, model_status
from .pdf import (
    Block,
    DataWriter,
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
from .runtime import Nuqta
from .vision import RegionReader
from .vllm import VLLM, ModelRequest

__all__ = [
    "Library",
    "Client",
    "DocumentParser",
    "DataWriter",
    "RegionReader",
    "Block",
    "QRCode",
    "Image",
    "Formula",
    "TableGroup",
    "VLLM",
    "ModelRequest",
    "Nuqta",
    "MetadataNode",
    "METADATA_NODES",
    "Table",
    "TextRun",
    "Page",
    "ParseResult",
    "PreIngestionDocument",
    "RagChunking",
    "compare",
    "documentation",
    "enrich_metadata",
    "download_models",
    "model_status",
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
