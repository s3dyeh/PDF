"""Shared format identifiers and download suffixes for the CLI, readers and API."""

from .documents import FORMATS

INPUTS = FORMATS | frozenset("pdf png jpg jpeg webp gif bmp tiff tif jp2".split())
RAG_FORMATS = frozenset(("rag_md", "rag_markdown", "rag_md_review"))
READER_FORMATS = (
    "zip",
    "html",
    "docx",
    "epub",
    "markdown",
    "rag_md",
    "pre_ingestion_clean",
    "pre_ingestion",
    "structured_content",
    "pdf",
    "latex_zip",
)
_EXTENSIONS = {
    "markdown": "md",
    "metadata_md": "metadata.md",
    "rag_md": "rag.md",
    "rag_md_review": "rag.review.md",
    "structured_content": "json",
    "pre_ingestion_clean": "clean.pre_ingestion.json",
    "pre_ingestion": "pre_ingestion.json",
    "latex_zip": "zip",
    "latex": "tex",
}


def normalize_format(name: str) -> str:
    key = name.lower().replace("-", "_")
    return "rag_md" if key == "rag_markdown" else key


def download_extension(name: str) -> str:
    return _EXTENSIONS.get(name, name)
