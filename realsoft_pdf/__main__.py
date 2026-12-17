"""Command line interface for standalone PDF operations."""

import argparse
import json
import sys
from pathlib import Path

from . import (
    ParseResult,
    __version__,
    extract_pdf_document,
    render_pdf_pages,
    repair_arabic_pdf,
    use_pdf_runtime,
)
from .rag_markdown import SEPARATOR
from .rag_partition import RagChunking


def _page_number(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Page numbers and page counts must be positive")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(prog="realsoft-pdf")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="operation", required=True)
    repair = commands.add_parser("repair-arabic", help="Create a separate copy for Arabic selection")
    repair.add_argument("source", type=Path)
    repair.add_argument("output", type=Path)
    extract = commands.add_parser("extract", help="Write structured evidence to stdout as JSON")
    extract.add_argument("source", type=Path)
    extract.add_argument("--config", type=Path)
    extract.add_argument("--start-page", type=_page_number, default=1)
    extract.add_argument("--max-pages", type=_page_number)
    export = commands.add_parser(
        "export", aliases=["parse"], help="Save an RTL book, Markdown, JSON, tables and images"
    )
    export.add_argument("source", type=Path, nargs="+")
    export.add_argument("directory", type=Path)
    export.add_argument("--split-long-pages", action="store_true")
    export.add_argument("--preserve-styles", action="store_true")
    export.add_argument("--pages", default="", help="Physical page ranges, for example 2,4-6")
    export.add_argument("--config", type=Path)
    export.add_argument("--layout-pages", default="", help="Restrict optional layout inference to these physical pages")
    export.add_argument("--annotated", action="store_true", help="Include a PDF with block boxes and reading order")
    export.add_argument("--tier", choices=("flash", "basic", "standard", "advanced"), default="flash")
    export.add_argument("--batch-size", type=_page_number, default=20)
    export.add_argument("--no-formulas", action="store_true")
    export.add_argument("--join-tables", action="store_true", help="Combine proven continuations in Markdown")
    export.add_argument("--ocr-mode", choices=("auto", "txt", "ocr"), default="auto")
    export.add_argument("--no-images", action="store_true")
    prepare = commands.add_parser("pre-ingest", help="Prepare evidence as .json, .md for RAG, or a JSONL directory")
    prepare.add_argument("source", type=Path)
    prepare.add_argument("target", type=Path)
    prepare.add_argument("--pages", default="")
    prepare.add_argument("--config", type=Path)
    prepare.add_argument("--ocr-mode", choices=("auto", "txt", "ocr"), default="auto")
    prepare.add_argument("--tier", choices=("flash", "basic", "standard", "advanced"), default="flash")
    prepare.add_argument("--max-passage-chars", type=_page_number, default=1500)
    prepare.add_argument("--max-chunk-tokens", type=_page_number, default=256)
    prepare.add_argument("--no-graph", action="store_true", help="Skip local knowledge graph construction")
    read = commands.add_parser("read", help="Read a page block or search a saved book without re-parsing the PDF")
    read.add_argument("directory", type=Path)
    read.add_argument("--offset", type=int, default=0)
    read.add_argument("--limit", type=_page_number, default=12000)
    read.add_argument("--context", type=int, default=0)
    read.add_argument("--image", type=Path, help="Save a PNG of the selected page or block")
    read.add_argument("--source", type=Path)
    choice = read.add_mutually_exclusive_group()
    choice.add_argument("--page", type=_page_number)
    convert = commands.add_parser("convert", help="Render a saved directory or ZIP without parsing again")
    convert.add_argument("directory", type=Path)
    convert.add_argument("target", type=Path)
    convert.add_argument("--format", default="")
    for command in (convert, prepare):
        command.add_argument("--rag-tokenizer", type=Path, help="Local tokenizer.json for semantic RAG chunking")
        command.add_argument("--rag-max-tokens", type=_page_number, help="Maximum model tokens per Markdown passage")
        command.add_argument("--separator", default=SEPARATOR, help="Literal line separating RAG Markdown chunks")
        command.add_argument("--include-review", action="store_true", help="Append quarantined cells for audit only")
        command.add_argument(
            "--compact", action="store_true", help="Omit separate analytical appendices from RAG Markdown"
        )
    convert.add_argument("--source", type=Path)
    convert.add_argument("--layout", choices=["auto", "original", "reflow"], default="auto")
    serve = commands.add_parser("serve", help="Start the optional local Arabic document viewer and API")
    serve.add_argument("--port", type=_page_number, default=8765)
    serve.add_argument("--config", type=Path)
    ui = commands.add_parser("gradio", help="Open the Arabic Gradio workbench on localhost")
    ui.add_argument("--port", type=_page_number, default=7860)
    ui.add_argument("--config", type=Path)
    ui.add_argument(
        "--book", type=Path, action="append", help="Saved result ZIP for preview (repeat for multiple books)"
    )
    choice.add_argument("--locator")
    choice.add_argument("--search")
    render = commands.add_parser("render", help="Render requested physical pages as PNG images")
    render.add_argument("source", type=Path)
    render.add_argument("directory", type=Path)
    render.add_argument("pages", type=_page_number, nargs="+")
    scan = commands.add_parser("scan", help="Index a folder or watch it until interrupted")
    scan.add_argument("database", type=Path)
    scan.add_argument("directory", type=Path)
    scan.add_argument("--watch", type=_page_number, default=0, metavar="SECONDS")
    scan.add_argument("--force", action="store_true")
    scan.add_argument("--tier", choices=("flash", "basic", "standard", "advanced"), default="flash")
    scan.add_argument("--config", type=Path)
    search = commands.add_parser("search", help="Search an existing local index")
    search.add_argument("database", type=Path)
    search.add_argument("query", nargs="?")
    search.add_argument("--offset", type=int, default=0)
    search.add_argument("--limit", type=_page_number, default=30)
    doctor = commands.add_parser("doctor", help="Inspect available providers and local model files")
    doctor.add_argument("--config", type=Path)
    args = parser.parse_args()
    try:
        chunking = None
        if getattr(args, "rag_tokenizer", None) or getattr(args, "rag_max_tokens", None):
            if not args.rag_tokenizer:
                parser.error("--rag-max-tokens requires --rag-tokenizer")
            chunking = RagChunking(args.rag_tokenizer, args.rag_max_tokens or 1024)
        if getattr(args, "config", None) is not None and not args.config.is_file():
            parser.error(f"Configuration file not found: {args.config}")
        if args.operation == "doctor":
            from .runtime import diagnostics

            result = {"ok": True, **diagnostics(args.config)}
        elif args.operation == "repair-arabic":
            changed = repair_arabic_pdf(args.source, args.output)
            result = {"ok": True, "changedMappings": changed, "output": str(args.output)}
        elif args.operation in {"scan", "search"}:
            from .library import Library

            if args.operation == "search" and not args.database.is_file():
                parser.error("Index does not exist")
            library = Library(args.database)
            if args.operation == "scan":
                events = library.scan(
                    args.directory, interval=args.watch, force=args.force, tier=args.tier, config=args.config
                )
                if args.watch:
                    for event in events:
                        print(json.dumps(event), flush=True)
                    return
                docs = list(events)
                result = {"ok": all(v["ok"] for v in docs), "documents": docs}
            else:
                result = (
                    {"ok": True, "matches": library.search(args.query, limit=args.limit, offset=args.offset)}
                    if args.query
                    else {"ok": True, "documents": library.documents()}
                )
        elif args.operation == "gradio":
            from .gradio_ui import launch

            launch(args.port, args.config, args.book)
            return
        elif args.operation == "serve":
            from .server import serve

            serve(args.port, args.config)
            return
        elif args.operation == "pre-ingest":
            from .engine import parse

            doc = parse(args.source, page_range=args.pages, config=args.config, ocr_mode=args.ocr_mode, tier=args.tier)
            evidence = doc.pre_ingest(
                max_passage_chars=args.max_passage_chars,
                max_chunk_tokens=args.max_chunk_tokens,
                build_graph=not args.no_graph,
            )
            evidence.save(
                args.target,
                separator=args.separator,
                detailed=not args.compact,
                include_review=args.include_review,
                chunking=chunking,
            )
            result = {"ok": True, "output": str(args.target), "quality_report": evidence.quality_report}
        elif args.operation in {"read", "convert"}:
            if (
                args.operation == "read"
                and args.locator
                and args.directory.is_file()
                and args.directory.suffix.lower() in {".sqlite", ".db", ".sqlite3"}
            ):
                from .library import Library

                document = Library(args.directory).get(args.locator)
                if "/page:" not in args.locator:
                    args.locator = ""
            else:
                document = (
                    ParseResult.load(args.directory)
                    if args.directory.is_dir()
                    else ParseResult.from_zip(args.directory.read_bytes())
                )
            if args.operation == "convert":
                fmt = args.format or args.target.suffix[1:].lower()
                if fmt == "tex":
                    fmt = "latex"
                settings = {"source": args.source, "layout": args.layout} if fmt == "pdf" else {}
                if fmt.lower().replace("-", "_") in {"rag_md", "rag_markdown", "rag_md_review"}:
                    settings = {
                        "separator": args.separator,
                        "detailed": not args.compact,
                        "include_review": args.include_review,
                        "chunking": chunking,
                    }
                data = document.render(fmt, **settings)
                if not isinstance(data, (str, bytes)):
                    data = json.dumps(data, ensure_ascii=False)
                with args.target.open("xb") as stream:
                    stream.write(data.encode() if isinstance(data, str) else data)
                result = {"ok": True, "output": str(args.target)}
            elif args.image:
                if not args.source or not (args.page or args.locator):
                    parser.error("Image reads need --source and --page or --locator")
                blob = document.crop(args.source, args.locator or f"page:{args.page}")
                with args.image.open("xb") as stream:
                    stream.write(blob)
                result = {"ok": True, "output": str(args.image)}
            else:
                result = {
                    "ok": True,
                    **document.window(
                        query=args.search or "",
                        page=args.page,
                        locator=args.locator or "",
                        offset=args.offset,
                        limit=args.limit,
                        context=args.context,
                    ),
                }
        elif args.operation in {"export", "parse"}:
            from .engine import DocumentParser

            engine = DocumentParser()

            def process(source: Path, directory: Path) -> dict:
                document = engine.parse(
                    source,
                    page_range=args.pages,
                    layout_pages=args.layout_pages,
                    image_analysis=not args.no_images,
                    tier=args.tier,
                    batch_size=args.batch_size,
                    formula_enable=not args.no_formulas,
                    ocr_mode=args.ocr_mode,
                    config=args.config,
                    split_long_pages=args.split_long_pages,
                    preserve_styles=args.preserve_styles,
                )
                if args.annotated and (document.file_suffix != "pdf" or document.page_sources):
                    raise ValueError("Annotations require an unsplit PDF")
                document.save(directory, join_tables=args.join_tables)
                if args.annotated:
                    document.annotate_pdf(source, directory / "layout.pdf")
                return {
                    "ok": True,
                    "document_id": document.document_id,
                    "pages": len(document.pages),
                    "tables": len(document.tables),
                    "images": len(document.images),
                    "charts": len(document.charts),
                    "formulas": len(document.formulas),
                    "joined_tables": len(document.table_groups),
                    "needs_ocr": [page.page_idx + 1 for page in document.pages if page.status == "needs_ocr"],
                    "output": str(directory),
                }

            if len(args.source) == 1 and not args.source[0].is_dir():
                result = process(args.source[0], args.directory)
            else:
                from .documents import FORMATS

                formats = FORMATS | set("pdf png jpg jpeg webp gif bmp tiff tif jp2".split())
                files = [
                    file
                    for path in args.source
                    for file in (
                        sorted(f for f in path.iterdir() if f.is_file() and f.suffix[1:].lower() in formats)
                        if path.is_dir()
                        else [path]
                    )
                ]
                if not files:
                    parser.error("No supported documents")
                items = []
                for i, file in enumerate(files, 1):
                    try:
                        record = process(file, args.directory / f"{i:04d}-{file.name}")
                    except Exception as exc:
                        record = {"ok": False, "error": str(exc), "type": type(exc).__name__}
                    items.append({"source": str(file), **record})
                result = {"ok": all(item["ok"] for item in items), "documents": items}
        elif args.operation == "extract":
            with use_pdf_runtime(args.config):
                result = extract_pdf_document(args.source, args.max_pages, args.start_page)
        else:
            result = render_pdf_pages(args.source, args.pages, args.directory)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    json.dump(result, sys.stdout)
    sys.stdout.write("\n")
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
