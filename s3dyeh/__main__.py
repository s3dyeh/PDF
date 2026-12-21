"""Command line interface for standalone PDF operations."""

import argparse
import json
import sys
from pathlib import Path

from . import (
    ParseResult,
    __version__,
    defaults,
    documentation,
    extract_pdf_document,
    render_pdf_pages,
    repair_arabic_pdf,
    use_pdf_runtime,
)
from .documentation import DOCUMENTATION_TOPICS
from .formats import INPUTS, RAG_FORMATS
from .rag_markdown import SEPARATOR
from .rag_partition import RagChunking
from .resources import message


def _page_number(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(message("error.page_numbers_and_page_counts_must"))
    return number


def main() -> None:
    parser = argparse.ArgumentParser(prog="s3dyeh")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="operation", required=True)
    repair = commands.add_parser("repair-arabic", help=message("cli.repair_arabic"))
    repair.add_argument("source", type=Path)
    repair.add_argument("output", type=Path)
    extract = commands.add_parser("extract", help=message("cli.extract"))
    extract.add_argument("source", type=Path)
    extract.add_argument("--config", type=Path)
    extract.add_argument("--start-page", type=_page_number, default=1)
    extract.add_argument("--max-pages", type=_page_number)
    export = commands.add_parser("export", aliases=["parse"], help=message("cli.export"))
    export.add_argument("source", type=Path, nargs="+")
    export.add_argument("directory", type=Path)
    export.add_argument("--split-long-pages", action="store_true")
    export.add_argument("--preserve-styles", action="store_true")
    export.add_argument("--pages", default="", help=message("cli.pages"))
    export.add_argument("--config", type=Path)
    export.add_argument("--layout-pages", default="", help=message("cli.layout_pages"))
    export.add_argument("--annotated", action="store_true", help=message("cli.annotated"))
    export.add_argument("--tier", choices=defaults.PARSING_TIERS, default=defaults.DEFAULT_TIER)
    export.add_argument("--batch-size", type=_page_number, default=defaults.PARSER_BATCH_SIZE)
    export.add_argument("--no-formulas", action="store_true")
    export.add_argument("--join-tables", action="store_true", help=message("cli.join_tables"))
    export.add_argument("--ocr-mode", choices=("auto", "txt", "ocr"), default="auto")
    export.add_argument("--no-images", action="store_true")
    prepare = commands.add_parser("pre-ingest", help=message("cli.pre_ingest"))
    prepare.add_argument("source", type=Path)
    prepare.add_argument("target", type=Path)
    prepare.add_argument("--pages", default="")
    prepare.add_argument("--config", type=Path)
    prepare.add_argument("--ocr-mode", choices=("auto", "txt", "ocr"), default="auto")
    prepare.add_argument("--tier", choices=defaults.PARSING_TIERS, default=defaults.DEFAULT_TIER)
    prepare.add_argument("--max-passage-chars", type=_page_number, default=defaults.PASSAGE_CHARACTERS)
    prepare.add_argument("--max-chunk-tokens", type=_page_number, default=defaults.EVIDENCE_TOKENS)
    prepare.add_argument("--no-graph", action="store_true", help=message("cli.no_graph"))
    prepare.add_argument("--layout-reviews", type=_page_number, default=0, help=message("cli.layout_reviews"))
    prepare.add_argument("--extract-triples", action="store_true", help="Extract source-backed relations using the configured VLLM")
    read = commands.add_parser("read", help=message("cli.read"))
    read.add_argument("directory", type=Path)
    read.add_argument("--offset", type=int, default=0)
    read.add_argument("--limit", type=_page_number, default=defaults.READ_CHARACTERS)
    read.add_argument("--context", type=int, default=0)
    read.add_argument("--image", type=Path, help=message("cli.image"))
    read.add_argument("--source", type=Path)
    choice = read.add_mutually_exclusive_group()
    choice.add_argument("--page", type=_page_number)
    convert = commands.add_parser("convert", help=message("cli.convert"))
    convert.add_argument("directory", type=Path)
    convert.add_argument("target", type=Path)
    convert.add_argument("--format", default="")
    for command in (convert, prepare):
        command.add_argument("--rag-tokenizer", type=Path, help=message("cli.rag_tokenizer"))
        command.add_argument("--rag-max-tokens", type=_page_number, help=message("cli.rag_max_tokens"))
        command.add_argument("--separator", default=SEPARATOR, help=message("cli.separator"))
        command.add_argument("--include-review", action="store_true", help=message("cli.include_review"))
        command.add_argument("--compact", action="store_true", help=message("cli.compact"))
    convert.add_argument("--source", type=Path)
    convert.add_argument("--layout", choices=["auto", "original", "reflow"], default="auto")
    serve = commands.add_parser("serve", help=message("cli.serve"))
    serve.add_argument("--port", type=_page_number, default=defaults.SERVICE_PORT)
    serve.add_argument("--config", type=Path)
    ui = commands.add_parser("gradio", help=message("cli.gradio"))
    ui.add_argument("--port", type=_page_number, default=defaults.UI_PORT)
    ui.add_argument("--config", type=Path)
    ui.add_argument("--book", type=Path, action="append", help=message("cli.book"))
    choice.add_argument("--locator")
    choice.add_argument("--search")
    render = commands.add_parser("render", help=message("cli.render"))
    render.add_argument("source", type=Path)
    render.add_argument("directory", type=Path)
    render.add_argument("pages", type=_page_number, nargs="+")
    scan = commands.add_parser("scan", help=message("cli.scan"))
    scan.add_argument("database", type=Path)
    scan.add_argument("directory", type=Path)
    scan.add_argument("--watch", type=_page_number, default=0, metavar="SECONDS")
    scan.add_argument("--force", action="store_true")
    scan.add_argument("--tier", choices=defaults.PARSING_TIERS, default=defaults.DEFAULT_TIER)
    scan.add_argument("--config", type=Path)
    search = commands.add_parser("search", help=message("cli.search"))
    search.add_argument("database", type=Path)
    search.add_argument("query", nargs="?")
    search.add_argument("--offset", type=int, default=0)
    search.add_argument("--limit", type=_page_number, default=defaults.SEARCH_RESULTS)
    doctor = commands.add_parser("doctor", help=message("cli.doctor"))
    doctor.add_argument("--config", type=Path)
    doctor.add_argument("--check-nuqta", action="store_true", help="Check the configured Nuqta service and model over HTTP")
    models = commands.add_parser("models", help="Download or inspect the pinned local models")
    models.add_argument("action", choices=("download", "status"))
    models.add_argument("--cache-dir", type=Path)
    models.add_argument("--offline", action="store_true", help="Use verified local model files only")
    for command in (extract, export, prepare):
        command.add_argument("--no-auto-models", action="store_true", help="Skip automatic model installation")
    docs = commands.add_parser("docs", help=message("cli.docs"))
    docs.add_argument("topic", nargs="?", default="index", choices=DOCUMENTATION_TOPICS)
    args = parser.parse_args()
    try:
        if args.operation == "docs":
            guide = documentation(args.topic)
            if hasattr(sys.stdout, "buffer"):
                sys.stdout.buffer.write(guide.encode("utf-8"))
            else:
                print(guide, end="")
            return
        chunking = None
        if getattr(args, "rag_tokenizer", None) or getattr(args, "rag_max_tokens", None):
            if not args.rag_tokenizer:
                parser.error(message("error.rag_max_tokens_requires_rag_tokenizer"))
            chunking = RagChunking(args.rag_tokenizer, args.rag_max_tokens or defaults.RAG_TOKENS)
        if getattr(args, "config", None) is not None and not args.config.is_file():
            parser.error(message("error.configuration_file_not_found_config", config=args.config))
        if args.operation == "models":
            from .models import download_models, model_status

            if args.action == "download":
                download_models(args.cache_dir, local_files_only=args.offline)
            result = {"ok": True, **model_status(args.cache_dir)}
        elif args.operation == "doctor":
            from .runtime import diagnostics

            result = {"ok": True, **diagnostics(args.config, check_nuqta=args.check_nuqta)}
        elif args.operation == "repair-arabic":
            changed = repair_arabic_pdf(args.source, args.output)
            result = {"ok": True, "changedMappings": changed, "output": str(args.output)}
        elif args.operation in {"scan", "search"}:
            from .library import Library

            if args.operation == "search" and not args.database.is_file():
                parser.error(message("error.index_does_not_exist"))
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

            reader = None
            if args.layout_reviews or args.extract_triples:
                from .runtime import load_pdf_runtime

                with use_pdf_runtime(args.config):
                    runtime = load_pdf_runtime()
                    if not runtime.vllm_enabled:
                        raise ValueError(message("error.vllm_disabled"))
                    reader = runtime.model_reader()
            doc = parse(args.source, page_range=args.pages, config=args.config, ocr_mode=args.ocr_mode,
                        tier=args.tier, vllm=reader, auto_models=not args.no_auto_models)
            evidence = doc.pre_ingest(
                vllm=reader,
                source=args.source,
                extract_triples=args.extract_triples,
                review_tables=bool(args.layout_reviews),
                max_table_reviews=args.layout_reviews,
                max_passage_chars=args.max_passage_chars,
                max_chunk_tokens=args.max_chunk_tokens,
                build_graph=not args.no_graph,
            )
            evidence.save(
                args.target,
                source_name=Path(args.source).name,
                separator=args.separator,
                detailed=not args.compact,
                include_review=args.include_review,
                chunking=chunking,
            )
            result = {"ok": True, "output": str(args.target), "quality_report": evidence.quality_report, "usage": evidence.usage}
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
                if fmt.lower().replace("-", "_") in RAG_FORMATS:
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
                    parser.error(message("error.image_reads_need_source_and_page"))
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
                    auto_models=not args.no_auto_models,
                    split_long_pages=args.split_long_pages,
                    preserve_styles=args.preserve_styles,
                )
                if args.annotated and (document.file_suffix != "pdf" or document.page_sources):
                    raise ValueError(message("error.annotations_require_an_unsplit_pdf"))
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
                    "usage": document.usage,
                    "needs_ocr": [page.page_idx + 1 for page in document.pages if page.status == "needs_ocr"],
                    "output": str(directory),
                }

            if len(args.source) == 1 and not args.source[0].is_dir():
                result = process(args.source[0], args.directory)
            else:
                files = [
                    file
                    for path in args.source
                    for file in (
                        sorted(f for f in path.iterdir() if f.is_file() and f.suffix[1:].lower() in INPUTS)
                        if path.is_dir()
                        else [path]
                    )
                ]
                if not files:
                    parser.error(message("error.no_supported_documents"))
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
                result = extract_pdf_document(args.source, args.max_pages, args.start_page, auto_models=not args.no_auto_models)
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
