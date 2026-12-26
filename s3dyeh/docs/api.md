# Python API reference

Import public entry points directly from `s3dyeh`. Use `s3dyeh docs customization` for configuration values and extension protocols.

## Input and parsing

| API | Purpose |
| --- | --- |
| `parse(source, **options)` | Parse a source path, bytes or binary stream into a `ParseResult`. |
| `download_models(cache_dir=None, local_files_only=False)` | Install or verify the pinned model bundle and return its runtime configuration path. |
| `model_status(cache_dir=None)` | Inspect the local model cache without network access. |
| `await parse_async(source, **options)` | Use the same parsing API without blocking the calling event loop. |
| `parse_many(paths, **options)` | Iterate over `(source, ParseResult or exception)` pairs. Individual failures are reported per source. |
| `DocumentParser(**options)` | Context-managed parser that reuses model sessions. `parse(source, **overrides)` accepts per-document changes. |
| `VLLM(provider=..., model=..., **options)` | Select a reusable text and image model adapter for parsing and pre-ingestion. |
| `VLLM.from_config(path)` | Construct the optional model from the same runtime configuration used for local assets. |
| `extract_pdf_document(path, max_pages=None, start_page=1)` | Low-level PDF extraction dictionary with units, coverage, page processing and parser versions. |
| `use_pdf_runtime(path)` | Context manager for runtime selection when using a low-level API. |
| `render_pdf_pages(path, pages, directory)` | Render physical PDF pages into separate images. |
| `repair_arabic_pdf(source, destination)` | Write a separate PDF with supported Arabic text-map repair. |

```python
from pathlib import Path
from s3dyeh import DocumentParser

with DocumentParser(tier="auto", ocr_mode="txt") as parser:
    result = parser.parse(Path("report.pdf"), page_range="1-5")
```

File paths and named streams supply a source basename. For bytes or an unnamed stream, pass `file_name="report.pdf"` if the original name is available. Unavailable names are recorded as `null` in JSON.

## Source-oriented objects

| Object | Main fields |
| --- | --- |
| `ParseResult` | `pages`, `total_pages`, `tables`, `images`, `charts`, `formulas`, `qr_codes`, `document_id`, `file_name`, `file_size_bytes`, `usage` |
| `Page` | `page_idx` (zero-based), `text`, `status`, `blocks`, `processing` |
| `Block` | `page_number` (one-based), `locator`, `bbox`, `text`, `kind`, `role`, `normalized_text` |
| `Table` | `cells`, `header_row_count`, `column_header_paths`, `cell_spans`, `value_boxes`, `requires_review`, `locator`, `bbox` |
| `Image` | `filename`, `width`, `height`, `data`, `role`, `bbox`, `locator` |

Bounding boxes on Python PDF source blocks use visible PDF points measured from the top-left. Structured JSON export uses normalized coordinates. Use physical page numbers and retain locators for retrieval or source audit.

## Export and inspect results

| Method | Return or effect |
| --- | --- |
| `result.markdown()` | Source Markdown as text |
| `result.metadata()` | Publication details, contents, file identity, extraction coverage, counts, and source references |
| `result.metadata_markdown()` | Document profile as Markdown with relative links to the export |
| `result.to_dict()` / `result.to_json()` | Portable middle JSON representation |
| `result.structured_content()` | Structured source content |
| `result.save(directory)` | Write a complete export to a new or empty directory |
| `result.save(writer)` | Deliver relative asset paths and bytes to a custom `DataWriter` |
| `result.render(target, **options)` | Render a result or saved artifact into a supported format |
| `ParseResult.load(directory)` / `ParseResult.from_zip(payload)` | Reopen an exported directory or ZIP bytes |
| `result.search(query)` | Source blocks with matching normalized text |
| `result.read(locator)` | Read a specific source block |
| `result.window(page=..., locator=..., query=..., limit=...)` | Read a bounded part of the saved result |
| `result.crop(source, locator, dpi=...)` | Source PNG crop with document-identity verification |

Pass `cell=(row, column)` to crop a positioned numeric cell by its zero-based table coordinates. Gradio's **Review** tab uses the existing statistical review plan, unverified OCR cells and table flags. It shows a source table crop when the cell position is unavailable.

The supported render names include `markdown`, `metadata_md`, `html`, `zip`, `docx`, `epub`, `pdf`, `latex_zip`, `structured_content`, `rag_md`, `pre_ingestion`, and `pre_ingestion_clean`. Markdown and HTML return text. Archive and file formats return bytes, and structured targets return structured data.

Directory and ZIP exports include `metadata.md`. To add descriptive PDF metadata, call `enrich_metadata(result, source)` after `parse` completes. The original PDF must match the extraction. The `nodes` argument selects `identity` (title, publisher and issue), `dates` (publication date, data period and copyright date), and `contents` (chapter and section references). The returned result can be rendered or saved with the existing export methods. Each call can add nodes to a previously enriched result.

The dates node reads printed evidence on title pages, covers and imprints. It distinguishes issue dates, data periods and copyright dates using nearby labels and visible datelines. Month names come from locale data. When both Hijri and Gregorian years are printed, it records the printed Gregorian value. An edition year can be refined by a more precise dateline. When a publication date or period is missing, or a cover supplies only a year, it uses the configured recognizer on eligible pages within the extraction range. It can crop a cover footer or the leading text of a scanned imprint. Two readings of the same physical page must agree on the field and date for an OCR value to be accepted. Use `ocr=False` for native text only. Fields with insufficient evidence are omitted.

For HTTP, submit a PDF with `POST /tasks` and wait for `GET /tasks/{key}` to return `ready`. Then request `POST /tasks/{key}/metadata?nodes=identity,dates,contents&format=md`. Use `format=json` for structured evidence. The SDK exposes the same operation as `client.metadata(key, nodes=("dates",), markdown=True)`. An extraction task can serve multiple metadata requests with different nodes.

The Markdown cites physical PDF pages for publication details. Structured fields retain the supporting text from both OCR readings when used. Printed page references for chapters and sections come from the document's contents and can differ from physical PDF pages.

The `metadata` field in `middle_json.json` and `structured_content.json` also carries extraction coverage, embedded PDF properties, and identifiers for automated imports. Its `document_id` is the SHA-256 of the original file and matches the evidence document ID. Keep locators with their originating export, since parsing options can change block boundaries. Page records map parsed pages to physical source pages, including when long pages are split.

Character and word counts use extracted text blocks and individual table cells on the parsed pages, excluding derived outline entries. Characters are Unicode code points. Words are whitespace-separated tokens containing a letter or number. Paragraph count measures body text blocks. Tables count individual source table parts, and images include charts. Use `ParseResult.load` and `enrich_metadata` with the original PDF to enrich a saved extraction.

## Evidence and retrieval

| API | Purpose |
| --- | --- |
| `result.pre_ingest(**options)` | Build a `PreIngestionDocument`, including source-derived facts and quality report |
| `evidence.retrieval_passages()` | Iterate over eligible passages in source order |
| `evidence.retrieval_dict()` | Clean JSON view for retrieval |
| `evidence.to_dict()` | Full evidence and audit data |
| `evidence.search(query)` | Search released evidence with source references |
| `evidence.search_facts(query)` | Locate eligible individual table facts by labels, periods and units |
| `evidence.compare(measure_id, by=..., filters=..., baseline=...)` | Compare observations across a source-backed dimension |
| `evidence.related_facts(fact_id, relation=..., rule=..., limit=...)` | Traverse released graph relationships |
| `evidence.rag_markdown(separator=..., detailed=..., chunking=...)` | Standalone, source-linked retrieval Markdown |
| `evidence.save(target, **options)` | Write new Markdown, JSON, or a full evidence directory |
| `RagChunking(tokenizer_path, max_tokens=..., prefix=..., merge=..., parallel_context=...)` | Local tokenizer-based final passage budget |
| `rag_markdown(data, **options)` | Render a saved evidence dictionary without reprocessing the PDF |

## Library and service

```python
from s3dyeh import Library

library = Library("documents.sqlite")
record = library.index("report.pdf", tier="auto")
document = library.get(record["ref"])
matches = library.search("revenue", limit=10)
```

`Library` retains document results in a local SQLite store. `Client` provides submission, polling, read, source image, and download operations for the local HTTP service. Start the optional service with `pip install 's3dyeh[server]'` and `s3dyeh serve --port 8765`. The optional graphical reader uses `s3dyeh gradio`.

`client.status(key)` and `GET /tasks/{key}` include `progress.completed` and `progress.total` for the selected pages. The total is `null` until the parser reports a page count. While final processing runs, all pages can be counted before the task becomes `ready`.

## Extension protocols

- `RegionReader.recognize(data: bytes, task: Literal["formula", "chart", "table"]) -> str | list[list[str]]` lets applications provide visual recognition.
- `DataWriter.write(relative_path: str, data: bytes) -> None` lets applications implement a custom output destination.
- `documentation(topic="index")` reads the documentation supplied inside the installed package. The command `s3dyeh docs` provides the same guides in the terminal.

Optional `generate(prompt: str) -> str` and `table_resolver(prompt: str) -> str` callbacks are explained in the [customization guide](customization.md).

Use `parse(source, vllm=model)` and `result.pre_ingest(vllm=model, source=source, extract_triples=True, review_tables=True)` to share one model instance across stages. You can choose the provider and model ID as described in the [VLLM guide](vllm.md). Usage metrics for all model tasks appear under `usage["vllm"]`.
