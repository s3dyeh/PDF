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

## Source-oriented objects

| Object | Main fields |
| --- | --- |
| `ParseResult` | `pages`, `total_pages`, `tables`, `images`, `charts`, `formulas`, `qr_codes`, `document_id`, `usage` |
| `Page` | `page_idx` (zero-based), `text`, `status`, `blocks`, `processing` |
| `Block` | `page_number` (one-based), `locator`, `bbox`, `text`, `kind`, `role`, `normalized_text` |
| `Table` | `cells`, `header_row_count`, `column_header_paths`, `cell_spans`, `value_boxes`, `requires_review`, `locator`, `bbox` |
| `Image` | `filename`, `width`, `height`, `data`, `role`, `bbox`, `locator` |

Bounding boxes on Python PDF source blocks use visible PDF points measured from the top-left. Structured JSON export uses normalized coordinates. Use physical page numbers and retain locators for retrieval or source audit.

## Export and inspect results

| Method | Return or effect |
| --- | --- |
| `result.markdown()` | Source Markdown as text |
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

The supported render names include `markdown`, `html`, `zip`, `docx`, `epub`, `pdf`, `latex_zip`, `structured_content`, `rag_md`, `pre_ingestion`, and `pre_ingestion_clean`. Return types depend on the target; Markdown and HTML are text, archive and file formats are bytes, and structured targets return structured data.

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

## Extension protocols

- `RegionReader.recognize(data: bytes, task: Literal["formula", "chart", "table"]) -> str | list[list[str]]` lets applications provide visual recognition.
- `DataWriter.write(relative_path: str, data: bytes) -> None` lets applications implement a custom output destination.
- `documentation(topic="index")` reads the documentation supplied inside the installed package. The command `s3dyeh docs` provides the same guides in the terminal.

Optional `generate(prompt: str) -> str` and `table_resolver(prompt: str) -> str` callbacks are explained in the [customization guide](customization.md).

Use `parse(source, vllm=model)` and `result.pre_ingest(vllm=model, source=source, extract_triples=True, review_tables=True)` to share one model instance across stages. You can choose the provider and model ID as described in the [VLLM guide](vllm.md). Usage metrics for all model tasks appear under `usage["vllm"]`.
