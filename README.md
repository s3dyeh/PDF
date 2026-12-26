# S3DYEH

**Local document parsing, Arabic and English OCR, structured table extraction, and source-grounded data for RAG.**

[![PyPI](https://img.shields.io/pypi/v/s3dyeh)](https://pypi.org/project/s3dyeh/) [![Python](https://img.shields.io/pypi/pyversions/s3dyeh)](https://pypi.org/project/s3dyeh/) [![Model](https://img.shields.io/badge/Hugging%20Face-Table%20Structure%20V6-FFD21E)](https://huggingface.co/s3dyeh/table-structure-v6) [![License](https://img.shields.io/badge/engine%20license-MIT-blue)](https://github.com/s3dyeh/PDF/blob/main/s3dyeh/LICENSE)

S3DYEH turns born-digital PDFs, scanned documents, and structured files into readable text, tables, figures, and auditable statistical evidence. It is designed for reports, yearbooks, official statistics, bilingual publications, and retrieval pipelines that need to preserve the relationship between a value and its original source.

> مكتبة Python لاستخراج النصوص والجداول والبيانات الإحصائية من المستندات العربية والإنجليزية، مع ربط النتائج بمصادرها الأصلية ودعم معالجة المستندات محليًا.

[Installation](https://github.com/s3dyeh/PDF#installation) · [Quick start](https://github.com/s3dyeh/PDF#quick-start) · [Features](https://github.com/s3dyeh/PDF#features) · [RAG and statistical evidence](https://github.com/s3dyeh/PDF#rag-and-statistical-evidence) · [Benchmarks](https://github.com/s3dyeh/PDF#benchmarks) · [Documentation](https://github.com/s3dyeh/PDF#documentation)

## Installation

Python 3.11–3.14.

```bash
pip install s3dyeh
```

The first model-enabled PDF parse automatically downloads approximately **290 MB** of pinned model assets from Hugging Face. Each file is verified against its SHA-256 checksum and cached on disk. Subsequent runs can work offline. No Hugging Face account, API key, GPU, or manual model setup is required for the default local pipeline.

These commands download and verify the models before parsing.

```bash
s3dyeh models download
s3dyeh doctor
```

## Quick start

```python
from s3dyeh import parse

result = parse("report.pdf")
print(result.markdown())

for table in result.tables:
    print(table.column_header_paths)
    for row in table.cells:
        print(row)

result.save("report-export")
```

The export writes Markdown, HTML, structured JSON, CSV tables, available previews, and `metadata.md` with a file and content summary. Request descriptive PDF metadata after extraction with `enrich_metadata`. Its `identity`, `dates`, and `contents` nodes can run together or separately. The dates node can OCR eligible cover and imprint pages and cite the physical PDF pages. Save the enriched result to export the descriptive metadata alongside the extracted content.

```python
from s3dyeh import enrich_metadata

enriched = enrich_metadata(result, "report.pdf", nodes=("identity", "dates", "contents"))
print(enriched.metadata_markdown())
```

Use `result.metadata()` for the full metadata dictionary, including publication sources, extraction coverage, and graph identifiers. Join records to the evidence graph with `document_id`. Counts describe the pages included in the parse.

You can try the library without providing your own PDF. The package includes a synthetic report and runnable examples.

```bash
python -m s3dyeh.examples.quickstart
python -m s3dyeh.examples.rag --max-tokens 128
```

## Features

| Capability | What S3DYEH provides |
| --- | --- |
| **Arabic and English parsing** | Bilingual text, right-to-left reading order, Arabic glyph and text-map recovery, Unicode and digit normalization |
| **PDF layout and OCR** | Native PDF text, document layout detection, scanned-page OCR, page rotation and multi-column reading |
| **Table extraction** | Ruled and borderless tables, merged cells, multi-level and bilingual headers, continued tables, rotated labels, numeric alignment and source cell boxes |
| **Figures and charts** | Images, captions, formulas, QR codes, supported chart values and source-backed chart–table reconciliation |
| **Source traceability** | Physical and printed page references where available, bounding boxes, stable locators, source crops, and source identity verification |
| **Statistical evidence** | Original cell text, normalized values, units, periods, dimensions, arithmetic checks, review states, and source citations |
| **Document hierarchy** | Source-supported chapter and section paths, parent IDs, and linked table records across pages, including records requiring review |
| **RAG preparation** | Released evidence passages, row-level table facts, retrieval-ready Markdown and JSON, search, chunking, and a local knowledge graph |
| **Flexible integration** | Python, async and batch APIs, CLI, local SQLite document library, optional HTTP service, and browser-based Gradio reader |
| **Local inference** | ONNX Runtime on CPU by default, automatic checksum-verified model caching, configurable runtime, and optional visual or language-model providers |

### Supported inputs and outputs

| | Formats |
| --- | --- |
| Primary input | PDF, including scanned and born-digital documents |
| Images | PNG, JPEG, WebP, GIF, BMP, TIFF, JP2 |
| Office and e-books | DOCX, PPTX, XLSX, ODT, ODS, ODP, EPUB, OFD |
| Text and web | TXT, Markdown, CSV, TSV, HTML, MHTML |
| Legacy documents | DOC, PPT, XLS, RTF. Install `s3dyeh[legacy]` for optional legacy readers. |
| Export | Markdown, HTML, structured JSON, CSV assets, ZIP, DOCX, EPUB, PDF, LaTeX ZIP, RAG Markdown, and full or retrieval-ready evidence JSON |

Other document formats use their own structured readers. Layout and OCR capabilities depend on the input type and parsing mode.

## Work with PDF pages and tables

### Select pages and parsing behavior

```python
from s3dyeh import parse

result = parse(
    "report.pdf",
    page_range="2,4-6",
    tier="auto",
    ocr_mode="auto",
    preserve_styles=True,
)

for page in result.pages:
    print(page.page_idx + 1, page.status, page.processing)
```

Page ranges use one-based physical page numbers. The Python `page_idx` is zero-based. Use `ocr_mode="txt"` for native text or `ocr_mode="ocr"` to force the configured OCR backend.

### Arabic book OCR with Nuqta 4B

Configure a running Nuqta 4B multimodal service on your network or an external host in the PDF runtime JSON. The service keeps the model in memory and accepts OpenAI-compatible chat completions with images. Native PDF text, LayoutV4 and the V6 table structure model handle digital documents. Nuqta supplies OCR for scanned pages and VLLM can review complex native artwork.

```json
{
  "apiBase": "https://ocr.example.com/v1",
  "apiDialect": "llama.cpp",
  "apiKeyEnv": "NUQTA_API_KEY",
  "modelId": "nuqta-arabic-ocr-4b",
  "revision": "4b464825e9cd34d0a03de04d9905136f8f3d0401:Q4_K_M:mmproj-f16",
  "checkSlots": false,
  "timeout": 600,
  "cacheDirectory": "/tmp/s3dyeh-nuqta-cache"
}
```

Place this object under `ocr.arabicBook` in the existing runtime configuration. Set the exact service model identifier and the deployed model revision. Provide the optional bearer token through the environment variable named by `apiKeyEnv`. Use `apiDialect: "llama.cpp"` with llama-server or `apiDialect: "vllm"` with the vLLM OpenAI-compatible server. Enable `checkSlots` for a llama-server that exposes its slot endpoint. The local CLI backend can be configured explicitly with `executable`, `model` and `visionProjection`. Production setup is described in [deploy/UPDATE.md](deploy/UPDATE.md).

For scanned tables, local geometry establishes rows, columns and merged cells. Nuqta reads groups of occupied cells in bounded structured requests, including a grouped retry for incomplete or suspicious values. The library retains the original cell positions and flags unresolved values. The optional `ocr.arabicBook.tableCells` setting defaults to `true` for additional table review. A completed OCR cache is keyed by the source pixels, model revision and decoding mode.

To check the remote model and authentication without uploading a document, run `s3dyeh doctor --config config.json --check-nuqta` and inspect `arabic_book.service_available`.

| Tier | Processing policy |
| --- | --- |
| `auto` (default) | Routes individual pages through available stages according to the source evidence |
| `flash` | Lightweight, native-first reading with local OCR when configured and needed |
| `basic` | Local extraction with configured layout and table structure detection |
| `standard` | Layout analysis and eligible visual review for complex regions |
| `advanced` | Additional high-resolution layout and eligible visual review |

### Inspect a table and trace it to the original page

```python
from pathlib import Path
from s3dyeh import parse

result = parse("report.pdf")
for table in result.tables:
    print(table.page_number, table.locator, table.bbox)
    print(table.cells)
    print(table.column_header_paths, table.cell_spans)
    print(table.value_boxes, table.requires_review)

if result.tables:
    table = result.tables[0]
    Path("table-source.png").write_bytes(
        result.crop("report.pdf", table.locator)
    )
```

PDF block bounding boxes use visible PDF points from the top-left. Structured JSON exports use normalized coordinates. The source crop verifies that the provided PDF matches the parsed document identity.

## RAG and statistical evidence

Prepare source-grounded data for retrieval, analysis, or indexing after extraction.

```python
import json
from pathlib import Path
from s3dyeh import parse

result = parse("report.pdf")
evidence = result.pre_ingest(languages=("ar", "en"))

# Numeric facts available for retrieval, with source citations.
for fact in evidence.search_facts("annual revenue"):
    print(fact["embedding_text"])
    print(fact.get("normalized_value"), fact["citation"])

# Chapter/section context and review state for each table.
for table in evidence.tables:
    print(table.get("section_path", []), table.get("parent_id"))
    print(table.get("requires_review", False))

# Use released evidence in your retrieval pipeline.
for passage in evidence.retrieval_passages():
    print(passage["text"])

# Full audit, retrieval-ready JSON and standalone RAG Markdown.
evidence.save("evidence.json")
Path("retrieval.json").write_text(
    json.dumps(evidence.retrieval_dict(), ensure_ascii=False, indent=2),
    encoding="utf-8",
)
Path("report.rag.md").write_text(evidence.rag_markdown(), encoding="utf-8")
print(evidence.quality_report)
```

The evidence layer retains literal values, source coordinates and review information. It assigns chapter and section context when supported by bookmarks, printed contents or local headings. When context cannot be established, records retain the available document-level parent. Tables requiring review remain available in the full audit and eligible, released evidence is available through `retrieval_passages()` and `retrieval_dict()`.

Use `evidence.compare()` to compare observations across a source-backed dimension, `evidence.related_facts()` to traverse graph relationships, and `RagChunking` to apply a local tokenizer budget to RAG Markdown. See the [Python API reference](https://github.com/s3dyeh/PDF/blob/main/s3dyeh/docs/api.md).

## More examples

### Export and reopen a parsed document

```python
from pathlib import Path
from s3dyeh import ParseResult, parse

result = parse("report.pdf")
result.save("report-export")

saved = ParseResult.load("report-export")
Path("report.docx").write_bytes(saved.render("docx"))
Path("report.html").write_text(saved.render("html"), encoding="utf-8")

for block in saved.search("revenue"):
    print(block.page_number, block.locator, block.text)
```

### Reuse a parser for several documents

```python
from s3dyeh import DocumentParser

with DocumentParser(tier="auto", ocr_mode="auto") as parser:
    annual = parser.parse("annual.pdf")
    monthly = parser.parse("monthly.pdf", page_range="1-5")
```

Use `parse_many(paths)` for per-file results and errors, or `await parse_async(source)` in an asynchronous application.

### Index a collection locally

```python
from s3dyeh import Library

library = Library("documents.sqlite")
record = library.index("report.pdf")
result = library.get(record["ref"])
for match in library.search("revenue", limit=10):
    print(match)
```

## Command line and applications

```bash
# Export text, tables and structured content
s3dyeh export report.pdf report-export --pages 1-5

# Build evidence JSON
s3dyeh pre-ingest report.pdf evidence.json

# Render a saved export without running extraction again
s3dyeh convert report-export report.docx --format docx

# Explore all available commands
s3dyeh --help
```

### Optional integrations

| Extra | Installation | Usage |
| --- | --- | --- |
| Gradio reader | `pip install "s3dyeh[gradio]"` | `s3dyeh gradio` |
| Local HTTP service | `pip install "s3dyeh[server]"` | `s3dyeh serve --port 8765` |
| Legacy document readers | `pip install "s3dyeh[legacy]"` | Use `parse()` for supported legacy formats |
| VLLM adapter | `pip install "s3dyeh[vllm]"` | Configure an optional provider for visual review and evidence relations |

The `Client` class exposes access to the local service. VLLM is opt-in and configurable for providers such as OpenAI, Gemini, Anthropic, and Ollama. A configured external provider may receive selected document content for requested tasks. See the [VLLM integration guide](https://github.com/s3dyeh/PDF/blob/main/s3dyeh/docs/vllm.md).

## Models, offline use and privacy

| Asset | Source |
| --- | --- |
| Table structure V6 | [s3dyeh/table-structure-v6](https://huggingface.co/s3dyeh/table-structure-v6) |
| PP-DocLayoutV4 and text detection | [MinerU ONNX models](https://huggingface.co/opendatalab/MinerU-4.5_models_onnx) |
| Arabic text recognition | [PaddlePaddle Arabic PP-OCRv5](https://huggingface.co/PaddlePaddle/arabic_PP-OCRv5_mobile_rec_onnx) |
| Arabic and English Tesseract data | [lm-kit/tessdata-best](https://huggingface.co/lm-kit/tessdata-best) |

Model files are pinned by repository revision, size and SHA-256 in the [model manifest](https://github.com/s3dyeh/PDF/blob/main/s3dyeh/resources/models.json). The default cache is `~/.cache/s3dyeh`. It can be inspected from Python.

```python
from s3dyeh import download_models, model_status

config_path = download_models()
print(model_status()["ready"])
```

| Setting | Effect |
| --- | --- |
| `S3DYEH_MODEL_CACHE` | Choose a different local cache directory |
| `S3DYEH_AUTO_DOWNLOAD=0` | Use only the already verified bundle |
| `S3DYEH_PDF_LANGUAGE=ar` or `en` | Choose the library interface language |
| `parse(..., auto_models=False)` | Disable automatic model provisioning for one call |
| `parse(..., config=Path("models.json"))` | Use an explicit runtime configuration |

For a fully offline, native-text PDF operation without model provisioning, use `parse("report.pdf", tier="flash", ocr_mode="txt", auto_models=False)`. For default local processing, only public model files are downloaded and the content of your document stays on your machine.


## Documentation

- [Python API reference](https://github.com/s3dyeh/PDF/blob/main/s3dyeh/docs/api.md)
- [Library processing flow](https://github.com/s3dyeh/PDF/blob/main/s3dyeh/docs/flow.md)
- [شرح مسار المكتبة بالعربية](https://github.com/s3dyeh/PDF/blob/main/s3dyeh/docs/flow-ar.md)
- [Customization and extraction policy](https://github.com/s3dyeh/PDF/blob/main/s3dyeh/docs/customization.md)
- [VLLM integration](https://github.com/s3dyeh/PDF/blob/main/s3dyeh/docs/vllm.md)
- [Runnable examples](https://github.com/s3dyeh/PDF/blob/main/s3dyeh/examples/README.md)
- [Benchmark report](https://github.com/s3dyeh/PDF/blob/main/s3dyeh/docs/benchmarks.md)

Guides and examples are shipped with the Python package. Run `s3dyeh docs`, `s3dyeh docs benchmarks`, or import `documentation("api")` to read them offline.

## Contributing and licensing

Source and issue tracker are available at [github.com/s3dyeh/PDF](https://github.com/s3dyeh/PDF). To work from source, clone the repository and run `python -m pip install -e .`.

The engine is distributed under the [MIT License](https://github.com/s3dyeh/PDF/blob/main/s3dyeh/LICENSE). Bundled Amiri fonts use the [SIL Open Font License 1.1](https://github.com/s3dyeh/PDF/blob/main/s3dyeh/OFL.txt). Consult the [PP-DocLayoutV4 Apache 2.0 license](https://github.com/s3dyeh/PDF/blob/main/s3dyeh/PP-DocLayoutV4-LICENSE) and the upstream model repositories for their respective asset licensing and attribution.
