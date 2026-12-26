# How S3DYEH works

## From a document to a parse result

The main entry point is `parse()`. It processes each selected page in physical order, records its processing decisions, and returns a `ParseResult` with structured blocks, source locators, tables, images, QR codes, formula blocks, and usage information.

```mermaid
flowchart TD
    A[File path, bytes, binary stream] --> B[Identify format and source SHA-256]
    B --> C{Document format}
    C -->|Office, HTML, text and other native formats| D[Read text, tables and images from the format]
    C -->|PDF or raster image| E[Prepare pages and select page ranges]
    E --> F[Read embedded text, glyphs and drawing geometry]
    F --> G{OCR needed and enabled?}
    G -->|Yes| H[Local OCR and recovery]
    G -->|No| I[Native evidence]
    H --> I
    I --> J{Layout selected and model available?}
    J -->|Yes| K[PP-DocLayoutV4 regions and reading order]
    J -->|No| L[Native page geometry]
    K --> M[Assemble text, tables, figures and locations]
    L --> M
    M --> N[Table Structure V6 and source numeric alignment, when configured]
    N --> O[Validate table structure and source evidence]
    O --> P{Optional visual review needed and enabled?}
    P -->|Yes| Q[Call the configured VLLM for eligible image tasks]
    P -->|No| R[ParseResult with review status]
    Q --> R
    D --> R
    R --> S[Markdown, HTML, JSON, CSV tables, ZIP and other exports]
    R --> T[pre_ingest]
    T --> U[Released passages, facts, citations, graph and quality report]
    U --> V[RAG Markdown or retrieval JSON]
```

### 1. Input and page selection

The parser accepts a path, bytes, or a binary stream. It records a SHA-256 source identity. Native Office documents, HTML and text use format-specific readers. PDF and raster inputs enter the PDF page pipeline. `page_range` selects physical pages using one-based page numbers; `Page.page_idx` remains zero-based in Python. Optional long-page splitting records the original page mapping in `page_sources`.

### 2. Native extraction and Arabic repair

When a PDF has usable embedded text, S3DYEH reads the original text layer and drawing geometry. Arabic font-map and bidirectional-text recovery help restore damaged or disordered text. It keeps source page numbers and bounding boxes. The original input file is preserved. Explicit `repair_arabic_pdf()` writes a separate repaired copy.

### 3. Page routing and OCR

`ocr_mode` controls recognition policy independently of `tier`.

| OCR mode | Effect |
| --- | --- |
| `txt` | Read native PDF text without running OCR |
| `auto` | Detect scan, mixed or damaged-text pages and use configured local OCR when needed |
| `ocr` | Force the configured local OCR reader; native table recovery is skipped |

The automatic policy uses `flash`, `basic`, `standard` and `advanced` stages on individual pages. Simple pages may finish immediately. The parser can advance to layout or selective visual review when configured and required. Pages with missing evidence remain identifiable in the result. The chosen route, stage path and reasons are stored in `Page.processing`. Read the [customization guide](customization.md) to control tiers, models and callbacks.

Use embedded text for a digital PDF or force the configured recognizer for an Arabic scan.

```python
from pathlib import Path
from s3dyeh import parse

digital = parse("report.pdf", ocr_mode="txt")
scan = parse("arabic-scan.pdf", ocr_mode="ocr", config=Path("models.json"))
```

The second example expects a runtime that configures an Arabic recognizer. Use `ocr_mode="auto"` for mixed documents so each page can follow its own route.

### 4. Layout and table reconstruction

PP-DocLayoutV4 detects page regions such as text, tables, titles, figures and formulas, and supplies reading-order relations. It runs when the page is selected for visual layout and the appropriate local assets are configured. Native PDF geometry still provides evidence for reading order and tables.

The default Table Structure V6 backend proposes grid boundaries and merged cells. The native PDF rules, text/glyph positions, numeric baselines and printed values refine those proposals. Its source-evidence checks govern which replacement grids are accepted. Numeric cells retain the source measurements and their locations when available. `Table.cells`, `column_header_paths`, `cell_spans`, and `value_boxes` expose the resulting structure.

### 5. Verification and optional review

Pages and tables undergo local validation, including supported statistical relationships and chart-to-table reconciliation when image analysis is enabled. Ambiguous tables and figures can carry review flags. When an authorized `RegionReader` or VLLM is configured, selected crops can be reviewed, and proposed readings are checked against source evidence. Some pages can receive additional layout tiling for a more detailed pass. The parser records failures and unresolved targets in its processing or usage data.

### 6. The `ParseResult` contract

The result contains source-oriented blocks. Text, tables, images, charts, formulas and QR codes are available through the result and its pages. You can search text, reopen saved results, render independent output formats, or request a source crop by locator for an audit. The content may require review; use the evidence layer below to determine which passages are eligible for retrieval.

## From parsing to RAG

```mermaid
flowchart LR
    A[ParseResult] --> B[pre_ingest]
    B --> C[Sections and source passages]
    B --> D[Labelled table facts and coordinates]
    B --> E[Optional VLLM relations and table layout decisions]
    C --> F[Evidence checks and release policy]
    D --> F
    E --> F
    F --> G[Released retrieval passages]
    F --> H[Audit report and held evidence]
    G --> I[Local graph and evidence index]
    G --> J[Custom chunks and RAG Markdown]
    J --> K[Application retriever or vector index]
```

`pre_ingest()` creates a `PreIngestionDocument`. It derives section paths, source passages, sentences, numeric table facts, citations, comparison evidence and an optional graph and index. It checks supported numeric contexts and flags unresolved evidence. An optional `generate` callable can produce relation candidates. An optional `table_resolver` can select among locally supplied layout alternatives. The library records decisions and validates supplied references.

Every table record receives a `parent_id` in the document hierarchy, including records marked `requires_review`. The `section_path` identifies the enclosing chapter and section where the source establishes them. The `sections` collection stores stable identifiers and parent relationships. PDF bookmarks are preferred, then printed contents linked to consecutive visible folios. Repeated margin numbers such as footnote markers are resolved against neighboring folio sequences. An isolated gap can inherit a section when verified surrounding pages establish the same context or an unambiguous position. A printed page number is recorded only when supported by visible source evidence. Imported headings also continue across consecutive pages when an outline is unavailable.

Navigation tables outside numbered chapters use their observed semantic headings, such as Contents, Chapter Index, and Explanation of Symbols. A genuinely unsectioned document, or an unresolved boundary, retains the document itself as the table's parent and an empty section path. Review status still governs retrieval, row chunks and factual graph evidence independently of structural membership.

Use `evidence.retrieval_passages()` or `evidence.retrieval_dict()` for released evidence. Use `evidence.to_dict()` for the complete audit, including held records, and `evidence.quality_report` for coverage and review statistics. RAG Markdown preserves page and row context, labels, units and source references. A caller can choose a custom separator, compact or detailed mode, estimated chunk budget, and exact local tokenizer limits.

S3DYEH supplies document evidence and a local lookup index. The application is responsible for embedding the exported passages, persisting them in its chosen retrieval engine, and generating answers from retrieved evidence.

## Alternative interface for ingestion workers

`extract_pdf_document(path, max_pages=None, start_page=1)` exposes a low-level native PDF contract. It returns a dictionary containing source units, the selected-page coverage, processing records, and parser versions. It uses the same configured native recovery and trained table backend. Wrap the call in `use_pdf_runtime(config_path)` to select model assets. This interface is suitable for extraction workers that checkpoint physical page ranges and manage ingestion separately.

```python
from pathlib import Path
from s3dyeh import extract_pdf_document, use_pdf_runtime

with use_pdf_runtime(Path("models.json")):
    result = extract_pdf_document(Path("report.pdf"), start_page=1, max_pages=10)
    print(result["ok"], result["coverage"])
```

Use `parse()` for the full page, export and evidence APIs. Inspect the [Python API](api.md) and the [runnable examples](../examples/README.md) for concrete integration patterns.

## Routing, precision and review decisions

| Decision | Evidence and outcome |
| --- | --- |
| Is a page blank? | An empty structural page receives the blank route. Configured blank-page recovery can validate visually blank pages. |
| Is native text usable? | PDF words, glyph maps, visible positions and printed drawing evidence determine whether native extraction is sufficient. |
| Is additional OCR necessary? | Scan detection, mixed raster panels and damaged text identify recovery targets. With local assets enabled, candidate OCR is checked against layout, content and numeric evidence. |
| Does the page require a layout pass? | Complex drawing regions, rotation, overlapping blocks, narrow columns, formulas or ambiguous reading order can trigger PP-DocLayoutV4. Explicit layout selections also control inference. |
| Can table structure be recovered? | Native lines and positioned words establish candidate rows and columns. Table Structure V6 proposes grid and spanning cells. Source geometry, exact numeric evidence, header correspondence and cell assignment checks determine which structures are retained. |
| Should the model read a region or page? | The same configured VLLM receives a selected PNG crop or eligible page context. Local verification compares proposed readings against evidence. Candidate uncertainty and failures remain visible. |
| Is evidence eligible for retrieval? | Table hierarchy, labels, arithmetic consistency, repeated series, source references and quality checks gate individual cells and passages. A problematic row or column can be withheld while unrelated evidence is retained. |

### Data contracts through the pipeline

| Intermediate data | Carries |
| --- | --- |
| Native units | Physical page, visible coordinates, literal text, source extraction method and table evidence |
| Page processing | Route, tier path, reasons, OCR attempts, layout inference counts and unresolved issues |
| Parse result | Ordered source blocks, literal cells, column paths, merged spans, figures, formulas, source identity and visual review records |
| Full evidence | Original tables and values, source passages, sentences, optional relations, context, graph, analytics, semantic candidates and quality report |
| Released evidence | Retrieval passages, cell facts and context that satisfy applicable eligibility checks, with source citations |
| RAG output | Chunk text, token budget, contextual labels, citations and supported numeric relationships |

The optional VLLM can be selected per parse and reused during pre-ingestion. Its provider may be OpenAI, Gemini, Anthropic, Ollama or another supported adapter. Local ONNX inference stays under the runtime's `local` section and does not depend on the selected external model. See [VLLM integration](vllm.md) for model selection and the unified call report.

### Observe the actual route on your own document

```python
from s3dyeh import parse

doc = parse("report.pdf", tier="auto", vllm=False)
for item in doc.usage["details"]:
    print(item["source_page"], item["status"], item["tier_path"])
    print(item["tier_reasons"], item["ocr_calls"], item["vllm_calls"])

evidence = doc.pre_ingest()
print(evidence.quality_report)
print(evidence.usage["vllm"])
```

Inspect the physical source pages and use bounded `page_range` requests to investigate missing coverage. Use `DocumentParser` to reuse loaded sessions during repeated extraction. The exported usage record omits elapsed wall-clock time to keep reproducible archives stable.
