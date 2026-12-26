# Customize S3DYEH

S3DYEH exposes independent controls for parsing, runtime model assets, evidence preparation, output delivery, and application integration. You can select options on each call or reuse a parser configured for a collection of documents.

## 1. Choose parsing behavior

```python
from pathlib import Path
from s3dyeh import DocumentParser

with DocumentParser(
    config=Path("models.json"),
    tier="auto",
    ocr_mode="auto",
    batch_size=10,
    image_analysis=True,
    formula_enable=True,
) as parser:
    first = parser.parse("annual.pdf", page_range="1-10")
    second = parser.parse("monthly.pdf", page_range="2,4-6", preserve_styles=True)
```

`DocumentParser` keeps loaded model sessions available across calls and closes them on exiting the context. Its `parse()` method accepts overrides with the same names as the function `s3dyeh.parse()`.

| Argument | Default | Customization |
| --- | --- | --- |
| `file_suffix` | Inferred | Specify input format for anonymous streams and bytes, such as `"docx"` |
| `page_range` | All pages | Select physical pages, such as `"2,4-6"` or `"r3-r1"` |
| `tier` | `"auto"` | Set `"flash"`, `"basic"`, `"standard"`, or `"advanced"` explicitly |
| `ocr_mode` | `"auto"` | Use `"txt"` for native-only text or `"ocr"` for configured forced local OCR |
| `layout_pages` | Tier-dependent | Use `"auto"` or a physical page range to control layout inference |
| `image_analysis` | `True` | Include figure, chart and visual analysis; set `False` for text and table tasks |
| `formula_enable` | `True` | Enable formula processing when the selected route supports it |
| `preserve_styles` | `False` | Preserve supported text style information |
| `split_long_pages` | `False` | Allow the library to split long pages and keep their source mapping |
| `batch_size` | `20` | Set pages per native extraction batch |
| `config` | Automatic local model bundle | Pass a runtime JSON path to override automatic model provisioning |
| `auto_models` | `True` | Set `False` to disable automatic model provisioning for this call |
| `vllm` | `None` | Reuse one VLLM adapter or custom reader, or pass `False` to disable configured model requests |
| `on_progress` | `None` | Receive `(completed, total)` during page reading |
| `on_vision_progress` | `None` | Receive progress during a separate visual review |

### Parsing tiers

| Tier | Behavior |
| --- | --- |
| `flash` | Native-first reading with local OCR when configured and needed; lightweight automatic layout policy |
| `basic` | Local parsing with configured layout and structure detection |
| `standard` | Configured layout and visual review for supported complex regions |
| `advanced` | Configured layout plus higher-resolution tiles and additional eligible review |
| `auto` | Routes each page through appropriate available stages and stops when its evidence is sufficient |

`standard` and `advanced` require layout assets. When image analysis invokes a visual reader, provide `vllm` or enable VLLM as appropriate. With `ocr_mode="ocr"`, provide configured local OCR assets. Native PDF parsing can work without a model configuration.

### Extraction heuristics and constants

The parser chooses recovery methods from evidence in the current page, including printed words, glyph outlines, ruling lines, repeated period headings, numeric alignment, and independently verified totals. Recovery methods cover recurring layouts such as monthly and quarterly tables, missing column dividers, multi-level headings, side-by-side panels, and comparisons between printed values. These methods apply wherever the required evidence is present.

Shared defaults and representation constants live in `s3dyeh/defaults.py`. Method-specific tolerances and evidence minima are named next to the extraction routines that use them. Names distinguish units where applicable, including PDF points, pixels, font-relative distances, ratios, counts, and timeouts. Model class identifiers, Unicode ranges, coordinate tuple lengths, and file-format field widths follow their respective representation contracts.

Public parsing arguments and runtime configuration control the supported user-facing settings. Internal evidence thresholds are intentionally maintained with their algorithms because changing a threshold can affect recognition and verification. Changes to these thresholds should be tested against different document layouts and compared with the existing extraction corpus, including cell values, source positions, review status, and extracted evidence.

#### Required constants and guarded layout cases

| Area | Required values or layout conditions | Reason |
| --- | --- | --- |
| PDF and image coordinates | Four bounding-box coordinates, coordinate scale `1000`, 8-bit RGB with three channels, quarter-turn and three-quarter-turn PDF rotations | These describe the coordinate and color representations used by page readers, rendering, and review schemas. All consumers use the shared representation constants in `defaults.py`. |
| Unicode and TrueType | Unicode replacement character `U+FFFD`, supported Arabic presentation-form ranges, the Basic Multilingual Plane boundary, and minimum `head` and `maxp` table sizes | Glyph recovery needs to recognize unknown code points, distinguish compatible joining forms, and verify that a font contains the fields required to read an outline. The exact Arabic subset ranges also limit ambiguous Arabic/Persian/Urdu glyph matching. See `annual_series.py`, `arabic_copy.py`, and `printed_text.py`. |
| Layout and table models | PP-DocLayoutV4 returns six tensors. The decoder consumes five, with ten values per detection row (class, score, four coordinate pairs). Detection and query tensors are rank two and relation tensors are rank three. Table Transformer class IDs follow its six-class output contract. | Model output structure must be validated before accessing arrays. See `layout_v4.py` and `table_geometry.py`. |
| Comparison cards and paired charts | Two periods or colored series, with a matching printed legend, values, and source positions. One supported comparison-card table contains three rows and three columns, including its header. | These checks establish a complete comparison and prevent unrelated bars or values from being combined. See `infographics.py`, `positioned_visual.py`, `visual_comparisons.py`, and `table_completeness.py`. |
| Periodic and annual tables | Monthly, quarterly, paired-year, and repeated-year headings have their own required row and column structures. A paired-year table has two header rows and four printed numeric values per body row when recovering a missing divider. | The heading structure identifies the recovery method. Repeated periods and matching source numbers must independently confirm the reconstructed table. See `monthly_tables.py`, `positioned_tables.py`, `annual_series.py`, and `tables.py`. |
| Ruled and segmented tables | A merged header can cover a total followed by two share/count pairs (five columns). A two-column grid has three cut boundaries. A missing divider can be recovered from a two-column span. | These are specific geometry patterns that may occur in any document. The recovery routines also require ruling lines, compatible labels, or matching source values. See `ruled_tables.py`, `segmented_tables.py`, and `tables.py`. |
| Bilingual and hierarchical tables | Two translated labels, a three-column translated-heading pattern (English, Arabic, value), repeated section headings, and merged-label spans | These distinguish bilingual labels from measures and avoid assigning duplicate labels or totals to numeric columns. See `analytics.py`, `pre_ingestion.py`, `hierarchy.py`, and `table_sections.py`. |
| OCR and evidence verification | Two independent DPI readings for OCR consensus, minimum counts of matching native tokens, supported axes and repeated labels | The recovery path requires enough independently observed evidence before adding or replacing values. The evidence minima belong to the relevant method. See `scan.py`, `table_structure.py`, `review_resolution.py`, and `statistical_checks.py`. |
| Statistical and retrieval output | Minimum rows, distinct periods, and sibling values for comparisons, totals, and retrieval grids | A comparison or relationship needs sufficient members and consistent source dimensions. See `comparison.py`, `rag_grids.py`, `rag_markdown.py`, and `semantic_links.py`. |

Named limits that happen to have the same numeric value may represent independent decisions. Keep each evidence requirement with its method unless both uses describe the same representation or the same validation rule. Ordinary arithmetic identities, array indices, tuple positions, and regular-expression syntax retain their usual literal notation.

Before releasing the library, run the dedicated Ruff check from the project directory. It covers the runtime Python modules and requires zero `PLR2004` findings (magic numbers in comparisons). Test fixtures and runnable examples can contain representative numeric data.

```sh
ruff check --select PLR2004 --exclude tests,examples s3dyeh
```

Follow this with the unit tests and the extraction benchmark comparison. Fixed-format constants should change only when the corresponding representation changes. Adjusting an evidence threshold requires benchmark verification.

## 2. Configure local models

With no explicit runtime configuration, the first model-enabled PDF parse retrieves the exact Table Structure V6, PP-DocLayoutV4, PP-OCRv6 detector, Arabic PP-OCRv5 recognizer, and Arabic/English Tesseract evidence data from pinned public Hugging Face revisions. The download is about 290 MB. Each file is verified against a SHA-256 digest before activation, and the local model configuration is created only after the complete bundle is verified.

```sh
s3dyeh models download
s3dyeh models status
s3dyeh doctor
```

You can also call `download_models()` in Python. The cache is reused across processes and subsequent offline runs. Set `S3DYEH_MODEL_CACHE` to a custom directory. Set `S3DYEH_AUTO_DOWNLOAD=0` to prevent network provisioning while allowing an already verified cache. If the default bundle is unavailable, ordinary native parsing continues with a warning. Forced OCR and explicitly required layout modes report the missing model instead. The native `flash` tier with `ocr_mode="txt"` and no layout request does not trigger automatic provisioning.

An explicit runtime JSON always takes precedence. The following is an example for custom local model files.

Save the following as `models.json` alongside your own `models/` directory. Paths resolve relative to the configuration file. Every model file is provided separately from the Python distribution.

```json
{
  "version": 1,
  "local": {
    "modelDirectory": "models",
    "modelRevision": "my-local-model-bundle-v1",
    "tableStructureDirectory": "models/table-structure-v6",
    "onnxProvider": "CPUExecutionProvider"
  },
  "ocr": {
    "tessdataDirectory": "models/tessdata",
    "revision": "my-tesseract-data-v1",
    "resolveBlankPages": false,
    "retryConsensus": false,
    "extendedRecovery": false
  },
  "vllm": {
    "enabled": false,
    "pageContext": false,
    "provider": "openai",
    "model": "gpt-6.1-terra",
    "timeout": 120
  }
}
```

Directory layout for an installation with all the local assets configured:

```text
models.json
models/
  layout.onnx                    # PP-DocLayoutV4
  layout.yml
  detection.onnx                 # compatible OCR detector
  recognition.onnx               # compatible Arabic recognition model
  recognition.yml
  table-structure-v6/
    table_visual.onnx            # S3DYEH V6 table structure model
    model_config.json
  tessdata/                      # optional Tesseract verification data
    ara.traineddata
    eng.traineddata
```

| Setting | Use |
| --- | --- |
| `local.modelDirectory` | Directory of layout and local OCR assets |
| `local.modelRevision` | Identifier of your model bundle, used in recovery provenance |
| `local.tableStructureDirectory` | Directory of the trained table ONNX and its matching configuration |
| `local.onnxProvider` | `CPUExecutionProvider` (default), `auto`, or a supported installed accelerator provider |
| `ocr.tessdataDirectory` and `ocr.revision` | Optional Tesseract data and its revision |
| `ocr.resolveBlankPages` | Treat confirmed blank pages as resolved for the low-level extraction contract |
| `ocr.retryConsensus` | Enable the optional recovery consensus retry policy |
| `ocr.extendedRecovery` | Enable additional OCR recovery attempts using contrast and cross-resolution evidence |
| `vllm.enabled` | Explicitly enable the optional external visual reader |
| `vllm.pageContext` | Permit eligible full-page model review when enabled |
| `vllm.provider` | Select OpenAI, Gemini, Anthropic, Ollama or another LiteLLM provider |
| `vllm.model` | Model ID for all optional text and image tasks; defaults to `gpt-6.1-terra` |
| `vllm.apiKeyEnv` | Override the provider's credential environment variable |
| `vllm.apiBase` | Override the provider service URL; useful for local Ollama or model gateways |
| `vllm.timeout` | Request timeout in seconds, default 120; 0 < timeout <= 600 |

Omit optional sections or paths for assets that you do not need. Use `s3dyeh doctor --config models.json` to check installed ONNX providers and asset presence. Model-specific `model_config.json` contains inference size, normalization, trained confidence thresholds and source-geometry options. Keep these settings paired with their ONNX checkpoint and validate any experimental model changes against source documents.

```python
from pathlib import Path
from s3dyeh import parse

document = parse("scan.pdf", config=Path("models.json"), ocr_mode="auto")
```

For the low-level API, call `extract_pdf_document()` within `use_pdf_runtime(Path("models.json"))`.

## 3. Plug in your own readers and storage

### Visual reader

Implement the public `RegionReader` protocol with a `recognize(data, task)` method. The input is a PNG crop and the task is `formula`, `chart`, or `table`. Return a LaTeX string for a formula or a rectangular `list[list[str]]` for a chart or table. An empty string or list declines a recognition request. Candidate outputs pass the applicable local validation before release.

```python
from pathlib import Path
from s3dyeh import parse, RegionReader
from s3dyeh.vision import Reading, Task
from collections.abc import Callable


class CustomReader:
    def __init__(self, read_crop: Callable[[bytes, Task], Reading]):
        self.read_crop = read_crop

    def recognize(self, data: bytes, task: Task) -> Reading:
        return self.read_crop(data, task)


def abstain(data: bytes, task: Task) -> Reading:
    return "" if task == "formula" else []


reader: RegionReader = CustomReader(abstain)
document = parse("report.pdf", config=Path("models.json"), vllm=reader)
```

Replace `abstain` with your local or authorized remote visual model. Set a request timeout and return the documented result type. The library's built-in `VLLM` is optional; with `vllm.enabled` and `vllm.pageContext` enabled, eligible full-page images can be sent to OpenAI. Use an approved service for the document's contents.

### Custom export destination

Implement the public `DataWriter` protocol to deliver each asset to your application. Each call contains a relative export name and bytes. Treat relative names as document asset identifiers when mapping them to your own storage.

```python
from s3dyeh import parse, DataWriter


class MemoryWriter:
    def __init__(self):
        self.assets: dict[str, bytes] = {}

    def write(self, path: str, data: bytes) -> None:
        self.assets[path] = data


writer: DataWriter = MemoryWriter()
parse("report.pdf").save(writer)
print(sorted(writer.assets))
```

Use the same contract for an object-storage uploader, a database or a custom export adapter. The example in `s3dyeh.examples.extensions` stores the assets in memory and prints the filenames.

## 4. Customize evidence and RAG

```python
from s3dyeh import parse, RagChunking

document = parse("report.pdf", ocr_mode="txt")
evidence = document.pre_ingest(
    languages=("ar", "en"),
    max_passage_chars=1200,
    max_chunk_tokens=256,
    extract_sentences=True,
    extract_table_facts=True,
    build_index=True,
    build_graph=True,
)

policy = RagChunking("tokenizer.json", max_tokens=512, prefix="passage: ")
evidence.save("report.rag.md", separator="<<<CHUNK>>>", detailed=False, chunking=policy)
```

`max_chunk_tokens` governs the initial estimated evidence budget. When supplied, `RagChunking` uses the specific offline tokenizer for final Markdown partitioning. It supports `max_tokens`, `prefix`, `merge` (adjacent passage merging), and `parallel_context` (second-language context). The same policy applies to `evidence.rag_markdown()` and `document.render("rag_md", chunking=policy)`. Omit it to use the default estimated-token boundaries.

Other `pre_ingest()` switches:

- `extract_sentences`, `extract_table_facts`, `build_index` and `build_graph` enable or omit those derived views.
- `generate` receives a prompt string and returns a JSON array string of relation candidates, with sentence IDs from that request. A supplied callable enables triple extraction unless `extract_triples=False`.
- `table_resolver` receives a text prompt whose final line contains a JSON decision request. Return a JSON string containing the same `id` and a `choices` array of zero-based option indices. An empty array declines. `max_table_reviews` controls the request budget.

For relation extraction, return objects with the exact `subject`, `predicate`, `object`, an optional string-valued `qualifiers` map and a nonempty list of `sentence_ids` from the current prompt. For example, when the prompt supplies the sentence "Aurelia coats mica." with ID `p123:s0`, an extractive response may be:

```json
[
  {
    "subject": "Aurelia",
    "predicate": "coats",
    "object": "mica",
    "qualifiers": {},
    "sentence_ids": ["p123:s0"]
  }
]
```

The values must occur literally in the cited sentences. The library rejects unknown references, unsupported values and malformed structures. A callback returning `[]` declines extraction.

```python
import json


def decline_layout_review(prompt: str) -> str:
    request = json.loads(prompt.splitlines()[-1])
    return json.dumps({"id": request["id"], "choices": []})


evidence = document.pre_ingest(
    generate=lambda prompt: "[]",
    table_resolver=decline_layout_review,
    max_table_reviews=4,
)
```

These callbacks leave model selection and deployment to your application. Source evidence and local validation determine which records are eligible for retrieval. Preserve `quality_report`, source IDs and cell locators for auditing.

## 5. Other customization surfaces

| Feature | Setting or interface |
| --- | --- |
| Reader/interface language | Set `S3DYEH_PDF_LANGUAGE=ar` or `en` before importing the library or launching the reader |
| Reader tokenizer | Set `S3DYEH_PDF_RAG_TOKENIZER` and optionally `S3DYEH_PDF_RAG_MAX_TOKENS` for the CLI-independent web reader settings |
| Local HTTP service | `s3dyeh.server.create_app(config, max_bytes=..., max_jobs=...)` with the `server` extra |
| Local GUI | `s3dyeh gradio --config models.json --port 7860` with the `gradio` extra |
| Export style and layout | `render()` options such as image embedding, asset base URL, or original/reflow PDF layout where supported |
| Recognition resources | UTF-8 resource catalogs and recognition dictionaries under `s3dyeh/resources/`, versioned with source builds |

## 6. Select a complete profile

Each profile below is a valid starting point. The tier controls routing, OCR mode controls whether images are read by local OCR, and the VLLM setting controls optional external requests.

| Profile | Configuration | Call options |
| --- | --- | --- |
| Searchable document text | Optional local layout assets | `tier="flash", ocr_mode="txt", vllm=False, image_analysis=False` |
| Native statistical tables | LayoutV4 and trained table assets | `tier="basic", ocr_mode="txt", vllm=False` |
| Scanned Arabic and bilingual reports | OCR detector and recognizer, dictionaries, optional Tesseract | `tier="auto", ocr_mode="auto", vllm=False` |
| Forced OCR diagnostics | Local OCR assets | `ocr_mode="ocr", vllm=False` |
| Complex mixed documents | All local assets and an enabled VLLM | `tier="auto", ocr_mode="auto"` |
| Dense graphs and formula pages | LayoutV4 and VLLM | `tier="advanced", page_range="3,8-12"` |

### Native-first statistical extraction

```python
from pathlib import Path
from s3dyeh import parse

doc = parse("yearbook.pdf", config=Path("models.json"), tier="basic",
            ocr_mode="txt", vllm=False, page_range="40-60")
for table in doc.tables:
    print(table.page_number, table.locator, table.requires_review)
    print(table.column_header_paths, table.cell_spans)
    print(table.cells[:3])
    print("Grounded cell coordinates:", table.value_boxes)
```

The trained table network is optional and uses the configured directory even when external VLLM calls are disabled. Its grid predictions and local geometry preserve the literal values, row labels, merged regions and physical positions. Review flags remain available when the engine cannot establish a trustworthy assignment.

The local OCR path can recover borderless scanned tables in regions detected by PP-DocLayoutV4. It checks the Table Structure V6 strips against repeated ink and whitespace in the scan before reading individual cells. The parser exports the cell positions and retains the readings for review.

When a scan loses a decimal separator but retains a gap, the ONNX reader can check each digit group independently. It corroborates fractional precision with explicit readings in the same column or across adjacent year columns that share one observed format. A whole-cell OCR vote that already separated both groups can be reused when the gap and fractional ink support the split. A short stroke at a cell's edge can trigger two finer reads to verify a minus sign fused to a digit. The parser retains the original reading and recovered value at the source position for review.

A detached raised annotation can be excluded from a number's ink bounds when the recognized suffix and its position agree. Higher-resolution views can confirm a digit mistaken for a letter or a decimal split while preserving the other recognized digits.

### Override model configuration per document

```python
from pathlib import Path
from s3dyeh import DocumentParser

with DocumentParser(config=Path("models-cpu.json"), tier="auto") as parser:
    confidential = parser.parse("private.pdf", vllm=False)
    selected = parser.parse("large.pdf", config=Path("models-gpu.json"),
                            page_range="10-12", layout_pages="10,12", batch_size=2)
```

Use different files to compare approved checkpoints, OCR options, provider configuration and model revisions. A parser keeps its loaded local layout and table sessions keyed by runtime configuration. The explicit page range bounds source reading. The layout range selects where layout inference may run, and remains independent of source page selection.

### Table model configuration

Model revisions contain `table_visual.onnx` and an associated `model_config.json`. The configuration defines the model's category order, `postprocess`, `size`, channel `normalization.mean` and `normalization.std`, class-specific `thresholds`, and `model_revision`. Those values must correspond to the trained weights.

Optional source-geometry controls supported by the engine include `suppression`, `span_consistency`, `native_header_grid`, `lexical_numeric_evidence`, `source_cell_numeric_evidence`, `compact_redundant_strips`, `refine_source_columns`, `source_reconstruction`, `preserve_source_headers`, `native_model_grid` and `prefer_dark_rules`. Use the published configuration for the selected checkpoint. When calibrating an alternative, compare value assignment, header spans, missed cells, and runtime against labeled representative pages.

## 7. Precisely configure pre-ingestion

The evidence options select what the library derives from a `ParseResult`. You can repeat this stage with different options without repeating local extraction.

| Argument | Default | Effect |
| --- | --- | --- |
| `languages` | `("ar", "en")` | Bilingual sentence boundaries and abbreviation rules |
| `max_passage_chars` | 1500 | Target character limit for prose passages; whole sentences and table rows retain context |
| `max_chunk_tokens` | 256 | Estimated token budget for evidence chunks |
| `extract_passages` | True | Source passages are required by the evidence schema |
| `extract_sentences` | True | Derive source sentence IDs and half-open offsets |
| `extract_table_facts` | True | Derive eligible numeric and textual facts from table cells |
| `extract_triples` | Auto | Enabled when a VLLM or generation callback is supplied; requires sentences |
| `vllm` | None | Reuse the single optional document model for evidence tasks |
| `source` | None | Original path, required for VLLM table layout review |
| `review_tables` | False | Enable constrained visual header or section review |
| `max_table_reviews` | 8 | Maximum table layout decisions per evidence run; zero disables calls |
| `build_index` | True | Build source passage lookup records |
| `build_graph` | True | Build source-grounded graph nodes and relations |
| `generate`, `table_resolver` | None | Fine-grained task callback alternatives for existing integration clients |

### Extract source-linked numeric facts

```python
evidence = doc.pre_ingest(max_passage_chars=1000, max_chunk_tokens=200)
for fact in evidence.search_facts("exports 2024"):
    print(fact["value"], fact.get("numeric_value"), fact.get("normalized_value"))
    print(fact.get("column_path"), fact.get("unit_en"), fact["citation"])
    print("Row and column:", fact["row"], fact["column"])
```

The raw value retains the source formatting. Normalized decimals can express a source scale or currency when the unit is known. The row and column indices refer to physical table cells and are zero-based. Keep the source citation and unit to interpret an observation correctly.

### Discover comparable dimensions

```python
analytics = evidence.analytics
axes = {axis["id"]: axis["label"] for axis in analytics["dimensions"]}
for measure in analytics["measures"]:
    for axis in measure["varying_dimensions"]:
        comparisons = evidence.compare(measure["id"], by=axis)
        if comparisons:
            print(measure["label"], axes[axis], comparisons[0])
```

`compare(measure_id, by=axis, filters=..., baseline=...)` groups eligible observations on the selected dimension while keeping their other dimensions fixed. It can calculate exact decimal differences and relative changes or percentage-point differences for percentage measures. Choose dimension and member IDs from the analytics metadata when labels repeat. Missing observations remain missing.

### Traverse a source-grounded graph

```python
print(evidence.quality_report["graph_relations"])
for fact in evidence.search_facts("population 2024"):
    series = evidence.related_facts(fact["id"], "same_series", limit=5)
    for prior in series:
        print(prior["value"], prior["citation"])
    for component in evidence.related_facts(fact["id"], "components"):
        print("Component:", component["value"], component["citation"])
```

Available link families include same series, previous and next year, same row, measure, year or unit, and components and totals from supported checked arithmetic. Preserve the graph with the full evidence when your application needs audit traversal.

## 8. Control export, quality and retrieval

```python
from pathlib import Path

doc.save("source-export", join_tables=True)
Path("report.md").write_text(doc.markdown(), encoding="utf-8")
Path("report.docx").write_bytes(doc.render("docx"))
Path("report.epub").write_bytes(doc.render("epub"))
evidence.save("evidence-full.json")
evidence.save("evidence-clean.json", detailed=False)
evidence.save("evidence.rag.md", separator="\n<<<CHUNK>>>\n", detailed=False)
```

Use the full evidence for review and reconstruction. The clean evidence projection and default RAG Markdown release only eligible evidence. Use `include_review=True` when generating a review artifact. The JSON contains source IDs, offsets, confidence flags, quality report, analytics and graph data.

With an offline tokenizer file, `RagChunking` applies a final token limit to exported chunks, including prefix and special tokens. Set `merge=False` to retain separate neighboring passages or `parallel_context=False` to omit extra bilingual context. Inspect the loaded tokenizer's model maximum length alongside your embedding input limit.

### Audit a specific PDF block

```python
if doc.tables:
    table = doc.tables[0]
    block = doc.read(table.locator)
    print(block.page_number, block.bbox)
    Path("source-crop.png").write_bytes(doc.crop("yearbook.pdf", table.locator, dpi=160))
```

The crop verifies the original file identity. The original PDF is required even when the portable parse was reopened from ZIP.

### Inspect quality and coverage before indexing

```python
for page in doc.pages:
    print(page.page_idx + 1, page.status)
    print(page.processing.get("tier_path"), page.processing.get("tier_reasons"))

print(doc.usage["layout"], doc.usage["ocr"], doc.usage["vllm"])
print(evidence.quality_report)
for passage in evidence.retrieval_passages():
    print(passage["citation"], passage["text"])
```

Use page status to checkpoint partial extraction and `quality_report` to audit held evidence. The original matrices and visual candidates remain available in the full record. A release status describes the applied structural checks, so the application can define additional domain-specific validation before indexing.

For the detailed model contract, see [VLLM integration](vllm.md). For complete execution paths, see the [flow guide](flow.md), [API reference](api.md) and [runnable examples](../examples/README.md).
