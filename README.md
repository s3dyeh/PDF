# S3dyeh PDF

Read Arabic and English PDFs locally, extract tables and page coordinates, render pages and repair Arabic text selection. The package supports Python 3.11–3.14.

## Installation

From a source checkout, run `python -m pip install .`. To install a downloaded wheel, run the following commands in its directory.

```sh
python -m pip install realsoft_pdf-1.4.1-py3-none-any.whl
realsoft-pdf --version
```

## Language and package resources

Set `REALSOFT_PDF_LANGUAGE` to `ar` or `en` before importing the library or starting the reader. With no setting, the reader uses Arabic and command help and diagnostics use English. RAG labels follow the source text automatically. Bilingual evidence keeps both scripts regardless of the reader language.

```powershell
$env:REALSOFT_PDF_LANGUAGE = "en"
realsoft-pdf --help
```

The package reads its UTF-8 resources with `importlib.resources` and caches them in the process. Edit the source resources, rebuild the distribution and restart the application to ship a change.

| Resource | Purpose |
| --- | --- |
| `realsoft_pdf/resources/ar.json` and `en.json` | Matching keys for reader labels, RAG text, evidence labels, help and diagnostics. Keep named placeholders identical across languages. |
| `realsoft_pdf/resources/recognition.json` | Parser vocabulary, patterns, headings, abbreviations and chart mappings |
| `realsoft_pdf/resources/units.json` | Physical unit aliases, numeric scales and status recognition |
| `realsoft_pdf/resources/glyphs.json` | Verified outline fingerprints for Arabic font recovery |
| `realsoft_pdf/resources/prompts.json` | Instructions for the existing optional extraction and vision readers |
| `realsoft_pdf/resources/viewer.html` | HTTP reader template |
| `realsoft_pdf/defaults.py` | Shared limits, token budgets, precision and service defaults |
| `realsoft_pdf/formats.py` | Supported inputs, reader formats and download extensions |
| `realsoft_pdf/relations.py` | Calculation edge identifiers and the order of ratio operands |

Keep machine-readable schema keys, format identifiers and status codes stable across languages. Change a detection threshold next to the algorithm that uses it. Run `python -m pytest realsoft_pdf/tests` before packaging. The resource tests check catalog parity, placeholders, referenced keys, unit labels, reader templates and arithmetic tolerances.

The reader language controls presentation. Fallback chart labels used as extraction evidence retain their historical language, and monthly checks use the packaged month sequence independently of the operating system locale. The `{year}` placeholder in recognition patterns uses `year_pattern`. The amount splitter expands its currency placeholder from the shared monetary recognizer.

Currency and nationality recognition runs offline. Babel supplies current tender codes, localized monetary names and dotted symbols from Unicode CLDR. Explicit ISO codes use uppercase. For bilingual abbreviations the reader also derives dotted initials and discards collisions. Source values, labels and coordinates stay available for review. Mixed codes, conflicting scales and unqualified currency nouns cannot establish a unique unit. Scaling describes powers of ten and never converts exchange rates.

Demographic headers use countryinfo demonyms, CLDR territory names and language morphology. A document's origin never sets the nationality of its rows. The parser checks a population total only when the two groups are complementary. Unknown or ambiguous headers retain their original text and may have no nationality tag. Coverage depends on the language and installed data versions.

Each status pattern also needs `evidence.status_<name>` in both catalogs. Run `python -m pytest realsoft_pdf/tests/test_release_review.py realsoft_pdf/tests/test_resources.py` to check these contracts.

## Read pages in physical order

```python
from realsoft_pdf import parse

result = parse("book.pdf", page_range="2,4-6", ocr_mode="txt")
for page in result.pages:
    print(page.page_idx + 1, page.status)
    for block in page.blocks:
        print(block.kind, block.bbox)
for table in result.tables:
    print(table.column_header_paths, table.cells)
for image in result.images:
    print(image.filename, image.width, image.height, len(image.data))
print(result.markdown())
result.save("export")
```

Page selection starts at 1. Use `all` for the whole file or `r3-r1` for the last three pages. Overlapping ranges are merged in physical order. Each returned page keeps its zero-based `page_idx`, including pages without text. For asynchronous callers use `await parse_async(...)` with the same arguments.

Page blocks have bounding boxes in visible PDF points from the top left. The JSON exports use normalized coordinates between 0 and 1. Multi-page Markdown shows the start and end of each physical page. Use `result.markdown(page_breaks=False)` for continuous reading or `add_markers=True` for machine-readable HTML comments and running headers. The default export hides running headers and footers.

When Arabic and English paragraphs line up in parallel columns, Markdown, HTML and Gradio place them side by side. The source blocks and locators remain separate. A missing translation leaves an empty cell. Parenthesized or raised year notes in PDF tables use superscript notation such as 2025⁽¹⁾.

Markdown exports omit images and image links by default, including `markdown.md` in a ZIP. Chart sections retain available tables and label estimates separately. Extracted figure text remains readable when no grid is available. The ZIP keeps the original image assets separately. Python callers can explicitly request images with `result.render("md", embed_images=True)` or provide an `asset_base_url` for links.

Use an empty destination or pass a writer with a `write(relative_path, data)` method accepting bytes. The export contains `markdown.md`, `middle_json.json` (DocVortex middle schema 2.0), `structured_content.json`, individual CSV files under `tables/`, and figures and table previews under `images/` when available. Use `image_analysis=False` to skip images and previews. CSV keeps physical cells, including blanks below merged headings. Markdown combines multi-row labels. Review OCR-derived numbers against the table preview.

For tables with verified merged cells, `table.cell_spans` records the zero-based row, zero-based column, row count and column count of each merge. `table.html()` reconstructs those spans. The CSV rows and `table.cells` keep the rectangular matrix.

## Standalone Markdown for RAG

Choose **RAG MD** in Gradio or request `format=rag_md` in the local HTTP viewer. Upload the resulting UTF-8 file alone. The text contains page references, labelled rows, headings, units, notes and available verified chart data. It has no embedded images or dependency on an assets directory.

Select **RAG MD** to edit the separator and comparison appendix checkbox in Gradio. Both web viewers start in focused mode. Both modes put the original values, local relationships and available changes together in each row. Enable the checkbox for additional relationship, comparison and time series sections. Python, CLI and direct HTTP calls retain the detailed export by default.

Use a distinctive single line and configure the retriever to split on that same literal line with zero overlap. Disable secondary fixed-width splitting when possible. The default marker is

```text
%%%%%%%%%%%%%%
```

The detailed file starts with a coverage note. The focused file includes that note when pages remain unresolved. Source chunks use their local section path and available page, block, table and row references. The book title stays in document metadata. The legacy Python title argument is accepted for compatibility and no longer adds a heading to chunks. Multi-part groups repeat the labels and give the part number. Numeric cells stay with their headings and units. A comparison keeps both operands and their citations. A ratio keeps the numerator and denominator together. A split total repeats the target and the full component count on each part. Source lines that would collide with the delimiter are escaped.

The partitioner solves an ordered shortest-path problem separately within each compatible group. Sentences, measurements, labelled cells, chart rows and comparison lines supply candidate boundaries. The cost of a segment is one plus squared unused capacity as a fraction of the budget, plus the penalty for severing shared context at its start. Dynamic programming minimizes the total cost. The default budget is 256 estimated tokens. Adjust it with `--max-chunk-tokens` during pre-ingestion or `max_chunk_tokens` in Python. This is a soft limit. An indivisible item may exceed it. Source spans do not overlap. The same fact can also appear in other views such as an annual comparison or a checked equation.

```sh
realsoft-pdf pre-ingest report.pdf focused.md --separator="---CHUNK---" --compact
realsoft-pdf convert saved.zip detailed.md --format rag_md --separator="---CHUNK---"
```

To export a previously saved evidence JSON without parsing again, use the Python helper.

```python
import json
from pathlib import Path
from realsoft_pdf import rag_markdown

data = json.loads(Path("pre_ingestion.json").read_bytes())
text = rag_markdown(data, separator="---CHUNK---", detailed=False)
Path("report.rag.md").write_text(text, encoding="utf-8")
```

An in-memory parse supports `doc.render("rag_md")`. A prepared evidence object supports `evidence.rag_markdown()` and `evidence.save("report.rag.md")`. All accept the `separator` and `detailed` keywords. HTTP clients can use `?format=rag_md&separator=---CHUNK---&detailed=false` on both parse and task result requests. Exported page numbers follow the physical PDF. Printed page numbers appear separately when available. Row and block numbers start at one and rows include headers.

The main section uses released passages, with partial rows marked. Repeated or conflicting comparison coordinates are flagged in those rows. The reference index connects identical labels in text and tables without asserting identity. Checked arithmetic relationships show components and ratio operands. The comparison sections vary each discovered axis in turn at the same hierarchy depth, keeping all other dimensions fixed. They include time series and changes between adjacent years. Percent changes are rounded to two decimal places and require a positive baseline. Percentage series use percentage points. Candidate claims, held passages and withheld cells do not supply comparison values. A Markdown reader can retrieve these passages but cannot execute arbitrary queries against the original evidence index.

### Dynamic multi-size Markdown

Point the exporter at the same local Hugging Face `tokenizer.json` used by your embedding service. The library loads the tokenizer offline. It never fetches a model. With no path or environment setting, existing exports retain their original estimated-token boundaries.

```sh
realsoft-pdf pre-ingest report.pdf search.md --compact --rag-tokenizer ./model/tokenizer.json --rag-max-tokens 1024
realsoft-pdf convert saved.zip search.md --format rag_md --compact --rag-tokenizer ./model/tokenizer.json
```

```python
from realsoft_pdf import RagChunking, rag_markdown

policy = RagChunking("./model/tokenizer.json", max_tokens=1024)
text = rag_markdown(data, detailed=False, chunking=policy)
```

The same `chunking` argument works with `doc.render("rag_md")`, `evidence.rag_markdown()` and `evidence.save("search.md")`. For Gradio or HTTP, set `REALSOFT_PDF_RAG_TOKENIZER` to a server-local path and optionally set `REALSOFT_PDF_RAG_MAX_TOKENS`. Keep model paths in trusted deployment settings. The HTTP client never supplies a filesystem path.

The initial evidence budget controls the source views. The final Markdown budget counts model tokens including local headings, citations, units, special tokens and escaped delimiters. Set `prefix="passage: "` if the indexer adds that text before encoding. The counter reserves space for it without writing it into the file. It disables padding and truncation and uses the smallest positive limit among the requested maximum (default 1024), adjacent `tokenizer_config.json` model_max_length and `sentence_bert_config.json` max_seq_length. If serving limits are lower, specify the lower value. Strip the separator and outer blank lines before ingestion.

The optimizer considers adjacent passages within compatible scopes. Shared entities, source rows, temporal links, comparisons under the same parent and checked arithmetic relationships can support a merge. Its shortest-path cost includes broken links, the dissimilarity of joined passages and squared token utilization. Small standalone facts can stay small. A complete analytical series can occupy the full available budget. Oversized lists or grids split with their labels repeated. An indivisible measurement or header that cannot fit raises an error. Source data, JSON indexes and review flags stay unchanged.

To compare two Markdown files without boosting headings, run `python tools/check_trade_questions.py search.md --plain-text --top-k 3 --cases cases.json --report results.json` on each file with the same cases. Results measure evidence coverage. Ties follow file order.

Use `RagChunking(..., merge=False)` to enforce the same token limit without joining passages. Use `parallel_context=False` to disable the optional second-language introduction. Both settings default to true. The optimizer also balances oversized grids, lists and prose at row or sentence boundaries, repeating their shared header. It falls back to word boundaries within a single oversized sentence and keeps recognized amounts with their units.

To measure these two effects independently, run the following command from the repository in a fresh output directory.

```sh
python -m tools.compare_rag_chunking evidence.json cases.json ./model/tokenizer.json results --shuffles 10
```

The comparison runs in memory and writes one indexable file, `document.rag.md`. Keep `comparison.json` outside the index. It includes passage counts, model token counts, per-question evidence ranks and shuffled-order trials. Cases with no evidence groups require manual review.

For a before-and-after test against an existing file, use a fresh output directory and the same tokenizer, evidence and cases.

```sh
python -m tools.compare_rag_chunking evidence.json cases.json ./model/tokenizer.json results --previous old.rag.md --source report.pdf --shuffles 100
```

The optional `--source` checks the PDF digest against the evidence and reports a separate run without the filename. The CLI and Gradio use the source basename on terminology and parallel list citations when space permits. Python callers can pass `source_name="report.pdf"` to `rag_markdown`. Omit it for anonymous exports. No directory path is included.

The scorer gives headings and body text the same weight. A case counts toward `guaranteed_top3` when every required evidence group is present for every ordering of the tied passages. A group can be missed if it has no match above the cutoff and enough tied passages lack it to fill the remaining slots. Seeded trials also report observed hit rates. This guarantee applies to this scorer, the supplied evidence checks and the exact chunk boundaries.

Matrix views distinguish row subtotals from grand totals. Qualified siblings can share a comparison within the same period, measure, parent and unit. Where a single pair of varying series explains both a sum and a difference over at least three periods, an inferred formula panel can show the operands, published results and rounding discrepancy. These numerical observations do not establish the publisher's methodology.

### Table guides and multidimensional retrieval

Both Markdown modes include a searchable guide before the first released row of each table. The guide and its rows share a reference such as `T5.1` for the first table on logical page five. Scope this reference to the current document and export. The PDF citation identifies the physical source page. Tables that contain multiple units get separate views so a percentage, a physical quantity and a currency are not presented as one measure.

Each row repeats its table reference, source location, available labels, hierarchy, units and applicable notes when split. Annual changes include the previous value and its source when it came from a different row. For other measurements, an inline comparison can show a peer with the same measure, unit, parent and fixed dimensions. The order of the source determines the neighbouring category. Labels repeated under different parents keep their full paths in the comparison sections. Shared labels link to other tables for inspection without asserting identity. Text passages can include matching table references when space permits.

The guide shows representative labels and one comparison per view when the data supports one. Partial tables are labelled. Fully withheld tables produce no searchable guide. Where no supported comparison exists, the export preserves the source evidence without inventing a relationship.

For small retrieval windows, both modes add compact views when the evidence fits. A group ranking can carry its reported parent value and a separately labelled residual. Annual grids keep compatible measures together, and arrows in a grid follow the years in its heading. In a ranking comparison the two sides show the same position in independently sorted lists. The leading set ends at a tie boundary. Source rows remain available even when an entire comparison would exceed the budget.

The export places abbreviation references near the source text. Same-page Arabic and English lists with matching bullet structure can share a passage. Each keeps its own heading and citation. Their position alone does not establish a translation.

To check retrieval, use `python tools/check_trade_questions.py report.rag.md --top-k 3 --cases cases.json`. Each case is a question and a list of evidence groups. The checker looks for all strings in a group in one passage and accepts different passages for different groups. An empty list means manual review. Keep cases and reports outside the ingestion index. This measures retrieval coverage only. Evaluate answer quality separately with the target reader and unseen questions.

### Reviewing excluded cells

The web viewers offer one RAG Markdown export, which excludes quarantined values. For an explicit audit outside the index, request `format=rag_md_review` over HTTP, pass `include_review=True` to the Python Markdown exporter or use the CLI option below.

```sh
realsoft-pdf pre-ingest report.pdf audit.rag.md --include-review --separator="---CHUNK---"
```

This appends separate review-only chunks with original text from the extracted table matrix, row and column numbers, review reasons and available confidence scores. These cells never become comparison operands. A plain Markdown index can still retrieve the review chunks. Use the standard file for trusted answers or filter review chunks before retrieval. Keep the pre-ingestion JSON for exact source matrices, merged cells, blanks and quality records. Markdown cannot recover evidence missing at extraction.

### Testing retrieval on the foreign trade example

The Markdown export groups eligible child values by their published parent, measure, column and year. It calculates shares against the printed denominator when the breakdown reconciles within rounding tolerance and shows any difference. For a multi-year row with the same baseline source, the citation appears once per chunk so related columns have room to stay together.

Run the local retrieval check on the focused export of the 22-page Oman foreign trade PDF. Supply the same separator used at export.

```sh
python tools/check_trade_questions.py trade.rag.md --top-k 5 --report retrieval.json
```

This development benchmark scores the ten bilingual examples in `tools/trade_questions.json`. It ranks Markdown chunks with a local keyword scorer, then checks the required source labels and values in the results. A question may need multiple chunks. The benchmark measures evidence availability for these examples. Test answer generation separately with your own retriever and model.

In the JSON and directory exports, `tables[].retrieval_metadata` holds the table reference, column paths, dataset parts, local dimension members, metric-specific fact IDs, example comparisons, hierarchy links, notes, checked arithmetic and related figures. The corresponding row chunks carry `table_ref`. The `analytics` section retains all observations and the existing comparison index. Optional graph-derived links are absent when graph construction is disabled.

Each comparison varies one dimension within the same table, metric, unit and structural level, holding the other dimensions fixed. The example includes both fact IDs and zero-based source coordinates. A time example compares the latest two observed periods of a representative group, which can have a gap. Only the annual change section requires consecutive years. Ambiguous coordinates do not supply examples.

## Pre-ingestion for retrieval

Prepare source-linked evidence from a new parse or a saved result. The standard path works locally without a text generation model.

```python
from realsoft_pdf import parse

doc = parse("book.pdf")
evidence = doc.pre_ingest(languages=["ar", "en"], max_passage_chars=1500, max_chunk_tokens=256)
print(evidence.quality_report)
evidence.save("pre_ingestion.json")
evidence.save("evidence")
for passage in evidence.retrieval_passages():
    print(passage["citation"], evidence.index[passage["id"]])
```

```sh
realsoft-pdf pre-ingest book.pdf pre_ingestion.json
realsoft-pdf pre-ingest book.pdf clean.pre_ingestion.json --compact
realsoft-pdf pre-ingest book.pdf evidence --pages 2,4-6 --max-chunk-tokens 256
realsoft-pdf convert existing-export evidence.json --format pre_ingestion
```

For statistical retrieval use the clean JSON option in the reader, `evidence.retrieval_dict()` or `evidence.save("clean.pre_ingestion.json", detailed=False)`. This projection has `profile="retrieval"`. It contains released numerical facts, contextual passages, citations, comparisons and the graph links used for annual series and calculations. The RAG loader regenerates per-cell embedding text and builds its vectors separately. Keep the full JSON for review, raw cell matrices, figures, full graph traversal and rebuilding Markdown.

Use a new file or empty directory. A `.json` target contains the entire evidence record, including table cells and figure metadata. Asset paths refer to the matching directory export. Use `evidence.to_dict()`, `evidence.to_json()` or `doc.render("pre_ingestion")` for in-memory access. The viewer, Gradio and local HTTP service also offer `pre_ingestion` as an output format.

A directory contains `document.json`, `evidence_index.json`, `quality_report.json`, one UTF-8 JSONL file per collection below, and a Markdown reading copy with available images, charts and table CSVs. JSONL lets consumers read one record at a time. Preparation still builds the document in memory. Use page ranges for large inputs.

| Collection | Contents |
| --- | --- |
| passages | Source block text split at paragraph and sentence boundaries, labelled table rows and available figure text. Partial rows omit withheld columns. Each passage has a citation, locator, logical page, physical source page, section path and available box |
| sentences | Ordered prose with passage IDs. Slice the passage text with `[start:end]` in Python. Passage text offsets refer to the original block. The character target never splits a sentence or a table row |
| tables | Original matrices, merged cells, header paths, adjacent caption and note locators, row passage IDs and review reasons |
| table_facts | Eligible nonempty cells with confidence, zero-based physical row and column, header path and parent IDs. Recognized row labels, year headings and percentage signs add context. Numeric strings keep their original scripts and separators |
| figures | Image, chart and equation metadata, asset references and available passage IDs. Estimated chart data stays separate from cell facts |
| triples | Optional extractive relations with passage and sentence IDs, plus any explicit qualifiers |
| sections | Ordered section paths with parent IDs up to the document |
| chunks | Released retrieval units with neighboring chunk IDs, source spans, sentence IDs, section path, estimated token count and embedding text |
| graph_nodes, graph_edges | Local knowledge graph in two JSONL files. The single JSON export nests these lists under `knowledge_graph.nodes` and `knowledge_graph.edges` |

The schema is `realsoft.pre_ingestion` version `1.0`. The design adapts the [offline evidence organization in MEGRAG](https://arxiv.org/html/2608.02195v1#S3.SS3). Index passage text in the downstream retrieval system. For a selected passage ID use `index[id]` to look up sentence, triple and cell IDs in source order. Keep the original parse with the citations. Changes to parsing, text or boundaries can change IDs. The library does not create embeddings or run question-time reasoning.

Check `quality_report` before indexing. A partial selection has `partial=true`. Unresolved pages, flagged tables or charts, rejected model output and empty evidence give `needs_review` precedence over `partial`. A `ready` status covers the structural checks only. Verify sensitive numbers, OCR and model interpretations against the source. The language setting controls abbreviation rules for Arabic and English, with punctuation-based splitting. It does not filter or translate content.

### Numeric facts, chunks and local search

```python
for fact in evidence.search_facts("كم بلغت الصادرات السلعية في ٢٠٢٤ بمليون ريال عماني؟"):
    print(fact["embedding_text"], fact.get("normalized_value"), fact["citation"])
for chunk in evidence.chunks:
    print(chunk["id"], chunk["embedding_text"], chunk["source_spans"])
```

Numeric cells retain the original `value`, decimal string `numeric_value`, confidence and physical coordinates. Explicit row labels can add `subject_ar` and `subject_en`. A recognized cell, column, row or table unit supplies `unit_source`, `unit_ar`, `unit_en`, `scale` and a decimal string `normalized_value`. For example, 25,054 million Omani rials converts to 25054000000 with `currency="OMR"`. Percentages stay in percentage points. Missing or ambiguous units can leave these fields absent. A matching column marker and adjacent status note can add `data_status` and `status_passage_id`. Follow that ID to read the original note.

The default chunk target is 256 tokens estimated from words, numbers and punctuation. The count applies to `text` before adding retrieval context. Related paragraphs may share a chunk across consecutive pages. Long prose splits at sentences, then whitespace. Rows, figures and recognized measurements stay intact and can set `oversized=true`. Each span uses half-open character offsets relative to its passage. Join those slices with two newlines to reconstruct `chunk["text"]`. Use `chunk_ids` on passages and sentences to find their chunks. A cell's `parent_id` points to its row chunk, whose parent is the physical table. Navigation stops at a change of parent, a missing page or a withheld passage.

Use `evidence.search()` for ranked passage matches and `evidence.search_facts()` for individual numeric cells. Both use local word matching with Arabic normalization. A fact query can combine a caption, row name, year and unit. Multiple measures can match, so verify the column path and citation. `embedding_text` is derived input for a downstream model. Bilingual labels can also supply `embedding_text_en` on facts. The library generates no vectors and sends no text to an external service. Use the original text and citations when quoting a source.

### Comparing observations from a saved export

The single JSON includes `analytics` and `semantic` alongside the original evidence collections. A directory export writes `analytics.json` and `semantic.json`. The outer evidence schema stays at 1.0 and the additive analytics section has its own version. Graph construction can be disabled independently.

Discover the measures and axes in the file before selecting filters. This example runs the first comparison the document supports.

```python
from pathlib import Path
import json
from realsoft_pdf import compare

data = json.loads(Path("pre_ingestion.json").read_bytes())
a = data["analytics"]
axes = {d["id"]: d["label"] for d in a["dimensions"]}
for metric in a["measures"]:
    if metric["varying_dimensions"]:
        axis = metric["varying_dimensions"][0]
        print(metric["label"], axes[axis], metric["unit"])
        groups = compare(data, metric["id"], by=axis)
        print(groups[0])
        break
```

For an in-memory result, call `evidence.compare(measure_id, by=axis, filters=filters, baseline=member)`. Each filter accepts a member or list of members. Axes and members accept IDs or unique exact labels. An ambiguous label requires an ID. The baseline must be a member of the selected axis. Varying time while selecting several locations produces a series for each location. Varying location produces a comparison for each period. Every other dimension stays fixed.

The query returns groups with at least two eligible observations at the same hierarchy level, including the baseline when requested. Dense ranks descend by value. Decimal strings preserve precision. With a baseline, percentage values give percentage-point differences. Other values give absolute differences and relative change in percent rounded to six decimal places. A nonpositive baseline gives null relative change. Missing observations are never filled with zero. Every row references a fact, a citation and zero-based cell coordinates.

The analytics schema describes these relationships.

| Collection | Interpretation |
| --- | --- |
| `datasets` | Physical tables grouped by recognized continuations. A continuation with different year columns must have disjoint years and matching label sequences and units. |
| `dimensions`, `dimension_members` | Axes from categorical columns, explicit periods, repeated header paths and row groups. Members retain paired labels where available. Levels are structural depths, with -1 reserved for recognized totals. |
| `measures` | Dataset-scoped headers, unit metadata, dimension IDs and available operations. An empty unit object means the unit is unknown. Check the source before interpreting unfamiliar categories or comparing rates. |
| `observations`, `measure_index` | Each observation points to its original numeric fact. The index maps measure IDs to zero-based observation offsets. Preserve observation order. Duplicate or conflicting coordinates have an `issue` and stay out of analytical comparisons. |
| `issues` | Counts of excluded labels, missing dimensions, conflicting contexts and ambiguous coordinates. See also `quality_report.analytics`. |

The graph connects facts to metrics and members using `measures` and `has_dimension`. It connects verified figures to tables and uniquely resolved cells using `derived_from` and `depicts_fact`. A shared label is a search hint. It does not establish that two entities or measurements are equivalent. Check the caption, units and scope before combining independent datasets. The library does not automatically sum rows or join unrelated tables.

`semantic.mentions` uses sentence-relative character offsets. Explicit lists and optional generator triples provide candidate relationships with claim IDs and sentence references. The graph records their provenance. Their proposed predicates stay in `semantic.candidate_edges` until reviewed. This process does not require a model or a network connection.

### Optional model review for unfamiliar table layouts

The parser checks bilingual monthly and quarterly tables against the original numeric baselines. It can separate repeated header panels, restore an amount packed into a label and rebuild section bands. The source text is retained. In pre-ingestion, numbered headings, indentation and printed subgroups supply row paths.

Use `table_resolver` for the remaining ambiguities. This callback is separate from `generate`, which extracts triples. The default has no layout model. A supplied resolver receives a JSON decision request on the last line of a text prompt. Return a JSON string with the same `id` and a `choices` array of zero-based option indices. An empty list declines the request. The prompt includes header and row labels, options and a digest of the source grid. Labels may contain sensitive text. Choose an appropriate runtime for your documents.

```python
def ingest_with_review(doc, generate_json):
    evidence = doc.pre_ingest(table_resolver=generate_json, max_table_reviews=4)
    return evidence, evidence.quality_report["layout_review"]
```

The model selects a grouping of repeated column headings or a range under a printed parent. It cannot supply measurements or arbitrary labels. Local checks reject stale IDs, invalid indices, overlapping alternatives and links that cross withheld rows. The library retains the existing interpretation on exceptions or abstention. Set a request timeout in your generator. The default budget is eight calls per document. Use zero to disable calls. Inspect `layout_review` on each affected evidence table for selected options and applied row indices. A structural check cannot guarantee semantic accuracy.

For visual decisions, `TerraReader().table_resolver(doc, source)` provides a callback that verifies the source and sends the matching table crop together with the request. This sends document content to OpenAI and can incur charges. The CLI equivalent is `realsoft-pdf pre-ingest book.pdf evidence --config pdf-parsers.json --layout-reviews 4`. It requires the existing Terra configuration and API key. The limit applies to layout decisions during pre-ingestion. Recognition and crop review during parsing have separate settings.

### Local knowledge graph

`pre_ingest()` builds a document graph from released evidence by default. It needs no language model, vision model, embedding service or graph database. Use `doc.pre_ingest(build_graph=False)` or `realsoft-pdf pre-ingest book.pdf evidence --no-graph` for a smaller export with empty graph lists.

```python
evidence = doc.pre_ingest()
graph = evidence.knowledge_graph
print(evidence.quality_report["graph_relations"])
for fact in evidence.search_facts("الصادرات السلعية 2024"):
    print(fact["embedding_text"], fact["citation"])
    for prior in evidence.related_facts(fact["id"], "previous_year"):
        print(prior["year"], prior["value"], prior["citation"])
    series = evidence.related_facts(fact["id"], "same_series")
```

Each node has an `id` and `type`. A numeric fact reuses its cell ID, a row reuses its chunk ID, and a table reuses its physical table ID. Follow `in_row` and `part_of` to the source, `child_of` to the immediately enclosing row and `continues` to a verified previous table part. A `supported_by` link identifies the passage supplying a status footnote. A shared subject identifies matching source labels. Identical labels in separate tables can have different meanings.

Each directed edge has `source`, `type` and `target`. Call `related_facts(fact_id, relation, limit=10)` to get the other matching cell records, including their source citations. Omit the limit for all matches.

| Relation for lookup | Meaning |
| --- | --- |
| `same_series` (default) | Other observations on the same explicit year axis in chronological order. The series stays within one physical table and preserves the other dimensions. Duplicate periods suppress the ambiguous series |
| `previous_year`, `next_year` | Consecutive years only. A `previous_year` edge may include the exact decimal `normalized_change` from the older value to the newer one. Percentage changes here are differences in percentage points |
| `same_row`, `same_subject`, `same_measure`, `same_unit`, `same_year`, `same_status` | Other facts linked to a shared node. Shared context alone does not establish comparability |
| `components`, `totals` | Source operands of checked sums, or totals using the selected cell. Pass `rule="gender_total"` or `rule="nationality_total"` to isolate one breakdown when a total has both. Combining both would count the total twice |
| `numerator`, `denominator`, `as_numerator`, `as_denominator` | Ordered operands and reverse links for a checked female share |

Calculation edges preserve the arithmetic rule, status and zero-based `check_index` into the target fact's table checks. Only complete exact or rounding-compatible checks with released operands contribute links. Repeated period headers and mirrored year labels marked `period_label` stay outside comparisons. Graph relations describe printed evidence and checked arithmetic. They do not establish causation.

### Statistical reports and table review

#### Assigning printed values to cells

Run `parse()` on the original PDF to use the geometry. A saved parse can retain an earlier assignment, but a matrix by itself cannot recover lost word positions.

* In merged numeric rectangles, the reader minimizes the sum of squared distances from the printed word centers to cell centers, normalized by cell dimensions. It assigns every word once and permits at most one word per slot. A neighboring slot needs physical overlap near the divider. Each competing group is solved exactly by dynamic programming with a mask of occupied slots. A group larger than 14 words or 16 candidate slots, an infeasible assignment or a near tie leaves this repair unapplied. The result must still agree with the table text. Missing cells stay empty.
* For weak ruled tables with labels on both edges, a shortest-path solver groups adjacent printed lines. It scores the vertical alignment of both labels with the numeric baseline and the cost of wrapping. It respects horizontal dividers, allows section headings and prevents duplicate measurements in a cell. It rejects incomplete paths and near ties. This fallback can run without a layout model when the native table contains a vertical stack of numbers.
* The second solver stores approximate printed number bounds in `table.value_boxes` keyed by zero-based `"row:column"`. These boxes use visible PDF points from the upper left. They survive ZIP round trips. In evidence JSON, the corresponding table fields are `valueBoxes` and `assignment_method`. Only released numeric facts receive `value_bbox`, along with physical `row_labels`, `column_path` and applicable `section_labels`. The quality report counts these tables and their released measurements in `assigned_tables` and `assigned_numeric_cells`. These counters cover the ruled row fallback only. The original arithmetic checks and exclusions still apply.

* The row solver penalizes a font change inside a wrapped label. For overlapping Latin words at the left edge, the numeric baseline can distinguish the current name from the previous line's continuation. Partial horizontal rules can identify a merged group label. Repeated categories under separate indicators retain their section labels.
* Repeated fill boundaries can supply a grid when printed lines are absent. This fallback requires multiple years and a label for each row. A raised footnote prefix is separated only with a matching note and a reconciled total. The table retains `number_notes` and the fact retains `value_note`.
* When male, female and combined percentage distributions each total 100 at the printed precision and pass the range checks, arithmetic checks run down those columns. For retrieval, include the indicator, group, row label and all relevant header levels to distinguish repeated measurements.
* For a detached header, the reader assigns numeric words to header slots using the same minimum-cost solver. A vertical merge containing independently numbered names is split only when both sides and their printed row coordinates agree. Repeated bilingual section codes and their spanning descriptions supply context to every year of the same cycle. The original cells remain available for inspection.
* Call `evidence.label_conflicts()` for a cross-table review of annual series. A finding reports a closed permutation of labels with the same periods, measure, unit, scale and distinctive numeric series. It includes both sets of fact IDs. Treat findings as review leads. The function never swaps values or suppresses printed observations.

```python
from realsoft_pdf import parse

evidence = parse("yearbook.pdf").pre_ingest()
for fact in evidence.table_facts:
    if "value_bbox" in fact:
        print(fact["citation"], fact["row_labels"], fact["column_path"], fact["value"], fact["value_bbox"])
```

Use `retrieval_passages.jsonl` or `evidence.retrieval_passages()` for a first indexing pass. These exclude passages marked `requires_review`. The full `passages.jsonl` and table matrices retain flagged material for review. A page can still have incomplete OCR or missing visual context. Check unresolved pages separately. The filtering applies to individual passages, not the whole page.

When changing table reconstruction, parse the original PDF again. A saved export cannot restore missing word coordinates. The parser can combine a separated header, rows and total when their printed column edges and numerical word positions agree. Table counts refer to detected regions after merging. They can differ from the number of numbered tables in the book.

* Use `column_paths` and `header_rows` for the resolved heading hierarchy. The original matrix keeps physical coordinates, including `spacer_columns`. Merged row labels can supply context to later rows through their explicit spans. Facts point back to the source label row. Matched year panels carry `year_row` and `year`.
* A row passage can include a nearby numbered caption and units. See `context_locators` and `context_rows` for provenance. Values remain literal strings. Count `table_facts` as cell records, including labels, rather than distinct statistical observations.
* `table_review_reasons` counts each reason separately. One table can have several. Inspect `review_reasons` and the table's page and locator. A table marked `requires_review` can still contain usable rows. Read `review_scope` for the release decision.

### Table confidence and partial rows

Use `evidence.retrieval_passages()` for searchable text and `evidence.table_facts` for eligible cells. Keep the original matrix, Markdown, CSV and full export for review. Rebuild the index from the new export when upgrading, since earlier pages can lose eligibility after a later page supplies a conflicting total.

* Table `review_scope` is `none`, `partial` or `table`. Parser flags, ambiguous headers and unreliable shared labels block the whole table. A malformed body row can be held independently. Packed values in a measure column are omitted where other usable measurements remain.
* A failed equation withholds its target and every contributing cell, including operands on earlier pages. Explicitly paired percentages are omitted with their amounts. A row with only labels or placeholders left is withheld. A correct check on the same value never overrides a conflict.
* `row_quality` records the physical row, status (`ready`, `partial` or `withheld`), reasons, `excluded_columns` and a column-aligned `cell_confidence` array. Blank cells have a null score. Partial passages include only eligible fields. Withheld passages stay in the full export for audit. The filtered text is built from physical cells even when fact generation or indexing is disabled.
* The evidence weights in `quality_report.confidence_policy` are heuristics. Exact arithmetic scores 1.00, accepted rounding 0.95 and unchecked cells 0.85. OCR pages cap these scores at 0.75. Withheld cells score zero. Row and table confidence average all populated body cells, including withheld ones. Passage confidence describes the original row. The scores have no probability calibration. Eligibility follows the checks above, independent of score thresholds.

```python
for table in evidence.tables:
    if table["requires_review"]:
        for row in table["row_quality"]:
            if row["excluded_columns"]:
                print(table["locator"], row["row"], row["status"], row["excluded_columns"])
```

### Statistical validation and selective visual review

For a given document, `evidence_id` identifies the page, block type and physical box rounded to a hundredth of a PDF point. Missing or duplicate boxes use the locator to disambiguate them. Table and figure IDs use this identity across tiers. Passages also include their text and row or offset in the ID. Use the citation from the current export for navigation. Regenerate older exports together when migrating stored IDs.

The quality report counts overlapping text copies of excluded table values in `quarantined_text_copies`. The original passages include `review_sources` with the parent table and row. These copies are excluded before sentence and relation extraction. Arithmetic mismatches include the signed printed-minus-computed difference. For labelled measurements the optional rounding bound tests a half-unit rounding hypothesis at each displayed precision. It cannot prove the cause or release a disputed cell.

For a year merged into an item heading, the native panel check requires consecutive years, consistent spacing and a matching adjacent column for every recovered value. Chart verification can then compare the recovered values with plotted positions and trace them to the table.

The parser can recover multiple numeric rows in a merged rectangle when the printed row and column boundaries separate the native words and the tokens agree with the raw cell. Detached side labels require a printed heading and row-by-row alignment. The original input PDF is needed for those geometry checks.

Each numeric fact retains its literal `value` and can include `numeric_value` as a decimal string with separators normalized. Missing values stay missing. The year can come from a column, an explicit year panel or an unambiguous caption. A complete alternating sequence of percentages and distinct year columns is recorded in `percentage_pairs`. The corresponding year is inferred from the adjacent heading. Units, age groups, nationality and gender are included when recognized. Verify these heuristics against the source when changing the corpus.

`checks` on a table records the rule, target and operand coordinates, observed value, expected value, tolerance and status. The library checks supported gender and nationality breakdowns, female shares and totals of flat categories. It skips missing operands, ambiguous axes and recognized non-additive measures. Integer counts require exact agreement. For decimals, `rounded` means the difference falls within the precision of the displayed numbers. This is a consistency check, not proof of correctness. Passing structural checks does not mean an equation was available.

`table_review.json` lists the affected rows, local conflicts and cross-page `linked_checks` with the originating table ID and zero-based check index. The original matrix and calculation remain available. Check `tables_checked`, `arithmetic_checks` and `cells_checked` for coverage. The quality report counts partially released tables and rows, fully withheld tables and rows, and excluded nonempty cells.

#### Where to start checking conflicting totals

`pre_ingest()` computes a statistical review plan in `quality_report["statistical_review"]`. A cell shared by two failed checks can be inspected once. For example, if both the gender and nationality breakdowns disagree with the same grand total, the plan can point to that total first. It may still be correct. Inspect the operands and source page before drawing conclusions. All disputed cells remain withheld.

```python
from realsoft_pdf import parse, plan_statistical_review

evidence = parse("book.pdf").pre_ingest()
plan = evidence.quality_report["statistical_review"]
print(plan["status"], plan["selected_cells"], plan["lower_bound"])
for cell in plan["cells"]:
    print(cell["page"], cell["locator"], cell["row"] + 1, cell["column"] + 1, cell["checks"])

# Also works on the dictionary loaded from an earlier pre_ingestion.json
plan = plan_statistical_review(evidence.to_dict(), max_nodes=20_000)
```

The binary set cover model minimizes the number of selected physical cells. Each `mismatch` requires at least one selected target or operand, including operands on earlier pages. The solver separates independent groups, builds a greedy cover and uses branch and bound with a lower bound from disjoint checks. Equal coverage favors printed targets, then source order. The default search visits at most 10,000 nodes per document. Groups with more than 256 connected mismatches keep their greedy cover. `optimal` means the minimum was proved. With `feasible`, all conflicts are covered and the minimum lies between `lower_bound` and `selected_cells`.

Rows, columns and check indices start at zero in JSON. Each check reference points to the originating table's `checks` array. The directory export includes the plan in `quality_report.json`. Use `evidence.rag_markdown(include_review=True)` to see priority markers in the audit appendix. The regular retrieval export omits these markers and withheld values.

#### Local table completeness checks

Before selecting Terra targets, PDF parsing checks every extracted table, including previously unflagged matrices. Inspect `page.processing["table_completeness"][table.locator]` or the evidence table's `completeness` field. The check uses positioned PDF words, printed headers and recurring row and column positions. A scan with no usable text can trigger a review based on grid lines alone.

* `recovered` records a local reconstruction, its source dimensions, label column and original bounds. The original text remains on the table. Regular row and column gaps, detached label strips and packed rows require agreement with printed evidence. All normal pre-ingestion review rules still apply.
* `matched` indicates a matching grid. `numeric_coverage` and `contextual_numbers` compare token counts and values only. Shared year legends and detached percent signs can contribute to the latter. Neither proves the correct assignment of every value.
* `conflict`, `missing_band`, `collapsed_rows`, `ruling_gap` and `review` retain the original matrix for review. `inconclusive` leaves prior checks in effect. Missing evidence never supplies new numbers.

#### Optional page context for a failed table

The parser runs locally by default. To review one flagged table, `realsoft_pdf.table_review.review_table` accepts two callbacks. The first sees a PNG of the entire page and a point inside the failed region. It identifies the header, first and last row, row count and table bounds. The second receives a separate image of the table and its proposed layout. A detected pair of year columns around a label strip is also checked against positioned PDF text, row by row, in physical column order.

The source checkout includes `tools/terra_table_review.py`. For unresolved targets it sends the **whole selected page** and then its resolved crop to GPT-6.1 Terra. This is a separate, explicit operation for pages approved for external processing.

```python
import pymupdf
from realsoft_pdf import parse
from tools.terra_table_review import review_with_terra

def inspect_failed_table(path, locator):
    evidence = parse(path).pre_ingest()
    target = evidence.visual_targets()[locator]
    with pymupdf.open(path) as pdf:
        return review_with_terra(pdf[target["page"] - 1], target)
```

Check `status` and `reason` before using a reading. `source_match="positioned_rows"` means the year headers, row labels and values match the positioned text. Other candidates require manual checks against the source. Confirm units, time periods and conflicting bilingual labels before use. All records retain `requires_review=True` and stay outside the index.

#### Numbered groups and continued tables

Run `pre_ingest()` with all pages of the table in physical order. The reader recognizes explicit row patterns such as `1 North`, `A) Area`, `1. Town` and their Arabic equivalents. It checks the grand total against the numbered groups once each. The check does not validate every child value. The original page tables stay separate. A child passage includes the parent labels and both passages and facts carry zero-based `ancestor_rows` within that page table.

An explicit `تابع`, `Contd.` or `Continued` heading can link consecutive parts with identical column paths, matching table numbers and matching detected unit strips. Numbered groups must continue in sequence. A continuation beginning in the middle of an unlabelled group needs review. Flat tables with matching table numbers can end on a page containing just the total. For unnumbered flat tables the fallback requires at least two tested columns and exact agreement across all of them.

For each `hierarchical_column_total` or `continued_column_total`, read `target` and `operands` in the current table. Each entry in `prior_operands` identifies an earlier table by ID, page and its own zero-based cell coordinates. The original two-page flat fields `previous_table_id` and `previous_operands` remain available. A discrepancy leaves the printed number unchanged. Missing group amounts, incompatible continuation evidence and ambiguous row numbering are flagged for review.

For configured Terra review, use `parse(path, tier="advanced", config=config)` with image analysis enabled. The library checks the selected pages together before sending flagged table and chart crops for review. `on_vision_progress(done, total)` reports this separate stage.

Basic in `ocr_mode="auto"` reviews flagged table and chart crops on pages that still need OCR when Terra is enabled or a `vision` reader is supplied. The review appears in `vision_review` and stays out of searchable evidence until independently verified.

Inspect `vision_review` on the corresponding table or figure. It includes the crop digest, task and outcome. Incomplete generations, errors, blank grids and mismatched chart categories stay visible in the audit. A model suggestion alone never releases a value. ZIP exports preserve the attempts so reopening or exporting evidence needs no model. Use the Python API below for a bounded manual selection of flagged tables or charts.

```python
from realsoft_pdf import TerraReader

reader = TerraReader()
pending = [t["locator"] for t in evidence.tables if t["requires_review"]]
suggestions = evidence.vision_candidates(reader, locators=pending[:2], limit=2)
```

### Oman yearbook regression

Save both the evidence directory and the JSON document in it, then run the benchmark from the PDF library checkout.

```python
from realsoft_pdf import parse

evidence = parse("book2025.pdf").pre_ingest()
folder = evidence.save("yearbook-run")
evidence.save(folder / "pre_ingestion.json")
```

```sh
python tools/check_yearbook.py book2025.pdf yearbook-run/pre_ingestion.json --report yearbook-run/benchmark.json
python tools/yearbook_report.py book2025.pdf yearbook-run yearbook-run/review.html
```

The benchmark verifies the PDF digest and export identity. It compares 2,858 cells in 31 selected regions against positioned PDF tokens, including negative values and printed dashes, and checks 50 anchors for values and context. It also checks fact coordinates, header paths, links to passages, the evidence index, and the adjacent `retrieval_passages.jsonl` when present. A standalone JSON run reports the file check as null.

`tools/yearbook_questions.json` contains 62 Arabic and English questions with expected outcomes and explicit lookup criteria. After lookup, `tools/yearbook_sources.json` checks each operand against its pinned page region and cell, series label or map sector. The source check also covers ambiguous answers and abstentions. Three tests ask what an unlabelled bar alone supports. Six further questions require the exact period, chart, linked table and cell. These tests evaluate evidence availability before retrieval.

For a paired run prepare a reference folder containing the original `book.zip` and `book/pre_ingestion.json`. Use a new output folder. Both tiers read 44 pages including neighbours. The whole-book check substitutes 18 target pages into the reference archive. The untouched archive serves as a control and can fail newer checks if its extraction predates a repair.

```sh
python -m tools.compare_yearbook_tiers book2025.pdf reference comparison --config config.json
python -m tools.compare_yearbook_tiers book2025.pdf reference comparison --compare-only
```

In `comparison.json`, inspect raw failures, matched IDs, source checks, review scope and recorded model calls. The comparison distinguishes the original 19 cases from the two linked tables. Each tier's `reviewed.json` uses the current evidence checks on the saved parse. These partial documents are for evaluation.

The visual checks match line keys to strokes by color and record the key and label boxes in PDF points. A known legend does not make an estimated value exact. A chart with an unresolved series or an unverified source stays out of retrieval. Run with the default image analysis and include adjacent pages for cross-page checks. The hospital map requires the printed sector key, two distinct rendered colors, matching bilingual locations, year, individual counts and sector totals from the preceding hospital table. Its source fragments remain in the map's `chart_data`. The map on page 25 is a separate raster image and remains unresolved.

The evidence directory includes `visual_verification.json` with review reasons, legend positions and source comparisons. The optional self-contained Arabic HTML report combines rendered pages, chart crops, arithmetic differences and the question results. Its page notes are specific to the pinned PDF.

`tools/yearbook_review.json` records the 106 original review regions on 62 pages. The report matches them by physical overlap on the same page. Several original fragments can map to one table. Captions and prose have separate text checks. A clipped border counts separately. The benchmark also checks known arithmetic disagreements, two-page totals, and the isolation of unresolved tables. It exits with a nonzero status on a regression. Keep the original region fixture fixed when changing the parser.

A passing run measures agreement on this sample. It does not establish whole-book accuracy. Consult `quality_report.json` and `table_review.json` for unresolved pages and tables. The complete JSON retains evidence for review. Only the filtered passages are eligible for retrieval.

### Optional relation extraction

Pass `doc.pre_ingest(generate=my_generate)` in Python. The callable receives one prompt string per eligible prose passage and returns a JSON array as text. It controls which model runs and where data goes. Only use a provider authorized to process the source. No model is contacted by default. An example response for “Ali founded Atlas in 2020.” would use the actual sentence ID supplied in the prompt.

```json
[{"subject":"Ali","predicate":"founded","object":"Atlas","sentence_ids":["p_example:s0"],"qualifiers":{"year":"2020"}}]
```

The library checks sentence references within the passage and requires literal support for each field and qualifier value. It discards duplicates and flags rejected records or malformed responses. These checks cannot prove that a relation is true or that all exceptions survived. Generator exceptions propagate to the caller. Use `extract_triples=False` to disable calls explicitly. Passages are required. Sentences and the generator are required when requesting triples. Disable other optional outputs with `extract_sentences=False`, `extract_table_facts=False` or `build_index=False`.

## Arabic books and statistical reports

```python
from pathlib import Path
from realsoft_pdf import parse

book = parse("yearbook.pdf", config=Path("config.json"), batch_size=20)
for block in book.search("المحافظات والولايات"):
    print(block.page_number, block.locator, block.bbox)
    print(book.read(block.locator).text)
for group in book.table_groups:
    print(group.row_sources, group.combined().cells[:2])
book.save("yearbook", join_tables=True)
```

The standard export includes an offline Arabic reader at `book.html` and searchable source blocks at `blocks.json`. The reader labels physical and verified printed numbers separately. Each page exposes `printed_page` and `outline` when supported by the document. Reading by locator uses the saved export and does not invoke OCR.

### Arabic text and search

The public `normalize_digits(text)` helper converts decimal digits to ASCII in place order. It preserves the number of characters, leading zeros, punctuation and superscript note markers. Use it on identifiers as well as quantities.

```python
from realsoft_pdf import normalize_digits

assert normalize_digits("٠١٢٣٤٥٦٧٨٩") == "0123456789"
assert normalize_digits("ملف ۰۰۷/٢٠٢٣⁽¹⁾") == "ملف 007/2023⁽¹⁾"
```

Markdown, RAG Markdown and embedding text use ASCII digits and numeric punctuation, so `−١٬٢٣٤٫٥٠٪` becomes `-1,234.50%`. Conversion precedes delimiter escaping and final token counting. Queries, period filters and comparison baselines accept both spellings. The original PDF, source passage text, table cells, CSV and literal fact `value` remain available. When a table fact needs conversion, `ascii_value` holds its display spelling. Use `numeric_value` for arithmetic.

Native PDF digit runs sometimes arrive in reverse order. The reader uses distinct glyph positions along the printed line to recover those runs. It leaves ambiguous overlaps alone. Plain strings and OCR text are never reversed by the digit converter. Reparse the original PDF to recover glyph order from a previous extraction.

| Block field | Example | Use |
| --- | --- | --- |
| `original_text` | إجمالـي الصَّادرات السِّلعية | Audit native Arabic text before font and reading-order repairs. |
| `text` or `repaired_text` | إجمالي الصَّادرات السِّلعية | Display, quotations and source offsets. |
| `normalized_text` | اجمالي الصادرات السلعية | Search across spelling, spacing and digit variants. |

The reader uses glyph positions to separate words, restore standalone years and remove coincident duplicate lines. It keeps explicit spaces even when Arabic glyphs overlap. A clear off-centre gutter can separate two columns with overlapping vertical ranges. Ambiguous gaps stay unchanged. The original text is optional. OCR, older exports, table cells and blocks whose source boundaries cannot be matched may have no original. Reparse the source PDF to apply new layout repairs.

```python
from realsoft_pdf import normalize_for_search

assert normalize_for_search("إجمالي٢٠٢٥ −١٢٫٥٪") == "اجمالي 2025 -12.5%"
evidence = book.pre_ingest()
for hit in evidence.search("اجمالي"):
    print(hit["citation"], hit["text"])
```

`book.search()`, `book.window(query=...)`, Gradio and the local SQLite library share the lookup rules. Opening an older index upgrades its search keys from the saved text. Header comparisons and numeric checks keep their stricter rules. Only passages eligible for retrieval get a `normalized_text` key in evidence exports. Use `evidence.search()` for this filtered view. Offsets always refer to display text.

```sh
realsoft-pdf parse book.pdf report --config config.json --batch-size 20 --join-tables
realsoft-pdf read report --search "المحافظات والولايات"
realsoft-pdf read report --locator page:32:table:0
```

The reader keeps individual CSV files and adds joined exports for consecutive tables with aligned boundaries, matching column headings and a repeated title or continuation marker. Each joined row maps to the source page and one-based original row. A changed set of columns, for example a continuation with different years, remains separate. The parser checks positioned numbers against ruled columns. Dense rows can be recovered even when the PDF stores several values as one cell. Verify totals before using the output for analysis.

`parse` also accepts raster images supported by the local renderer. It wraps them as temporary pages. OCR requires the same offline assets as scanned PDFs. A large selection runs in bounded batches and returns one in-memory document. Use page ranges if memory is limited.

## QR codes

`parse` decodes visible QR codes locally with ZXing-C++ during image analysis. This works for vector artwork and raster images, including scanned pages and rotated placements. The parser never opens a URL or executes the content. Small, damaged or low-contrast symbols may be unreadable. Disable the visual pass with `image_analysis=False` or `export --no-images`.

```python
from realsoft_pdf import parse

doc = parse("book.pdf")
for code in doc.qr_codes:
    print(code.page_number, code.value, code.encoding, code.bbox)
```

Each placement has its own locator. `page.qr_codes` returns just that page's results. Text values keep their original digits. Leading and trailing line breaks are removed from the display value and retained in `original_text` when present. Binary values use Base64. The `qr_code` block survives ZIP export, and Markdown quotes the payload as data. Pre-ingestion includes a separate passage with `qr_code.value`, a source citation and a searchable chunk. In low-level `extract` results, look for `locatorJson.kind == "qr_code"` and read `textContent`. A QR code does not resolve an OCR review flag.

## Extract, repair and render

```python
from pathlib import Path
from realsoft_pdf import extract_pdf_document, render_pdf_pages, repair_arabic_pdf

source = Path("book.pdf")
result = extract_pdf_document(source, start_page=1, max_pages=20)
if result["ok"]:
    print(result["coverage"], result["needsVlmPages"])
    for unit in result["units"]:
        print(unit["locator"], unit["textContent"])

changed = repair_arabic_pdf(source, Path("book-copy.pdf"))
previews = Path("previews")
previews.mkdir(exist_ok=True)
images = render_pdf_pages(source, [1], previews)
```

The command line offers the same operations. Extraction writes JSON to standard output. Page numbers are one-based physical pages. You can also run the CLI as `python -m realsoft_pdf`.

```sh
realsoft-pdf repair-arabic book.pdf book-copy.pdf
realsoft-pdf extract book.pdf --start-page 1 --max-pages 20
realsoft-pdf export book.pdf export --pages 1,3-5 --ocr-mode txt
realsoft-pdf export book.pdf export-layout --tier basic --config config.json
realsoft-pdf render book.pdf previews 1 2
```

## Arabic text

The native reader uses glyph positions from the current page. It orders Arabic words from right to left within the same line, keeps numeric and Latin runs anchored, and leaves overlapping word boxes in source order. For parallel Arabic columns it reads the right column first and keeps full-width tables between sections. Word positions within table cells are processed separately so that labels and values stay in their physical columns. The extractor can also recover a missing space in a narrow, single-width font subset when the embedded TrueType offsets prove the glyph has no outline.

Some readers reverse the letters of a multi-letter glyph during right-to-left layout. For example, copying المحافظات والولايات can yield املحافظات والواليات. The library replaces eligible ToUnicode destinations with single Arabic presentation forms whose Unicode compatibility decomposition reproduces exactly the original letters. It also recovers missing maps for simple Type 1 subsets whose complete encoding explicitly names the Arabic characters. It leaves ambiguous encodings, numbers, and sequential ranges unchanged.

Extraction uses a private temporary PDF when the requested pages need these changes. It expands presentation forms to normal letters in evidence and preserves physical page and box references. Use the separate repair operation to give readers a copy they can select text from. It refuses existing destinations, encrypted PDFs and documents flagged as signed. The return value counts changed or newly mapped font entries. A font can be reused on many pages.

For a single glyph representing three or four Arabic letters with no exact presentation form, such as ريال, the export writes the letters in visual order for PDFium. A CMap comment identifies these entries so that re-ingestion can restore their logical order. Keep the original for archival use. Third-party tools that rewrite font maps may discard comments, and text selection varies between readers. The library does not infer unknown table values or add OCR overlays.

For missing Identity-H maps, the engine uses the embedded TrueType cmap, unambiguous mappings from identical glyph outlines in the current selection, and a compact set of verified simple-outline fingerprints. There is no host font lookup. A fingerprint contains no glyph drawing or font file. Missing, ambiguous or unsupported encodings can require OCR. The separate repair operation applies the same font evidence without overwriting its input.

## Layout and local OCR

### Per-file usage

```python
from realsoft_pdf import parse

doc = parse("book.pdf")
print(doc.usage)
evidence = doc.pre_ingest()
print(evidence.usage)  # Also in document.usage inside pre_ingestion.json
```

Each Auto page starts with native extraction at Flash. Escalation is per page.
A document requested with `tier="auto"` keeps `auto` in its citations and cache
key so a saved Basic result cannot silently satisfy an Auto request.
Existing archives retain their original tier and remain readable.

| Stage | When it runs |
| --- | --- |
| Flash | Inspect native content and geometry. Blank and straightforward text pages finish here. |
| Basic | Use selective layout for complex reading order, tables or graphics. Apply OCR to damaged text, scans or uncovered image panels when needed. |
| Standard | After cross-page checks, submit flagged tables and charts and unread formula crops to the configured visual reader. |
| Advanced | When a supported visual result remains incomplete, rejected or conflicting, reuse the first layout pass, inspect four overlapping tiles and retry changed crops once. |

`doc.usage["final_tiers"]` gives the number of pages stopping at each stage.
For each selected page, `tier_path` and `tier_reasons` explain the decisions.
`layout_calls` includes tile calls. `layout_unavailable` and `blocked_reason`
explain resource limits. A missing optional model leaves the available evidence
in place. Unreadable prose remains marked for OCR when the visual reader has
no supported region. Table and chart suggestions stay under review. Configuring
Terra enables external review for the selected document. Explicit tier and OCR
settings are available to Python, CLI and API callers.

The PDF reader, task status endpoint, CLI and Python output report actual work.
JSON and ZIP include the counters under `extensions.realsoft_pdf.usage`.
Only the live parse reports wall-clock `elapsed_ms` so repeat exports stay stable.

- `details` reports each selected page, original source page, route, layout, OCR calls, line retries, VLM calls and issues. A split source page can produce several records.
- `ocr.pages` identifies physical pages. `ocr.calls` counts detection, recognition and Tesseract attempts separately. An unavailable recovery worker does not count as successful OCR. See `unresolved_pages` and the recovery status.
- `vlm` counts table, chart and formula requests and records token counts when the reader reports them.
- `llm` counts relation-generation callbacks during `pre_ingest(generate=...)`. Plain JSON strings remain supported. A response with `output_text` and `usage.input_tokens` and `usage.output_tokens` also records token counts. Unknown counts after a call are null. With no calls they are zero.
- `pre_ingestion` counts evidence records, chunks, numeric facts, sentences, triples and graph nodes and edges. Retrieval, embedding and answer generation occur outside this file report.

### Automatic page and region selection

The default `ocr_mode="auto"` keeps usable native text, grids and chart evidence. It skips OCR on structurally empty pages. Full scans and scans with small native overlays use a bounded Tesseract pass when configured. If no new readable blocks survive, one alternate resolution is tried when the page size permits. OCR uses unrotated crop-relative coordinates on a temporary page and returns display coordinates through the normal block API. The source PDF remains unchanged.

For mixed pages, the reader looks for isolated raster panels with text-like ink on a light background. It skips panels intersecting native evidence or other qualifying image layers. It probes at most 16 candidate images and reads at most four panels per page. A panel must occupy at least 2.5% of the page and measure at least 72 by 18 PDF points. Each accepted line must match in content and position at two resolutions. Conflicting lines stay out of the result. The eight-second panel budget is checked between calls and cannot interrupt a running Tesseract call. Composite illustrations, photos, small labels and text on dark backgrounds may need visual review.

Mixed-panel verification needs both Arabic and English Tesseract assets. Without them, a selected panel remains unresolved and native blocks stay available. The full-page worker never overrides a rejected panel. `ocr_mode="txt"` skips OCR. `ocr_mode="ocr"` explicitly runs the local ONNX reader. It retries weak lines or possible missing tokens at a second scale, with up to eight line retries per page. In automatic recovery, differing numeric tokens between scored ONNX lines and Tesseract prevent verification.

```python
from pathlib import Path
from realsoft_pdf import parse

doc = parse("report.pdf", config=Path("config.json"))
for page in doc.pages:
    print(page.page_idx + 1, page.status, page.processing)
quality = doc.pre_ingest().quality_report
print(quality["page_routes"], quality["ocr_issues"], quality["ocr_recovery"])
```

`Page.processing` records the route, layout use and applicable counters, issues and worker outcome. `attempts` counts initial Tesseract and panel reads. `line_retries` counts ONNX re-reads. Saved results retain this metadata. Older exports load with an empty dictionary. The low-level extractor exposes `pageProcessing` separately from the original three-state coverage contract. A truly empty page can still have legacy status `needs_ocr` there. The Python parser marks it `blank`.

The default is `auto`. Python, the CLI and the HTTP API also accept explicit `basic`, `flash`, `standard` and `advanced` options. Basic uses embedded text, drawing geometry, visible raster placements and configured layout detection. For layout detection, place PP-DocLayoutV2 `layout.onnx` and `layout.yml` in the same model directory. The model must return eight values per region including reading order. With no local model directory, basic can read native PDFs and records `layout=false` on the page. A configured directory must contain both files. Explicit layout page selections and both vision tiers require the layout model. Flash can run without layout files. Layout detection groups composite illustrations, extracts detected charts as crops, orders matched regions and identifies aligned cells within detected tables. Ambiguous grids can remain as text. Scans, complex maps and unusual typography can need manual review. These modes run locally on PDFs.

When layout detection is active, Basic and Flash can rebuild weak numeric grids from the PDF's own ruling lines and glyph positions. The pass follows the dominant text direction and uses recurring numeric columns and distinct header paths to decide whether to replace a fragment. It also checks embedded CFF contours for evidence of split Arabic letters on damaged pages. The pass skips forced OCR. It preserves the page status and stores displaced text in the replacement table's `original_text`. Check `page.processing` for `ruled_grids` and `restored_lines` when recovery was applied. Review flags and arithmetic checks still apply during pre-ingestion.

The local detector and recognizer run on CPU by default. Run `realsoft-pdf doctor --config config.json` to see installed providers and model files. Under the local configuration object, set `"onnxProvider": "auto"` to prefer an available local accelerator or request an installed provider by name. Put a compatible PP-OCR text detector in `models/detection.onnx`, the Arabic PP-OCRv5 recognizer in `models/recognition.onnx`, and its matching dictionary configuration in `models/recognition.yml`. Set the revision to identify your installed files.

```json
{
  "version": 1,
  "local": {"modelDirectory": "models", "modelRevision": "arabic-v1"}
}
```

```python
from pathlib import Path
from realsoft_pdf import extract_pdf_document, use_pdf_runtime

with use_pdf_runtime(Path("config.json")):
    result = extract_pdf_document(Path("book.pdf"))
print(result["coverage"], result["needsVlmPages"])
```

The CLI accepts `realsoft-pdf extract book.pdf --config config.json`. Relative paths resolve from the configuration file. For optional Tesseract verification, add an `ocr` object with `tessdataDirectory` pointing to Arabic and English trained data and `revision` identifying the files. Use `parse("scan.pdf", ocr_mode="ocr", config=Path("config.json"))` to run the ONNX reader directly. Without OCR assets the native parser keeps unresolved pages visible in the coverage report.

Always verify OCR of maps and small text. The library does not infer missing table values or add OCR overlays.


## Chart evidence

Native vector analysis works without a layout model. It uses word and drawing positions, printed ticks, curve endpoints and sector angles. It supports annual and fiscal-year charts, grouped and stacked bars, signed line plots, mixed chart types, two value axes and multiple pie charts on rotated pages. Raster-only graphics can require the optional visual model. Some charts have no usable scale, and partial results are possible.

When a detected chart has a complete printed month or quarter axis, `parse()` can also match its numbers by position. The chart keeps the original crop along with the coordinates of each value and period label. Indicator cards expose `visual_facts` with their printed values, labels, years when present and PDF coordinates. A printed percentage is linked to the two comparison years when its magnitude agrees with the printed values at their published precision. Visitor totals keep their printed units and scale. Occupancy figures associate each percentage with its governorate and the printed reporting period. The crops and structured data survive export and reload. Ambiguous chart labels keep the chart in review.

With image analysis enabled, a page marked `needs_ocr` keeps its source image. When the page combines several images or other visible content, the export adds a full-page `source_page` image for review.

The `charts/index.json` file records chart locations, series, source table references and any discrepancies. CSV files contain printed labels or matching table values. A separate `-estimates.csv` records geometric estimates. Missing percentages remain blank in the printed data. Check `requires_review` and `method` before using a series. OCR and model candidates are not authoritative data.

```python
from realsoft_pdf import ParseResult

result = ParseResult.load("yearbook")
for chart in result.charts:
    print(chart.page_number, chart.chart_data, chart.requires_review)
print(result.content_list()[0])
result.annotate_pdf("yearbook.pdf", "reading-order.pdf")
```

Use the original PDF when annotating. The review copy contains the selected pages in reading order, numbered rectangles and source locators in annotation comments. The export can be read back for searching, rendering and chart inspection without access to the models. Keep its JSON, images and CSV files together.

```sh
realsoft-pdf export yearbook.pdf yearbook --annotated --config config.json --layout-pages 25,54,308
```

Here the optional model runs on just three physical pages. Native text extraction, vector recognition and table analysis still cover the full book. Omit `--layout-pages` to run configured layout inference throughout.

## Terra visual review

Install `realsoft-pdf[terra]` and set `OPENAI_API_KEY` in the environment. Add `"terra": {"enabled": true}` to a PDF configuration used for documents approved for external processing. Auto, Standard and Advanced can then submit selected chart, table and formula crops to [GPT-6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra). Basic can submit flagged table and chart crops from unresolved OCR pages. A configuration without `terra.enabled` keeps document processing local by default. The optional calls use the OpenAI Responses API with `store: false` and can incur API charges.

```json
{
  "version": 1,
  "local": {"modelDirectory": "models", "modelRevision": "arabic-v1"},
  "terra": {"enabled": true}
}
```

```python
from pathlib import Path
from realsoft_pdf import parse

result = parse("book.pdf", tier="standard", config=Path("config.json"))
print(result.vision_reviews)
```

The review screens categories, column names, source values and geometric tolerances. Table and chart readings remain review candidates. Downloaded archives retain the attempts, so reopening one needs no API access.

For withheld vector charts, inspect `verification.point_audit` for supporting source cells, conflicts and missing labels. It uses nearby extracted tables only. Locations in point comparisons are zero-based, while the original chart source references use one-based rows. Derived SITC shares and sums of airport arrivals and departures are for review only. A plotted value with a conflicting scale remains withheld. For verified conversions, `source_divisor` maps the original table amounts to the plotted scale by division. The displayed evidence retains the original amounts and units.

To repeat the focused comparison, use the original yearbook reference folder, the previous paired tier exports with eleven flagged charts, and a fresh destination. The first command evaluates both tiers on 17 pages. The second reads the original 11 crops, including charts that the new parser can resolve without model inference. The last command compares those readings using the same screening rules and replays the whole-book checks with the remaining pages held fixed.

```sh
python -m tools.compare_chart_tiers book2025.pdf reference verified-tiers chart-validation --extract-only --config config.json
python -m tools.check_chart_vision verified-tiers/advanced/parsed.zip chart-validation/vision.jsonl
python -m tools.compare_chart_tiers book2025.pdf reference verified-tiers chart-validation --compare-only
```

Basic layout detection retains equation crops and native text. Terra attempts LaTeX transcription for unread formulas and structured readings for flagged tables and charts. Formula recognition can be disabled with `--no-formulas`. Arabic reading order, text repair, OCR and native statistical tables use the local engine.

## Documents and local processing

Pass a path, bytes or a binary stream to `parse`. Specify `file_suffix="docx"` for anonymous Office bytes. The stream is read from its current position. PDF and supported raster bytes are detected automatically. Use `parse_many(paths)` to iterate over source and result pairs, including an exception for each failed input. Use the context manager `with DocumentParser(config=path) as parser:` and `parser.parse_batch(paths)` to reuse the local layout model. Calls using the PDF runtime are serialized within a process. Use separate processes for parallel document workers.

| Source | Unit of reading | Notes |
| --- | --- | --- |
| PDF, JPEG, PNG, JPEG 2000, TIFF, WebP, BMP, GIF | Physical page or image frame | OCR requires local models for scanned text |
| DOCX, PPTX, XLSX | Explicit page break, slide or sheet | Reads text, rectangular and merged tables and common raster images. Spreadsheet formulas stay as text |
| HTML, HTM, SHTML, MHT, MHTML | Document | Reads embedded data and MIME images. No external downloads |
| ODT, ODP, ODS | Document, presentation page or sheet | Native XML text, tables and supported package images |
| EPUB, OFD | Spine entry or document page | Basic text and images. Complex styling, internal links and vector paths may be lost |
| TSV, CSV, TXT, MD | Grid or form-feed section | UTF-8, UTF-16 with a byte order mark and Arabic Windows encoding |
| DOC, PPT, XLS, RTF | Text stream, slide records or sheet | Install `.[legacy]` from source. Legacy Word and PowerPoint support is best effort for unencrypted binary records, without a page layout guarantee |

Native document readers skip visual model inference. They retain logical text and omit synthetic coordinates. Word pagination depends on explicit breaks. Use PDF when exact print coordinates matter. Always review merged cells and old binary Office files against their originals.

For unusually tall pages or screenshots, pass `split_long_pages=True` or `--split-long-pages`. The engine chooses low-ink seams for upright pages taller than three times their width. Page ranges then address the split pages. Each `page_sources` entry records the original one-based page and top and bottom coordinates. Leave splitting off for original-layout export and annotations.

The optional `advanced` tier adds four overlapping high-resolution layout passes on each selected layout page and selective visual review on unresolved tables and charts. It uses the standard tier's assets and can be substantially slower on CPU.

## Portable results and citations

```python
from pathlib import Path
from realsoft_pdf import parse, ParseResult

book = parse("book.pdf", page_range="1,5-7")
window = book.window(page=5, limit=4000)
if window["next_offset"] is not None:
    more = book.window(page=5, limit=4000, offset=window["next_offset"])
if window["blocks"]:
    citation = window["blocks"][0]["citation"]
    Path("evidence.png").write_bytes(book.crop("book.pdf", citation))
Path("book.zip").write_bytes(book.render("zip"))
saved = ParseResult.from_zip(Path("book.zip").read_bytes())
Path("copy.docx").write_bytes(saved.render("docx"))
Path("original.pdf").write_bytes(saved.render("pdf", source="book.pdf"))
```

Use the same selection and parse settings when continuing. Citations use the input SHA-256, tier, page and one-based block ordinal. The source digest is checked before PDF crops and original-layout export. A different page split, model or parser version can change ordinals. Keep the bundle with any citations. Use `ParseResult.from_json(book.to_json(), assets)` or `ParseResult.from_dict(book.to_dict(), assets)` for new intermediate records with a mapping from relative image paths to bytes. Earlier saved folders still load through `ParseResult.load`.

| Render target | Result |
| --- | --- |
| markdown, html, latex | Unicode text. HTML embeds images and chart data. Markdown omits images by default. LaTeX refers to the exported images folder |
| docx, epub | Editable RTL Word document or an EPUB 3 archive in reading order |
| pdf | With an unsplit matching PDF source, retains selected original pages and repairs supported text mappings. Without a source, or with `layout="reflow"`, generates new pages with embedded fonts. Tables with previews use images in reflow |
| middle_json, structured_content | Dictionaries |
| content_list, content_list_v2 | Flat list or groups of source blocks by page |
| zip, latex_zip | Full result bundle or LaTeX with images. Typesetting LaTeX separately requires a compatible TeX installation with Amiri |

```sh
realsoft-pdf parse report.pdf slides.pptx exports
realsoft-pdf parse input-folder exports
realsoft-pdf convert export reader.epub
realsoft-pdf convert export download.zip --format latex_zip
realsoft-pdf read export --page 5 --source report.pdf --image page5.png
realsoft-pdf scan books.sqlite input-folder
realsoft-pdf search books.sqlite "المحافظات والولايات"
realsoft-pdf read books.sqlite --locator "doc:FULL_HASH/tier:auto/page:5/block:1"
```

The local index stores extracted content and image bundles in SQLite. Protect it like the originals. Pass `--force` to reparse after replacing local model assets. Use `--watch 30` to scan the top-level folder every 30 seconds until interrupted. Removing an input does not erase its index entry. `Library("books.sqlite").forget(ref)` removes that entry from the index.

## Local viewer and service

Install `.[server]` from source, run `realsoft-pdf serve --port 8765` and open `http://127.0.0.1:8765/`. Use `--config config.json` for models. This is a single-user local service. Keep it on loopback. Jobs live in memory and expire when the queue needs space or the process stops. The defaults allow four retained tasks and 128 MiB per upload. Use trusted files or run in an isolated worker with resource limits.

Send raw bytes with `Content-Type: application/octet-stream`. Use `POST /parse?suffix=pdf&format=zip` for immediate output or `POST /tasks?suffix=pdf` to queue. Both accept `pages`, `tier`, `ocr_mode` and `split`. Poll `GET /tasks/{id}`, retrieve `GET /tasks/{id}/read?page=1` and download `GET /tasks/{id}/result?format=epub`. Use `DELETE /tasks/{id}` to cancel queued jobs or release completed jobs. Running workers finish before removal. Health and the API schema are available at `/health` and `/openapi.json`.


## Source fidelity and service client

Pass `preserve_styles=True` or `--preserve-styles` for an extra native PDF pass. It marks bold and italic text only when a matching span and its style are unambiguous. Structured data retains individual text runs and cell styles. HTML, EPUB and Word use this metadata. Markdown and plain text stay searchable. HTML and EPUB inputs also retain inline emphasis and links between text anchors in the same book. Links to omitted pages may no longer resolve in a partial export.

With a layout model configured, Basic checks every nonblank page by default. Choose `tier="flash"` or `--tier flash` with automatic OCR to load the model only when a page needs it. Flash uses page geometry, tables, images, rotation and text quality to make this decision. Explicit OCR modes use all nonblank pages by default. Override the default with `layout_pages="auto"` for selective inference, `layout_pages="all"` for full coverage or a page range. The CLI accepts the same values via `--layout-pages`. Existing archives retain the extraction tier they were created with.

The service retains the uploaded bytes with each job for page and block crops. Remove finished jobs to release the source and result. The Python client defaults to loopback. Only point it at a trusted service where sending the document is authorized. An explicit remote address requires HTTPS. The client does not follow redirects.

```python
from realsoft_pdf import Client
from pathlib import Path

client = Client()
key = client.submit("book.pdf", pages="2,4")
client.wait(key, timeout=600)
try:
    part = client.read(key, page=2, limit=2500)
    if part["blocks"]:
        ref = part["blocks"][0]["citation"]
        Path("excerpt.png").write_bytes(client.image(key, ref))
    result = client.result(key)
    Path("selection.pdf").write_bytes(client.download(key, "pdf", layout="original"))
finally:
    client.remove(key)
```

The matching endpoints are GET /tasks/{id}/image with locator and optional dpi, and GET /tasks/{id}/result with format=pdf and layout=original. Use the original option only with unsplit PDF inputs.

## Fonts and licenses

The engine code is MIT licensed. The unmodified [Amiri regular and bold fonts](https://github.com/google/fonts/tree/main/ofl/amiri) are copyright 2010–2022 The Amiri Project Authors, distributed under the [SIL Open Font License 1.1](realsoft_pdf/OFL.txt). The wheel includes both TrueType files and their license. HTML includes embedded font data. DOCX embeds both fonts in the font table, EPUB includes them in the archive and the LaTeX ZIP includes the font files with relative paths. Some viewers can override a publisher's fonts. Plain Markdown, JSON and standalone TeX source contain no embedded typeface. PDF reflow uses the PDF renderer’s own embedded fonts.

## Gradio

Install the optional interface with `python -m pip install ".[gradio]"`. Run
`realsoft-pdf gradio --port 7860` and visit <http://127.0.0.1:7860/>.
On Windows, run `start-gradio.cmd` from this checkout to use its current
source. It prefers the workspace's Gradio environment, then the PDF
library's `.venv`, then Python on PATH. With no arguments it prints an
available loopback URL. Pass `--port 7862` to select a specific port.

For standalone Gradio testing, copy `.env.example` to `.env` next to
`start-gradio.cmd` and set `OPENAI_API_KEY`. The local interface reads it
again for each extraction. Refresh the page to see the current mode.
With a key, automatic extraction can send **whole pages** that still need
review to OpenAI Terra after local processing. API charges may apply.
The result shows request counts, failures and page numbers. With a blank
key, default extraction stays local. An explicit `terra.enabled: false`
disables this integration. An explicit `true` also permits a key from
the process environment. Hosted Gradio, injected readers, RAG and the
parser API do not load this file.

For hosted Gradio and the parser API, whole-page model review requires
`"terra": {"enabled": true, "pageContext": true}` in the runtime JSON.
The default for `pageContext` is false. This setting sends full images of
selected pages to OpenAI, including any unrelated content on those pages.
Use only for approved documents. Set `OPENAI_API_KEY` in the service
environment. The isolated Docker deployment has no external route by
default. Enabling the setting alone does not provide network access.

In automatic mode, full-page review also covers recognized infographics,
charts without linked source tables, large embedded artwork and candidate
vector illustrations, even when the text was readable and OCR was unnecessary.
The model may receive non-statistical artwork during discovery.
The model reads the page and proposes the row and column bindings.
For unresolved bindings a separate request can re-read the masked
cells against the source image. Both requests count as VLM calls.
The LLM counter covers text processing. The summary lists pages that
still require visual review. See `usage.details` for per-page reasons.

Gradio honors `--config` and an existing runtime configuration first.
Otherwise it looks for `config/pdf-parsers.json` in the PDF checkout,
then reads the sibling `../RealKnowledgeHub-FastAPI/config/pdf-parsers.json`
when present in this workspace. Model paths resolve relative to the selected
file. This discovery applies only to Gradio. Both readers choose automatic processing.
Gradio preserves bold and italic styles and keeps long pages intact. Its
`extract` queue takes three inputs in order, the file, page range and
extract-on-upload flag. Remove the former fourth tier argument from callers.

Use `--book book.zip` to offer
instant access to a trusted saved result. The book is available to any
local user of this interface. Uploads start extraction automatically and replace the previous preview. Set the page range before uploading, or turn off automatic extraction and press the extraction button when ready. Cancellation stops the worker at the next page boundary. Uploads and exports are cached locally.
Run `python -m pip install ".[gradio,vision,legacy]"` for the optional
vision and legacy document readers. Model weights are separate.
