# Benchmarks and quality evaluation

S3DYEH is evaluated with synthetic fixtures, Arabic and bilingual statistical reports, statistical yearbooks, and source-reviewed table geometry. This report records project-specific measurements used during the development of the 1.5 release line. The 1.5.1 documentation release preserves the extraction code and pinned model bundle of 1.5.0.

The historical document corpora and full source-cell reference data are not distributed with the Python package. The aggregate results below document the recorded evaluations and their scope. The automated tests and runnable synthetic examples are available in the source repository. Model-specific evaluation and weight provenance are also documented in the [public V6 model card](https://huggingface.co/s3dyeh/table-structure-v6).

## Release verification

| Check | S3DYEH 1.5.0 result |
| --- | ---: |
| Automated test suite | 819 passed, 0 failed |
| Fresh Python installation | Passed, Python 3.13 on Windows |
| Unauthenticated automatic Hugging Face download | 9/9 assets SHA-256 verified |
| Total model bundle | 290,453,716 bytes |
| Offline model cache reuse | Passed |
| Scanned-page OCR smoke test | Expected text and numeric values recovered |
| Public PyPI artifact verification | Wheel and source archive hashes matched local release artifacts |
| Public PyPI install and sample yearbook parse | Passed, two tables recovered from page 293 |

For the 1.5.1 documentation release, the complete test suite was repeated with **819 passed and 0 failed**. All eight Python README examples and the `export`, `pre-ingest` and `convert` command examples also ran successfully against a generated synthetic PDF with the local cached models.

The local test suite exercises PDF repairs, reading order, table geometry and recovery, column headers, chart handling, evidence review, retrieval, batch processing, the Python API and optional interfaces. The download smoke test used an empty model cache before the first parse and then repeated extraction after disabling network access to the model hub.

## Extraction regression corpus

A before/after run across 29 mixed statistical documents compared extracted pages, table locators, literal cell matrices, column-header paths, review flags, supported visual rows and recorded chart audits. The documents included yearbooks, trade reports, price and tourism bulletins, census publications and other statistical reports. Some PDFs were evaluated on selected pages, and others throughout their available page range.

| Item | Count |
| --- | ---: |
| Documents | 29 |
| Evaluated pages | 332 |
| Tables | 513 |
| Table cells | 32,913 |
| Eligible table facts | 24,890 |
| Chart point audits | 20 |
| Documents matching the reference extraction exactly | 29/29 |

All 29 documents retained their compared extraction outputs during the constants and hierarchy refactoring. This is a regression equivalence check against the prior parser output. The test does not establish independent correctness of every cell in the corpus.

An earlier full-corpus V4 refactoring regression covered 1,334 pages. All 1,334 pages completed, with identical extracted table cell matrices and table metadata before and after the refactor. The result verified preservation of the earlier extraction behavior and is included for historical context.

## 2025 yearbook chapter and section attribution

A separate full-document evaluation used a 386-page statistical yearbook (`book2025.pdf`) with the native/basic text extraction configuration. It compared raw tables, pre-ingestion cell data and quality fields, source positions and fact contents before and after the hierarchy change.

| Item | Before | After |
| --- | ---: | ---: |
| Pages processed | 386 | 386 |
| Table records | 315 | 315 |
| Tables linked to a section | 206 | 315 |
| Tables linked directly to document | 92 | 0 |
| Tables missing a parent | 17 | 0 |
| Source-derived sections | 67 | 84 |
| Recorded table facts | 41,715 | 41,715 |

After the change, 297 tables were associated with chapter content and 18 navigation tables with their respective sections. All 24 tables held for review had a valid section parent. Previously verified section paths, raw table extraction, table values and quality fields were preserved. Fact content matched after excluding the structural parent and passage identifiers updated by the hierarchy change.

Section paths depend on available bookmarks, printed contents and local headings. A document lacking sufficient structural evidence can retain a document-level association.

## Numeric cell placement

### Earlier 2025 yearbook V6 audit

The V6 development evaluation used a source-derived reference for numeric cell placement. It audited 269 of the yearbook's 386 pages, containing 296 reference tables and 29,954 reference numeric cells. The remaining 117 pages had no supported reference or were contents/index pages. The reference came from source-colored table bodies and recurring or ruled source-grid evidence.

A correct position requires the expected numeric value at the referenced row and column. The denominator is the number of reference numeric cells, so missing or misplaced values reduce the score.

| Extraction configuration | Correct positions | Reference cells | Position score | Exact reference tables |
| --- | ---: | ---: | ---: | ---: |
| Native baseline | 29,630 | 29,954 | 98.92% | 289/296 |
| V5 | 29,844 | 29,954 | 99.63% | 293/296 |
| V6 | 29,954 | 29,954 | 100.00% | 296/296 |

The V6 evaluation was recorded with S3DYEH 1.4.4 and the same V6 ONNX model checksum pinned by the 1.5 model manifest. All document pages returned and the evaluation recorded no processing errors or missing pages. The score describes the referenced subset only. It does not measure arbitrary scanned pages, unsupported table regions or every value printed in the full book.

For an additional historical view, the earlier V4 numeric-position corpus used 77,002 source references across 705 audited pages of a 1,334-page corpus.

| Earlier configuration | Correct positions | Position score |
| --- | ---: | ---: |
| Baseline | 44,335 / 77,002 | 57.58% |
| Original V4 | 65,934 / 77,002 | 85.63% |
| Refined V4 | 69,003 / 77,002 | 89.61% |

The V4 and V6 audits use different reference corpora. Their scores should be interpreted within their own evaluation sets.

## 2026 yearbook end-to-end run

A S3DYEH 1.4.5 full-document run used the V6 table model on a 423-page 2026 statistical yearbook, with automatic parsing and OCR, local model inference, style preservation and external VLLM disabled. It evaluated extraction, evidence preparation, coordinate checking, ZIP export and round-trip loading.

| Metric | Result |
| --- | ---: |
| Pages returned and round-trip pages | 423/423 |
| Native extracted pages | 380 |
| OCR-extracted pages | 1 |
| Confirmed blank pages | 39 |
| Unresolved pages requiring OCR | 3 |
| Tables after round-trip | 337 |
| Detected charts | 39 |
| Recorded facts | 39,938 |
| Released facts | 28,324 |
| Tables requiring review | 59 |
| Recorded coordinate issues | 0 |

The run completed but the evidence quality status was `needs_review`. The three unresolved pages and held table records remained identifiable. Review reasons included ambiguous headers, invalid or packed numeric cells, arithmetic mismatches and conflicting labels. This run measures the complete local workflow, including preservation of incomplete or uncertain results.

## V6 table structure model

The V6 ONNX checkpoint was fine-tuned from Microsoft's Table Transformer structure-recognition model on a small local dataset of 84 training, 20 validation and 11 held-out test tables. The dataset includes synthetic table layouts and geometry annotated or verified against statistical publications.

| Model-only metric | Validation (20) | Held-out test (11) |
| --- | ---: | ---: |
| Macro structure F1 at IoU 0.50 | 0.7173 | 0.9148 |
| Exact table grid | 16/20 | 5/11 |

F1 aggregates structure object detection across classes at an intersection-over-union threshold of 0.50. Exact grid is a stricter measure of reconstructed structure. The ONNX model reproduced the test metrics of the source checkpoint. It detects layout geometry, while the library uses native text, rules and numeric evidence to reconstruct and verify supported cell values.

- Public model [s3dyeh/table-structure-v6](https://huggingface.co/s3dyeh/table-structure-v6)
- Model revision `f7da3ff98ee2e415d2a3fe5bdfb115443d14244f`
- ONNX SHA-256 `e1f0e1e6b374edcbf449aa6efcd35cf49a9361d3048fc0804184c696f4b6b8c0`
- Upstream [Microsoft Table Transformer](https://github.com/microsoft/table-transformer)

## Reproduce checks on your documents

From a source checkout, install the package and the optional test dependencies used for the relevant tests. The full suite also exercises Gradio, the HTTP service, VLLM, legacy readers and browser-based checks, so those dependencies and browser installation must be available for full coverage.

```bash
python -m pip install -e ".[gradio,server,vllm,legacy]" pytest playwright
python -m playwright install chromium
python -m pytest -q
```

The installed package provides a synthetic example and offline model verification.

```bash
s3dyeh models download
s3dyeh models download --offline
python -m s3dyeh.examples.quickstart
```

To evaluate a document collection, freeze the inputs and page ranges, record the package version and pinned model manifest, and compare `Table.cells`, `column_header_paths`, `cell_spans`, `value_boxes` and `requires_review` across runs. For independent numeric accuracy, build a separate source-verified reference of expected row and column positions. Record held values and unresolved pages in addition to released facts. Hardware, PDF complexity, OCR policy, and enabled optional providers affect out-of-sample quality and processing time.

### Repeatable table and retrieval check

Run the reference check from a source checkout. The supplied inventory reference was annotated from the sample's printed grid and can run offline through native PDF extraction.

```sh
python -m s3dyeh.examples.sample inventory.pdf
python -m tools.verify_nuqta_book inventory.pdf inventory-check --benchmark --tier basic --ocr-mode txt --reference s3dyeh/examples/inventory-reference.json
```

The benchmark writes `report.json` alongside the extracted document and full audit. Add `--config models.json` to evaluate a configured OCR backend on scans, or use `--auto-models` to provision the default bundle. Keep the reference limited to the physical pages selected for a run.

Each reference page lists its tables. A table records its PDF-point bounds, a cell matrix, and the printed positions of annotated numeric cells keyed by zero-based `row:column`. Use `"value_box_kind": "cell"` for full cell bounds. The optional `facts` map holds independently verified fields such as `year`, `month`, and `unit_kind` at the same positions.

Physical position scores require matching source boxes. If a table has the expected grid dimensions but omits some source boxes, the benchmark counts those comparisons as `index_only_positions`. The retrieval report counts correct and incorrect released facts, correct and incorrect cell readings with no released numeric fact, and unmatched values. Its field scores cover annotated fields on released facts. An unmatched page or table remains in the reference denominator.
