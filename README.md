# S3DYEH

S3DYEH is a local Python library for reading documents, extracting statistical tables, and preserving source context. It supports Arabic and English, with optional OCR, layout analysis, and table review.

## Install

```sh
pip install s3dyeh
```

For a source checkout:

```sh
python -m pip install .
```

## Quick start

```python
from s3dyeh import parse

document = parse("report.pdf")

print(document.markdown())

for table in document.tables:
    print(table.column_header_paths)
    for row in table.cells:
        print(row)

document.save("report-export")
```

Page ranges and extraction options can be passed to `parse`:

```python
document = parse("report.pdf", page_range="2,4-6", ocr_mode="txt")
```

Page ranges start at 1. Parsed pages, tables, figures, text blocks, and their source coordinates are available through the returned document.

The first model-enabled PDF parse downloads the verified local model bundle from Hugging Face (about 290 MB) into the user cache. Subsequent runs reuse it offline. No token, manual model setup, or document upload is required.

To download the models in advance or check that they are installed:

```sh
s3dyeh models download
s3dyeh doctor
```

Use `parse("report.pdf", auto_models=False)` to run without automatic model provisioning. An explicit runtime configuration takes precedence over the default bundle. Set `S3DYEH_MODEL_CACHE` to choose a cache directory or `S3DYEH_AUTO_DOWNLOAD=0` to allow only already verified local files.

## Statistical evidence

Prepare searchable, source-linked evidence from a parsed document:

```python
evidence = document.pre_ingest(languages=["ar", "en"])
evidence.save("evidence.json")

for fact in evidence.search_facts("annual revenue"):
    print(fact["embedding_text"], fact.get("normalized_value"), fact["citation"])
```

Evidence includes table cells, labels, units, periods, citations, and review information when available. Numeric values retain their original text and can include normalized values when the unit is unambiguous. Use the source coordinates and citations to verify extracted information.

For standalone retrieval text:

```python
text = document.render("rag_md")
```

## Command line

```sh
s3dyeh --help
s3dyeh docs
s3dyeh pre-ingest report.pdf evidence.json
```

## Languages and optional features

Set `S3DYEH_PDF_LANGUAGE` to `ar` or `en` to choose the reader interface language. Extracted source text is preserved.

Install the optional Gradio interface with:

```sh
pip install "s3dyeh[gradio]"
s3dyeh gradio
```

Native extraction, OCR, layout analysis, and table recognition run locally. External VLLM providers remain opt-in and need their own credentials and configuration.

## Guides

- [Python API](s3dyeh/docs/api.md)
- [Library flow](s3dyeh/docs/flow.md)
- [Customization](s3dyeh/docs/customization.md)
- [Examples](s3dyeh/examples/README.md)

Run `s3dyeh docs` to browse the guides included with the package.

## License

The engine code is MIT licensed. Bundled Amiri fonts are distributed under the [SIL Open Font License 1.1](s3dyeh/OFL.txt).
