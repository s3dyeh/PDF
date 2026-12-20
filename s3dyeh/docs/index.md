# S3DYEH documentation

S3DYEH is a local document parser and evidence preparation library for Arabic and English documents. It can read PDF text, recover tables, process scans with configured models, and produce source-linked outputs for applications and retrieval systems.

## Start here

```sh
pip install s3dyeh
s3dyeh --version
python -m s3dyeh.examples.quickstart
```

```python
from s3dyeh import parse

document = parse("report.pdf", page_range="1-3", ocr_mode="txt")
print(document.markdown())
```

## Guides

| Guide | What you will learn | Installed command |
| --- | --- | --- |
| [Library flow](flow.md) | Inputs, detection, OCR, table V6, evidence, and outputs | `s3dyeh docs flow` |
| [شرح مسار المكتبة بالعربية](flow-ar.md) | خطوات التحليل والتحقق والتصدير بالعربية | `s3dyeh docs flow-ar` |
| [Customization](customization.md) | Parser profiles, models, callbacks, exports, and RAG budgets | `s3dyeh docs customization` |
| [VLLM integration](vllm.md) | One model for visual and textual evidence, routing, model replacement and usage | `s3dyeh docs vllm` |
| [Python API](api.md) | Public objects, method signatures, and output contracts | `s3dyeh docs api` |
| [Benchmarks](benchmarks.md) | Recorded evaluation methods, reference scope, results, and limitations | `s3dyeh docs benchmarks` |
| [Runnable examples](../examples/README.md) | Complete usage examples with arguments and expected output | `python -m s3dyeh.examples.quickstart` |

Python code can retrieve the installed guides as Markdown.

```python
from s3dyeh import documentation

print(documentation("flow"))
```

The first model-enabled PDF parse automatically downloads and verifies the pinned local models. Prefetch them with `s3dyeh models download` and inspect the cache with `s3dyeh doctor`. Document content is processed locally. Install optional dependencies when needed.

| Extra | Purpose |
| --- | --- |
| `s3dyeh[gradio]` | Local graphical reader |
| `s3dyeh[server]` | Local HTTP API |
| `s3dyeh[legacy]` | Legacy binary Office and RTF inputs |
| `s3dyeh[vllm]` | Optional multi-provider model adapter for OpenAI, Gemini, Anthropic, Ollama and other services |

To override the default assets or select a different runtime, see the [customization guide](customization.md). Use `s3dyeh doctor --config models.json` to inspect an explicit configuration.
