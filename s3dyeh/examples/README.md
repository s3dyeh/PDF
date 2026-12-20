# Runnable S3DYEH examples

These modules are included with the Python distribution. Native PDF examples run offline, without optional models or external services.

| Example | Run | Result |
| --- | --- | --- |
| Quickstart | `python -m s3dyeh.examples.quickstart` | Markdown and tables from a synthetic PDF |
| Custom parsing | `python -m s3dyeh.examples.customize --pages 1 --tier auto` | A page processing report and progress |
| RAG preparation | `python -m s3dyeh.examples.rag --max-tokens 128` | Released evidence in standalone Markdown |
| Custom extensions | `python -m s3dyeh.examples.extensions` | An in-memory export and optional callback contracts |
| Shared VLLM | `python -m s3dyeh.examples.vllm --relations` | One model interface and unified task usage, using an offline example backend |
| Generate a sample | `python -m s3dyeh.examples.sample sample.pdf` | A local sample PDF for repeated experiments |
| Batch processing | `python -m s3dyeh.examples.batch sample.pdf other.pdf` | One result or error per document |

The quickstart, customize, RAG and extension examples accept an optional real source path. The generated PDF is used when you omit it.

## Export to files

```sh
python -m s3dyeh.examples.quickstart report.pdf --output report-export
python -m s3dyeh.examples.rag report.pdf --output report.rag.md --audit report.audit.json --max-tokens 256
```

## Use local models

Retrieve the included configuration template through the installed package, then save a local copy and edit the asset paths and revision identifiers.

```python
from importlib.resources import files
from pathlib import Path

template = files("s3dyeh").joinpath("examples", "models.config.json")
Path("models.json").write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
```

```sh
s3dyeh doctor --config models.json
python -m s3dyeh.examples.customize report.pdf --config models.json --ocr-mode auto --images --pages 1-3
```

See the [customization guide](../docs/customization.md) for the expected model files and optional review settings. The included extension example declines visual and model-generated candidates by design, allowing its interface to be explored offline. Replace its handler functions with the application behavior you need.

To use your actual selected provider, set its credentials as needed and enable the `vllm` section in `models.json`:

```sh
pip install "s3dyeh[vllm]"
python -m s3dyeh.examples.vllm report.pdf --config models.json --relations --review-tables 4
```

Switch OpenAI, Gemini, Anthropic, Ollama, or another provider by editing that one configuration. See the [VLLM guide](../docs/vllm.md) for complete examples.
