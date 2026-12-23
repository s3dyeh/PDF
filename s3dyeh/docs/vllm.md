# VLLM — one model for document evidence

S3DYEH uses one configurable model adapter for optional language and image-based document understanding. The Python class is `VLLM`, the runtime section is `vllm`, the parsing and pre-ingestion parameter is `vllm`, and the usage report is `usage["vllm"]`. The default provider is OpenAI with model `gpt-6.1-terra`. Gemini, Anthropic, Ollama and other LiteLLM-compatible providers use the same task interface, evidence validation and usage report.

## 1. What the model does

Native PDF text, Arabic font repair, native table extraction, PP-DocLayoutV4, local OCR and the trained table structure network execute locally. The VLLM adds selective recognition or semantic review when the caller enables it.

| Task | Input | Output | When it runs |
| --- | --- | --- | --- |
| Formula | Selected PNG crop | Literal LaTeX | A formula remains unread after local processing |
| Table or chart | Selected PNG crop | Rectangular string grid | A supported region is flagged for review |
| Page review | Whole-page PNG and a list of target boxes | Target-specific readings, uncertainty and coordinates | Page-context mode is enabled and the page meets the review criteria |
| Visual discovery | Whole-page PNG | Printed statistical panels, labels and values | Auto routing identifies eligible illustrations or complex graphics |
| Visual binding check | Whole-page PNG and masked value placeholders | Independently read values and label alignment | A proposed association needs source corroboration |
| Text recovery | Whole-page image and existing OCR text | Literal missing or corrected segments with geometry | Eligible incomplete prose, notes or captions require additional reading |
| Relations | Selected extractive sentences with IDs | JSON array of relationships, qualifiers and sentence references | Explicit pre-ingestion model usage enables triple extraction |
| Table layout | Original table crop and bounded alternatives | Request ID and indices referring to source-derived options | Explicit `review_tables=True` and unresolved logical headers or sections qualify |

The image tasks can run during `parse()`. Relations and constrained table layout review run during `pre_ingest()`, after source-oriented parsing. The library validates candidate shapes, literal support, source coordinates, table values and binding decisions before releasing evidence. A syntactically valid model response can still be held for review.

```mermaid
flowchart TD
    A[Native and ONNX processing] --> B{Eligible unresolved visual evidence?}
    B -->|VLLM enabled| C[VLLM image tasks]
    B -->|Otherwise| D[ParseResult]
    C --> E[Validate candidates and retain review status]
    E --> D
    D --> F[pre_ingest]
    F --> G[Build passages, tables and numeric facts]
    F --> H{Explicit VLLM evidence tasks?}
    H -->|Enabled| I[VLLM relations or constrained table layout]
    I --> J[Verify sentence IDs and source-backed options]
    G --> K[Evidence release and audit]
    J --> K
    H -->|Disabled| K
    K --> L[RAG and analytics]
```

## 2. Configure one model

```sh
pip install "s3dyeh[vllm]"
```

Set the selected provider's API key in your process environment where required. Build a configuration file such as `models.json`.

```json
{
  "version": 1,
  "local": {
    "modelDirectory": "models",
    "tableStructureDirectory": "models/table-structure-v4",
    "modelRevision": "local-bundle-v1",
    "onnxProvider": "auto"
  },
  "vllm": {
    "enabled": true,
    "provider": "openai",
    "model": "gpt-6.1-terra",
    "pageContext": true,
    "timeout": 120
  }
}
```

| Setting | Type / default | Effect |
| --- | --- | --- |
| `vllm.enabled` | Boolean, false | Enables automatic model selection during parsing |
| `vllm.provider` | String, `openai` | Select the provider. Recognized examples are `openai`, `gemini`, `anthropic`, `ollama` and other LiteLLM provider prefixes |
| `vllm.model` | Nonempty model ID, `gpt-6.1-terra` | Selects the same model for every task |
| `vllm.apiKeyEnv` | Optional string | Override the environment variable that holds the credential |
| `vllm.apiBase` | Optional HTTP(S) service URL | Override the service address. Ollama defaults to `http://127.0.0.1:11434` |
| `vllm.pageContext` | Boolean, false | Allows eligible full-page visual requests. With false, supported visual requests use regions |
| `vllm.timeout` | Number, 120 seconds | Per-request HTTP timeout, greater than 0 and at most 600 |

Choose an image-capable model for visual tasks. Text-only models can be used explicitly for relation extraction. The adapter passes the provider-supported structured output schema when available and validates returned visual JSON locally. Configuration can omit optional local assets for native extraction.

### Select a provider and model in Python

| Provider | Environment variable | Example |
| --- | --- | --- |
| OpenAI | `OPENAI_API_KEY` | `VLLM(provider="openai", model="gpt-6.1-terra")` |
| Google Gemini | `GEMINI_API_KEY` | `VLLM(provider="gemini", model="gemini-2.5-flash")` |
| Anthropic | `ANTHROPIC_API_KEY` | `VLLM(provider="anthropic", model="claude-sonnet-latest")` |
| Ollama | No key by default | `VLLM(provider="ollama", model="qwen2.5vl:7b")` |

The listed IDs are examples. Select a model installed in your Ollama instance or available to your cloud account. Other providers use their LiteLLM provider prefix and model ID. A direct `api_key` string or callable can be supplied in Python, along with `api_key_env` and `api_base`. Preserve credentials outside JSON exports.

```python
from s3dyeh import VLLM, parse

model = VLLM(
    provider="ollama",
    model="qwen2.5vl:7b",
    api_base="http://127.0.0.1:11434",
    page_context=True,
    timeout=180,
)
doc = parse("report.pdf", vllm=model)
evidence = doc.pre_ingest(vllm=model, extract_triples=True)
```

Ollama must be running and the selected model must be pulled beforehand. For an isolated installation, set `LITELLM_LOCAL_MODEL_COST_MAP=True` before Python starts so LiteLLM uses its bundled model capability metadata. To change the provider for a job, create another `VLLM` instance or edit the versioned runtime configuration. All extraction and evidence tasks use the supplied instance.

For more supported provider IDs and model capabilities, see the [LiteLLM provider directory](https://docs.litellm.ai/docs/providers).

```sh
s3dyeh doctor --config models.json
s3dyeh export report.pdf output --config models.json --tier auto
s3dyeh pre-ingest report.pdf evidence.json --config models.json --extract-triples --layout-reviews 4
```

The final CLI command enables the two optional evidence-stage tasks. Omitting its flags keeps pre-ingestion deterministic while parsing still follows the configured model policy.

### Supply your own model clients

An application can own both transports and pass clients to `parse`, `parse_async`, `DocumentParser`, or `extract_pdf_document`. `Nuqta` accepts a synchronous callable that receives PNG bytes and returns Markdown (including HTML tables). `VLLM` accepts a `transport` callable that receives a `ModelRequest` and returns the model's response text. Use `s3dyeh[vllm]` for local response-schema validation. Model identifiers, server URLs, authentication, timeouts, connection pooling and request options belong to the calling application.

For example, a FastAPI application using Nuqta's multipart OCR endpoint and Ollama's native chat endpoint can configure its own HTTP client this way.

```python
import base64
import os

import httpx
from s3dyeh import ModelRequest, Nuqta, VLLM, parse_async

http = httpx.Client(timeout=120)
nuqta_url = os.environ["NUQTA_OCR_URL"]  # Full OCR endpoint, e.g. .../ocr
ollama_url = os.environ["OLLAMA_CHAT_URL"]  # Full chat endpoint, e.g. .../api/chat

def read_ocr(image: bytes) -> str:
    response = http.post(nuqta_url, params={"mode": "markdown"},
                         files={"file": ("page.png", image, "image/png")})
    response.raise_for_status()
    data = response.json()
    if not data["success"]:
        raise RuntimeError("OCR failed")
    return data["text"]

def invoke_ollama(task: ModelRequest) -> str:
    user = {"role": "user", "content": task.prompt}
    if task.image is not None:
        user["images"] = [base64.b64encode(task.image).decode("ascii")]
    response = http.post(ollama_url, json={
        "model": task.model,
        "messages": [{"role": "system", "content": task.instructions}, user],
        "stream": False,
        "options": {"num_predict": task.max_tokens, "temperature": 0},
        **({"format": task.schema} if task.schema is not None else {}),
    })
    response.raise_for_status()
    data = response.json()
    if not data.get("done") or data.get("done_reason") != "stop":
        raise RuntimeError("Incomplete model response")
    return data["message"]["content"]

ocr = Nuqta(read_ocr, model="nuqta-4b")
vision = VLLM(model=os.environ["OLLAMA_VISION_MODEL"], provider="ollama",
              transport=invoke_ollama, page_context=True)

async def extract(data: bytes):
    return await parse_async(data, file_suffix="pdf", nuqta=ocr, vllm=vision)
```

Create and close the HTTP client in the application's lifecycle. The library renders and selects the input, invokes the supplied clients, checks OCR table geometry and validates the resulting evidence. A Markdown-only OCR client is used for grouped page readings, including bounded recovery crops. Explicit `nuqta=False` disables configured Nuqta, and `vllm=False` disables visual model review in `parse`. The evidence API accepts the same injected clients through `extract_pdf_document(path, nuqta=ocr, vllm=vision)`.

## 3. Reuse the same instance across parsing and RAG

```python
from pathlib import Path
from s3dyeh import VLLM, DocumentParser

config = Path("models.json")
model = VLLM.from_config(config)
source = Path("report.pdf")

with DocumentParser(config=config, tier="auto", vllm=model) as parser:
    result = parser.parse(source, page_range="1-12")

evidence = result.pre_ingest(
    vllm=model,
    source=source,
    extract_triples=True,
    review_tables=True,
    max_table_reviews=4,
    max_chunk_tokens=256,
)
print(evidence.usage["vllm"])
print(evidence.quality_report)
evidence.save("evidence.json")
```

The original source path is required when visual table-layout review is requested. The file identity is checked, and each review request is matched to a specific source cell grid. The model can select locally generated alternatives only. Relations use source sentences and require `extract_sentences=True`. When `vllm` is supplied to pre-ingestion, relations are enabled by default. Set `extract_triples=False` to use the model for table review alone.

Use `parse(..., vllm=False)` to suppress configured model calls for a particular parse. Use `pre_ingest()` without a model or task callback for fully local evidence preparation. You can run both on already extracted results, and model credentials are never serialized in export files.

## 4. Use another inference backend

For a proprietary backend outside the built-in provider routing, implement `RegionReader.recognize(data, task)` for region-only recognition and pass that object as the `vllm` argument to `parse()`. For richer integration, subclass `VLLM` and override both `request(phase, instruction, schema, image, max_tokens=...)` and `generate(prompt)`. The first returns a dictionary matching the supplied JSON schema. The second returns the JSON text for the requested evidence task.

```python
from s3dyeh import VLLM

class LocalModel(VLLM):
    def __init__(self, backend):
        super().__init__(provider="custom", model="my-local-model", page_context=True)
        self.backend = backend

    def request(self, phase, instruction, schema, image, *, max_tokens=6200):
        return self.backend.read_json(
            image=image, prompt=instruction, schema=schema, max_tokens=max_tokens
        )

    def generate(self, prompt):
        return self.backend.generate_json(prompt)
```

Implement `read_json` and `generate_json` with the client for your chosen service. This interface keeps existing evidence validation, visual review prompts, table resolver and usage counting. A custom backend can report actual tokens by calling `s3dyeh.usage.tokens(input_count, output_count)` inside its request handlers. A backend response object with `output_text` and `usage.input_tokens` / `usage.output_tokens` also works for text tasks.

Low-level task callbacks remain available for applications that own their inference execution. `pre_ingest(generate=...)` accepts the relation contract, and `pre_ingest(table_resolver=...)` accepts a constrained table decision. Use them in place of the `vllm` parameter when testing a particular task or integrating an existing provider. See [customization](customization.md) for the exact schemas.

## 5. Measure actual calls and inspect failures

```python
stats = evidence.usage["vllm"]
print(stats["calls"], stats["failed_calls"], stats["tasks"], stats["pages"])
print(stats["input_tokens"], stats["output_tokens"], stats["total_tokens"])
```

The aggregate includes parsing and evidence-stage calls. `tasks` breaks down work by operation. `pages` uses physical source page numbers. `result.usage["details"]` describes page routing and visual parsing model calls per page. In the evidence result, `quality_report["layout_review"]` tracks decisions and the review budget. Token counts are zero when there are no calls and null when any contributing request has unknown counts. A fresh pre-ingestion run starts from the parse report, so repeated runs do not accumulate earlier evidence-stage calls.

Inspect `result.vision_reviews`, `evidence.visual_reviews`, `evidence.text_reviews`, `evidence.quality_report` and the source crop for a failed or ambiguous task. Output may retain local evidence despite a failed request, and unsupported or unresolved evidence remains identifiable. Model messages and API keys are excluded from usage metrics.

The built-in adapter sends selected images or source text to the configured provider. OpenAI Responses requests use `store=false`. Other providers have their own retention policy, and an on-device Ollama instance can keep inference local. With `pageContext=true`, each eligible whole-page request can include unrelated content printed on that page.
