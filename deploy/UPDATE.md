# Updating the hosted PDF service

Use this helper on the existing Gradio host with its private PDF Compose project. It needs Git, Bash, flock, Python 3.10+, curl, Docker Compose and the local PDF dependency image or its original PDF base. The existing authentication and HTTPS route must already work.

Save any open PDF results and wait for extractions and downloads to finish. Switching the PDF container clears its in-memory sessions. The previous viewer only reports active API jobs. New releases also check the local Gradio queue. Avoid starting a new job during the switch.

## Prepare the 1.4.4 runtime with the V6 table model

This release uses PP-DocLayoutV4 and the trained V6 table-structure checkpoint, including color geometry and table section segmentation. Upload the private `s3dyeh-runtime-1.4.4-v6.zip` bundle using MobaXterm or SFTP to `/opt/s3dyeh-pdf-runtime` before staging. The bundle includes the matching configuration, layout files, Arabic OCR, trained table model, Tesseract data and SHA-256 manifest.

```bash
cd /opt/s3dyeh-pdf-runtime
python3 -m zipfile -e s3dyeh-runtime-1.4.4-v6.zip .
sha256sum -c SHA256SUMS-s3dyeh-1.4.4-v6
chmod a+r config-onnx-v6.json
chmod -R a+rX models/layout-v4
```

The shared layout and OCR assets are in `models/layout-v4/`. The V6 checkpoint is in `models/layout-v4/table-structure-v6/` and uses `config-onnx-v6.json`. The updater tests this configuration in a separate container, then switches both the PDF image and configuration at activation. The previous image and model configuration remain available for rollback. Model files and runtime settings stay outside Git. Keep the versioned files in place while a release is staged or retained for rollback.

## Enable the Arabic book OCR model (Nuqta 4B)

Version 1.5.4 supports a persistent, private Nuqta 4B OCR server for image-only Arabic books. It uses the pinned Q4_K_M weights and vision projector and checks printed leading identifiers using the library's separately trained Arabic digit model. The existing PDF container uses a separate 3 GiB limit. Nuqta runs in a separate container with a 6 GiB memory limit, five CPU cores and five inference and batch threads by default. Reserve sufficient host memory for both services.

From the production checkout, after the existing private PDF network and V6 assets are available, run:

```bash
cd /opt/s3dyeh-pdf
bash deploy/nuqta/prepare.sh
bash deploy/update.sh stage
bash deploy/update.sh activate
```

The preparation script downloads and checks the two public GGUF files (approximately 3.6 GB total), pulls the pinned llama.cpp server image, starts the isolated service and verifies its exact model identifier from the running PDF container. It creates `config-onnx-v6-nuqta4b.json` only after the service is ready. The updater stages this file and checks Nuqta again before completing activation. It also supports the separate VLLM-enabled configuration if `vllm.env` is present. Existing releases remain eligible for rollback.

To apply the five-core defaults to an already running Nuqta service after updating the checkout, wait for active extractions to finish and run:

```bash
docker compose -f deploy/nuqta/compose.yaml up -d --no-build nuqta-ocr
```

The 4B model is loaded once by the private inference service and reused for subsequent pages. The PDF process requests OCR only for pages requiring image recognition. OCR response caching is local to the PDF container. The source page and independently located numeric cells remain available for audit.

Nuqta is the sole OCR engine whenever its service is configured. It uses the documented Markdown mode, producing HTML tables and prose in reading order. LayoutV4 detects sparse pages and visible table regions. Printed raster rules locate additional ruled frames independently of the OCR response. V6 supplies geometry for borderless tables, merged cells and grid disagreements. The client can retry an empty reading once, or read a crop of independently detected missing tables. When a detected numeric cell contains digit-sized source ink and the reading omitted its value, the reader groups missing cells with existing numeric anchors in one source crop per affected page. Complete rows of a truncated HTML table and positioned disagreements between bilingual editions remain structured and flagged for review. The local recognition ONNX files and Tesseract assets are unnecessary in this runtime.

The [Nuqta 4B GGUF model card](https://huggingface.co/SalahALHaismawi/Nuqta-Arabic-OCR-4B-GGUF) reports approximately 2.5 minutes per full-size page on an eight-thread laptop CPU. Sparse pages use the faster 1 MP size and dense pages use the recommended 2.4 MP size. Version 1.5.10 uses the configured timeout as an idle-output allowance throughout streaming recognition. New Nuqta profiles use 600 seconds. The client checks for an available llama-server slot before sending images and stops further requests within a document if the service remains occupied or unavailable. Completed cached pages are still available, and unread pages show an explicit OCR review status. Thinking is disabled in both the server and client. The service defaults to five CPU cores, five inference and batch threads, and 6 GiB of RAM.

To adopt the new reasoning settings and timeout, run `bash deploy/nuqta/prepare.sh` before staging the PDF update. Preparation verifies actual multimodal OCR with a small image and requires an available inference slot. Wait for active extraction jobs to finish before recreating the sidecar.

The book evaluator runs the installed library and real configured OCR, saves Markdown, structured JSON, pre-ingestion, CSV tables and a report of unread pages and numeric positions. For example, after copying a private test PDF into the running PDF container, use:

```bash
docker exec -i s3dyeh-pdf-app python - /tmp/test-book.pdf /tmp/nuqta-book-review --config /app/config.json --pages 7 < tools/verify_nuqta_book.py
docker cp s3dyeh-pdf-app:/tmp/nuqta-book-review ./nuqta-book-review
```

Omit `--pages 7` to process the full book. `--reference` optionally compares against a JSON reference containing tables and their `valueBoxes` by physical page, row, column and printed value. Agreement with a prior extraction is a comparison metric. Verification of OCR accuracy requires an independently checked reference.

## Enable VLLM on the hosted reader

To activate the optional model on the site, enter the OpenAI API key on the host. Terra (`gpt-6.1-terra`) is the default. If the credential file already exists, edit it to preserve existing provider credentials.

```bash
cd /opt/s3dyeh-pdf-runtime
umask 077
read -rsp 'OpenAI API key: ' key; echo
printf 'OPENAI_API_KEY=%s\n' "$key" >> vllm.env
unset key
chmod 600 vllm.env
```

With this file present, staging creates a separate VLLM-enabled configuration, installs the provider dependencies in the image, and adds a dedicated outbound network for the PDF container. The authenticated HTTPS route continues to use the private network. The stage probe is offline, and activation verifies the configured model with a small JSON request. It prints `VLLM PASS` before `UPDATE PASS`. A failed model check rolls the service back.

The PDF page offers a provider selector and an editable model ID. To use Gemini or Anthropic, add `GEMINI_API_KEY` or `ANTHROPIC_API_KEY` to the same server-side file before deploying. For a privately reachable Ollama service, configure `S3DYEH_OLLAMA_API_BASE` with its URL. The selected provider receives eligible visual regions or page images. The UI also offers local-only extraction. Keys are kept on the host and never included in the browser configuration or Git.

## Normal update

After pushing a trusted commit to main, run this in MobaXterm.

```bash
cd /opt/s3dyeh-pdf && git pull --ff-only origin main && bash deploy/update.sh
```

The updater builds from the local Git commit. It checks the runtime configuration and model files, runs a temporary test container with networking disabled, then activates the candidate PDF image and model configuration. The preflight checks authentication, uploads, extraction, LayoutV4, Arabic OCR, table-model inference, full and clean pre-ingestion, RAG Markdown, numeric facts and the knowledge graph. Look for `PRE-INGESTION EXPORT PASS`, `TABLE PRE-INGESTION PASS`, `GRAPH PASS`, `ONNX PASS` and finally `UPDATE PASS`. Repeating a successful update verifies the running revision without rebuilding it.

The helper never changes the shared proxy, DNS or certificates. The Docker build shares host resources. The probe is limited to one CPU and 2400 MiB. The brief switch affects PDF sessions. Keep the runtime files in `/opt/s3dyeh-pdf-runtime` outside Git.

## Optional first release in two steps

Run the following after uploading the model bundle and pulling the commit, then wait for `STAGE PASS`. The live image and configuration stay in place.

```bash
bash deploy/update.sh stage
```

While the checkout and settings still match the staged build, activate it with this command.

```bash
bash deploy/update.sh activate
```

## Checks and recovery

Run `bash deploy/update.sh verify` to check the live service without deploying. A failed build or preflight leaves the live container running. A failed activation attempts to restore and verify the previous PDF release.

Use `bash deploy/update.sh rollback` to return to the previous image after a successful activation, or to recover a reported interrupted switch. The updater checks the saved image ID and configuration before restoring them. Keep the previous Docker image and the private backups under the runtime's `updates/` directory. A rollback does not change Git history. Resolve the cause before deploying the same revision again.
