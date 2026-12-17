# Updating the hosted PDF service

Use this helper on the existing Gradio host with its private PDF Compose project. It needs Git, Bash, flock, Python 3.10+, curl, Docker Compose and the local PDF dependency image or its original PDF base. The first release assumes the hosted Gradio configuration, ONNX models, password file and HTTPS route already work.

Save any open PDF results and wait for extractions and downloads to finish. Switching the PDF container clears its in-memory sessions. The previous viewer only reports active API jobs. New releases also check the local Gradio queue. Avoid starting a new job during the switch.

## Normal update

After pushing a trusted commit to main, run this in MobaXterm.

```bash
cd /opt/s3dyeh-pdf && git pull --ff-only origin main && bash deploy/update.sh
```

The updater builds from the local Git commit. It checks the runtime configuration, runs a temporary test container with networking disabled, then changes the image of service `pdf` only. The test checks authentication, uploads, extraction, layout, Arabic OCR, export and the knowledge graph. The live check verifies the image, health, HTTPS and authenticated Gradio configuration. Look for `UPDATE PASS`. Repeating a successful update verifies the running revision without rebuilding it.

The helper never changes the shared proxy, DNS or certificates. The Docker build shares host resources. The probe is limited to one CPU and 2400 MiB. The brief switch affects PDF sessions. Keep the runtime files in `/opt/s3dyeh-pdf-runtime` outside Git.

## Optional first release in two steps

Run the following after pulling the commit, then wait for `STAGE PASS`. The live image stays in place.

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
