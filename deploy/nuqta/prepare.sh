#!/usr/bin/env bash
set -euo pipefail

root=/opt/s3dyeh-pdf-runtime
model_dir="$root/models/nuqta-4b"
compose_file="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/compose.yaml"
revision=4b464825e9cd34d0a03de04d9905136f8f3d0401
hub="https://huggingface.co/SalahALHaismawi/Nuqta-Arabic-OCR-4B-GGUF/resolve/$revision"

test -f "$root/config-onnx-v6.json"
test "$(docker network inspect -f '{{.Internal}}' s3dyeh-pdf-private)" = true
mkdir -p "$model_dir"

download() {
    local name=$1 sha=$2 target="$model_dir/$1" part="$model_dir/$1.part"
    if test -f "$target" && printf '%s  %s\n' "$sha" "$target" | sha256sum -c --status; then
        printf 'Verified %s\n' "$name"
        chmod a+r "$target"
        return
    fi
    curl --fail --location --retry 3 --continue-at - --output "$part" "$hub/$name"
    printf '%s  %s\n' "$sha" "$part" | sha256sum -c -
    chmod a+r "$part"
    mv -f -- "$part" "$target"
}

download nuqta-ocr-4b-Q4_K_M.gguf f404e54dbedd6984058b512c5401fa3288b3debf14f4213cd1bc2ce31e961e5e
download nuqta-ocr-4b-mmproj-f16.gguf 69499fb23498321a16c6467084e55cf9a294d69b49809c8b962df5db4ab11026
chmod a+rx "$model_dir"

docker compose -f "$compose_file" config --quiet
docker compose -f "$compose_file" pull nuqta-ocr
docker compose -f "$compose_file" up -d --no-build nuqta-ocr

for attempt in $(seq 1 60); do
    if docker exec s3dyeh-pdf-app python -c 'import json, urllib.request as u; base="http://nuqta-ocr:8080"; assert json.load(u.urlopen(base+"/health",timeout=5)); models=json.load(u.urlopen(base+"/v1/models",timeout=5)); assert any(m["id"]=="nuqta-arabic-ocr-4b" for m in models["data"])' >/dev/null 2>&1; then
        echo 'NUQTA 4B READY'
        break
    fi
    if test "$attempt" -eq 60; then
        docker compose -f "$compose_file" logs --tail=30 nuqta-ocr >&2
        echo 'Nuqta 4B is not ready; the PDF runtime has not been switched.' >&2
        exit 1
    fi
    sleep 5
done

# A loaded model can still fail to decode images. Check the real multimodal path before selecting it.
docker exec -i s3dyeh-pdf-app python - <<'PY'
import base64, json, time, urllib.error, urllib.request

import pymupdf

with pymupdf.open() as pdf:
    page = pdf.new_page(width=240, height=120)
    page.insert_text((20, 65), 'Oman 1978', fontsize=24)
    image = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).tobytes('png')
payload = {
    'model': 'nuqta-arabic-ocr-4b', 'stream': True, 'temperature': 0, 'max_tokens': 64,
    'reasoning_effort': 'none', 'reasoning_format': 'none', 'chat_template_kwargs': {'enable_thinking': False},
    'messages': [{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(image).decode('ascii')}},
        {'type': 'text', 'text': 'Transcribe the text in this image exactly as written.'},
    ]}],
}
try:
    with urllib.request.urlopen('http://nuqta-ocr:8080/props', timeout=10) as response:
        sleeping = json.load(response).get('is_sleeping', False)
    if not sleeping:
        with urllib.request.urlopen('http://nuqta-ocr:8080/slots?fail_on_no_slot=1', timeout=10) as response:
            assert any(not slot['is_processing'] for slot in json.load(response)), 'Nuqta inference slot is occupied'
except urllib.error.HTTPError as error:
    if error.code == 503:
        raise SystemExit('Nuqta inference slot is occupied. Wait for the active request or restart an abandoned task.')
    raise
request = urllib.request.Request('http://nuqta-ocr:8080/v1/chat/completions',
                                 data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
parts = []
finished = False
deadline = time.monotonic() + 300
with urllib.request.urlopen(request, timeout=300) as response:
    for line in response:
        if time.monotonic() > deadline:
            raise TimeoutError('Nuqta multimodal smoke test exceeded 300 seconds')
        if not line.startswith(b'data:'):
            continue
        data = line[5:].strip()
        if data == b'[DONE]':
            break
        choices = json.loads(data).get('choices') or []
        if not choices:
            continue
        choice = choices[0]
        parts.append(choice.get('delta', {}).get('content') or '')
        if choice.get('finish_reason'):
            finished = choice['finish_reason'] == 'stop'
            break
assert finished and '1978' in ''.join(parts), 'Nuqta loaded but failed to transcribe the test image'
print('NUQTA MULTIMODAL OCR PASS')
PY

python3 - "$root" "$revision" <<'PY'
import json, os, sys, tempfile
from pathlib import Path
root, revision = Path(sys.argv[1]), sys.argv[2]
data = json.loads((root / 'config-onnx-v6.json').read_text())
data['ocr'] = {'resolveBlankPages': True, 'arabicBook': {
    'apiBase': 'http://nuqta-ocr:8080/v1',
    'modelId': 'nuqta-arabic-ocr-4b',
    'revision': revision + ':Q4_K_M:mmproj-f16',
    'timeout': 600,
    'cacheDirectory': '/tmp/s3dyeh-nuqta-cache',
    'tableCells': True,
}}
path = root / 'config-onnx-v6-nuqta4b.json'
with tempfile.NamedTemporaryFile(mode='w', dir=root, delete=False) as stream:
    json.dump(data, stream, indent=2)
    stream.write('\n')
    temporary = Path(stream.name)
temporary.chmod(0o644)
os.replace(temporary, path)
print('NUQTA CONFIG READY', path)
PY

echo 'The 4B service is ready. Run bash deploy/update.sh stage and then activate.'
