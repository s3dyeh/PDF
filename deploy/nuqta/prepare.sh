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

python3 - "$root" "$revision" <<'PY'
import json, os, sys, tempfile
from pathlib import Path
root, revision = Path(sys.argv[1]), sys.argv[2]
data = json.loads((root / 'config-onnx-v6.json').read_text())
data['ocr'] = {'resolveBlankPages': True, 'arabicBook': {
    'apiBase': 'http://nuqta-ocr:8080/v1',
    'modelId': 'nuqta-arabic-ocr-4b',
    'revision': revision + ':Q4_K_M:mmproj-f16',
    'timeout': 180,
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
