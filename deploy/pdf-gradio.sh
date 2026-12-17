#!/bin/bash
# Deployment helper for the existing isolated PDF service. Never modify the shared proxy.
set -euo pipefail
umask 077
repo=/opt/s3dyeh-pdf
runtime=/opt/s3dyeh-pdf-runtime
base=s3dyeh-pdf:gradio-3fb62ba81cfc
deps=s3dyeh-pdf:gradio-deps-6.17.3
ref=$(git -C "$repo" rev-parse HEAD)
override=docker-compose.override.yml
site=pdf.s3dyeh.com
script=$(realpath "$0")
cd "$runtime"
exec 9>proxy.lock
flock -n 9 || { echo "Another PDF deployment is active"; exit 1; }
test -f "$override" && test -s pdf.password && test -f config-onnx.json || { echo "Missing runtime settings"; exit 1; }
slot=$runtime/gradio-fixed-release
mkdir -p "$slot"
chmod 700 "$slot"
tag=s3dyeh-pdf:gradio-$(sha256sum "$script" | cut -c1-12)-${ref:0:7}

up() {
    docker compose config --quiet &&
    docker compose up -d --no-deps --no-build --pull never --wait --wait-timeout 150 pdf
}

current() {
    docker inspect --format '{{.Config.Image}}' s3dyeh-pdf-app
}

check_idle() {
    docker compose exec -T pdf python -c '
import json, urllib.request
with urllib.request.urlopen("http://127.0.0.1:8765/health",timeout=10) as r:
    if json.load(r)["active"]: raise SystemExit("Wait for active API jobs before switching.")'
}

build_deps() {
    docker image inspect s3dyeh-pdf:9a68b04 >/dev/null
    docker build --pull=false -t "$deps" - <<'DOCKERFILE'
FROM s3dyeh-pdf:9a68b04
USER root
ENV GRADIO_ANALYTICS_ENABLED=False GRADIO_TEMP_DIR=/tmp/pdf-gradio HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
RUN python -m pip install --no-cache-dir gradio==6.17.3 fastapi==0.168.1 starlette==1.10.0 && python -m pip check
USER 10001:10001
RUN python -c 'import gradio; print(gradio.__version__)'
DOCKERFILE
}

stage() {
    local build
    test "$(current)" = "$base" || { echo 'Unexpected PDF image, stopping'; exit 1; }
    docker image inspect "$deps" >/dev/null || build_deps
    build=$(mktemp -d "$slot/build.XXXXXXXX")
    git -C "$repo" archive "$ref" realsoft_pdf/gradio_ui.py realsoft_pdf/gradio_ui.css | tar -xf - -C "$build"
    # Apply a local UI patch only in the temporary build directory when bundled.
    cat >"$build/pdf_gradio.py" <<'PY'
"""Serve the existing workbench and PDF API under one authenticated HTTPS origin."""
import base64
import binascii
import hashlib
import os
import re
import secrets
from pathlib import Path

import gradio as gr
from fastapi import FastAPI
from starlette.datastructures import Headers
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from realsoft_pdf.gradio_ui import _CSS, create_ui
from realsoft_pdf.server import create_app

HOST = "pdf.s3dyeh.com"
ORIGIN = "https://" + HOST


def application() -> ASGIApp:
    digest = os.environ["PDF_PASSWORD_SHA256"]
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Invalid PDF password digest")
    config = Path(__file__).with_name("config.json")
    api = create_app(config, max_jobs=2)
    ui = create_ui(config)
    Path(ui.GRADIO_CACHE).mkdir(parents=True, exist_ok=True)
    ui.queue(default_concurrency_limit=1, max_size=6)
    parent = FastAPI(
        lifespan=api.router.lifespan_context, docs_url=None, redoc_url=None, openapi_url=None
    )
    gr.mount_gradio_app(
        parent, ui, path="/", root_path=ORIGIN, server_port=8765,
        footer_links=[], css=_CSS, ssr_mode=False, enable_monitoring=False,
        mcp_server=False, max_file_size=128 * 1024 * 1024, show_error=False,
        blocked_paths=["/app", "/models", "/etc", "/proc", "/sys", "/run", "/root"],
        theme=gr.themes.Soft(
            primary_hue="blue", neutral_hue="slate",
            font=["Segoe UI", "Dubai", "Tahoma", "Arial", "sans-serif"],
            font_mono=["Consolas", "monospace"],
        ),
    )

    async def protected(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await parent(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        path = scope["path"]
        if path == "/health" and (scope.get("client") or ("",))[0] == "127.0.0.1":
            await api(scope, receive, send)
            return
        headers = Headers(scope=scope)
        scheme, _, token = headers.get("authorization", "").partition(" ")
        try:
            user, _, password = base64.b64decode(token, validate=True).partition(b":")
        except (ValueError, binascii.Error):
            user, password = b"", b""
        if scheme.lower() != "basic" or user != b"pdf" or not secrets.compare_digest(
            hashlib.sha256(password).hexdigest(), digest
        ):
            denied = PlainTextResponse("Authentication required", 401, {"WWW-Authenticate": 'Basic realm="PDF"'})
            await denied(scope, receive, send)
            return
        if headers.get("origin") not in (None, ORIGIN):
            await PlainTextResponse("Invalid origin", 403)(scope, receive, send)
            return
        is_api = path in {"/health", "/parse", "/tasks", "/openapi.json"} or path.startswith("/tasks/")
        clean = [(k, v) for k, v in scope["headers"]
                 if k not in (b"authorization", b"host", b"forwarded", b"x-gradio-server") and not k.startswith(b"x-forwarded-")]
        clean.append((b"host", b"127.0.0.1" if is_api else HOST.encode()))
        forwarded = {**scope, "headers": clean, "scheme": "https", "server": (HOST, 443)}
        await (api if is_api else parent)(forwarded, receive, send)

    return TrustedHostMiddleware(protected, allowed_hosts=[HOST, "127.0.0.1"])
PY
    cat >"$build/probe.py" <<'PY'
import os
import hashlib
import secrets
import pymupdf
import gradio
from fastapi.testclient import TestClient
from realsoft_pdf import ParseResult
from realsoft_pdf.gradio_ui import _CSS
from pdf_gradio import application, ORIGIN

password = secrets.token_hex(24)
os.environ["PDF_PASSWORD_SHA256"] = hashlib.sha256(password.encode()).hexdigest()
assert gradio.__version__ == "6.17.3"
with TestClient(application(),base_url=ORIGIN) as client:
    for path in ("/","/config","/health","/gradio_api/info"):
        assert client.get(path).status_code == 401, path
    assert client.post("/gradio_api/upload",content=b"x").status_code == 401
    assert client.get("/", auth=("pdf","bad")).status_code == 401
    client.auth=("pdf", password)
    assert client.get("/", headers={"Origin":"https://unexpected.invalid"}).status_code == 403
    assert client.get("/health").json()["active"] == 0
    front=client.get("/")
    assert front.status_code == 200 and "RealSoft PDF" in front.text
    cfg=client.get("/config").json()
    print("Gradio",cfg["version"],"root",cfg.get("root"), "css",len(cfg.get("css") or ""))
    assert cfg.get("root","").rstrip("/") == ORIGIN
    assert cfg["css"].strip()==_CSS.strip()
    components={c["props"].get("elem_id"): c for c in cfg["components"]}
    assert {"upload","range","auto","reader","run","save","download","find","workspace"} <= components.keys()
    assert not {"tier","options"}.intersection(components)
    assert "المعالجة على الخادم" in components["mast"]["props"]["value"]
    assert any(d["api_name"]=="extract" for d in cfg["dependencies"])
    assert any(d["api_name"]=="export_file" for d in cfg["dependencies"])
    with pymupdf.open() as doc:
        page=doc.new_page()
        page.insert_text((120,380),"PDF service test 2026",fontname="hebo")
        page.insert_text((120,440),"Italic",fontname="heit")
        data=doc.tobytes()
    upload=client.post("/gradio_api/upload",files={"files":("test.pdf",data,"application/pdf")})
    assert upload.status_code == 200 and len(upload.json()) == 1, upload.text[:240]
    r=client.post("/parse?suffix=pdf&ocr_mode=txt&format=zip",headers={"Content-Type":"application/octet-stream"},content=data)
    assert r.status_code==200 and ParseResult.from_zip(r.content).search("service test 2026")
    print("PASS: auth, Gradio, theme, tools, upload and PDF API")
    import json
    session=secrets.token_hex(10)
    def predict(name, inputs):
        dep=next(d for d in cfg["dependencies"] if d["api_name"]==name)
        r=client.post("/gradio_api/queue/join",json={"fn_index":dep["id"],"data":inputs,"session_hash":session, "trigger_id":dep["targets"][0][0],"event_data":{}})
        assert r.status_code==200,r.text[:100]
        result=client.get("/gradio_api/queue/data",params={"session_hash":session})
        messages=[json.loads(s[6:]) for s in result.text.splitlines() if s.startswith("data: {")]
        msg=next(m for m in messages if m["msg"]=="process_completed")
        assert msg["success"], str(msg)[:260]
        return msg["output"]["data"]
    fd={"path":upload.json()[0],"orig_name":"test.pdf","meta":{"_type":"gradio.FileData"}}
    out=predict("extract",[fd,"",True])
    assert "service test 2026" in str(out),str(out)[:800]
    print("PASS: Gradio extract")
    files=predict("export_file",[None,"markdown"])
    url=files[0]["url"]
    assert url.startswith(ORIGIN+"/"), url
    assert "service test 2026" in client.get(url).text
    package=predict("export_file",[None,"zip"])
    result=ParseResult.from_zip(client.get(package[0]["url"]).content)
    assert result.tier=="basic" and result.parse_mode=="auto"
    assert result.pages[0].processing["layout"]
    runs=[r for b in result.pages[0].blocks for r in b.runs]
    assert any(r.bold for r in runs) and any(r.italic for r in runs)
    print("PASS: Basic layout, automatic text, bold and italic")
    print("PASS: Gradio authenticated export")
PY
    cat >"$build/Dockerfile" <<'DOCKERFILE'
FROM s3dyeh-pdf:gradio-deps-6.17.3
WORKDIR /app
COPY --chmod=0644 realsoft_pdf/gradio_ui.py realsoft_pdf/gradio_ui.css /app/realsoft_pdf/
COPY --chmod=0644 pdf_gradio.py probe.py /app/
USER 10001:10001
DOCKERFILE
    python3 - "$build/realsoft_pdf/gradio_ui.py" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
src = p.read_text(encoding="utf-8")
assert src.count("المعالجة على جهازك")==1
p.write_text(src.replace("المعالجة على جهازك", "المعالجة على الخادم"),encoding="utf-8")
PY
    docker build --pull=false -t "$tag" "$build"
    timeout 240 docker run --init --rm --network none --memory=2400m --cpus=1 --pids-limit=192 \
        --read-only --tmpfs /tmp:rw,nosuid,nodev,size=512m,mode=1777 \
        --cap-drop ALL --security-opt no-new-privileges:true \
        -v "$runtime/config-onnx.json:/app/config.json:ro" -v "$runtime/models:/models:ro" \
        "$tag" python /app/probe.py
    cp "$override" "$build/before.yml"
    python3 - "$override" "$build/after.yml" "$tag" "$base" <<'PY'
import sys
from pathlib import Path
src = Path(sys.argv[1]).read_text()
previous="    image: "+sys.argv[4]+"\n"
assert src.count(previous)==1 and src.count("pdf_gradio:application")==1
src=src.replace(previous,"    image: "+sys.argv[3]+"\n")
Path(sys.argv[2]).write_text(src)
PY
    docker compose -f docker-compose.yml -f "$build/after.yml" config --format json | python3 -c '
import sys,json
config=json.load(sys.stdin)
s=config["services"]["pdf"]
assert config["name"]=="s3dyeh-pdf" and s["image"]==sys.argv[1] and not s.get("ports")
assert "pdf_gradio:application" in s["command"] and set(s["networks"])=={"pdf_only"}
assert config["networks"]["pdf_only"]["internal"] and config["networks"]["pdf_only"]["name"]=="s3dyeh-pdf-private"
assert s["environment"]["PDF_PASSWORD_SHA256"] and s["read_only"]
assert s["container_name"]=="s3dyeh-pdf-app"
' "$tag"
    docker image inspect -f '{{.Id}}' "$tag" >"$build/id"
    echo "$build" >"$slot/candidate"
    echo "STAGE PASS - active site unchanged"
}

site_get() {
    printf 'user = "pdf:%s"\n' "$(cat pdf.password)" |
        curl --max-time 12 --noproxy '*' --resolve "$site:443:127.0.0.1" -fsS -K - "https://$site/$1"
}

verify() {
    local code
    code=$(curl --max-time 10 --noproxy '*' --resolve "$site:443:127.0.0.1" -sS -o /dev/null -w '%{http_code}' "https://$site/") || return 1
    test "$code" = 401 || return 1
    site_get health | python3 -c 'import json,sys; assert json.load(sys.stdin)["version"]' || return 1
    site_get config | python3 -c '
import json,sys
d=json.load(sys.stdin)
assert d["version"]=="6.17.3" and d["root"].rstrip("/")=="https://pdf.s3dyeh.com"
assert {"workspace","reader","upload","save"} <= {c["props"].get("elem_id") for c in d["components"]}
assert not {"tier","options"}.intersection(c["props"].get("elem_id") for c in d["components"])
assert len(next(dep for dep in d["dependencies"] if dep["api_name"]=="extract")["inputs"])==3
assert "المعالجة على الخادم" in str(d)
' || return 1
    site_get '' | grep -F 'RealSoft PDF' >/dev/null || return 1
    echo "LIVE PASS - fixed Gradio settings, authentication, API and TLS"
}

restore() {
    local backup
    backup=$(cat "$slot/previous")
    test -s "$backup/before.yml"
    cmp -s "$backup/after.yml" "$override" || { echo "Settings changed since activation, not overwriting."; exit 1; }
    cp "$backup/before.yml" "$override"
    up
    echo "Restored previous PDF viewer"
}

activate() {
    local build n
    build=$(cat "$slot/candidate")
    cmp -s "$override" "$build/before.yml" || { echo "Runtime changed: stage again"; exit 1; }
    test "$(current)" = "$base" || { echo "Unexpected running PDF version"; exit 1; }
    test "$(docker image inspect -f '{{.Id}}' "$tag")" = "$(cat "$build/id")"
    check_idle
    echo "$build" > "$slot/previous"
    echo "Backup: $build/before.yml"
    cp "$build/after.yml" "$override"
    if up; then
        for n in 1 2 3 4 5 6; do
            if verify; then return 0; fi
            sleep 5
        done
    fi
    echo "Live verification failed. Rolling back the PDF container."
    restore
    exit 1
}

case "$1" in
    stage) stage ;;
    activate) activate ;;
    verify) verify ;;
    rollback) restore ;;
    *) echo "bash $0 stage|activate|verify|rollback"; exit 2 ;;
esac
