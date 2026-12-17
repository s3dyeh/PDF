#!/bin/bash
# Run as root on the Contabo host after the PDF container is healthy.
set -euo pipefail
umask 077
script=$(realpath "$0")
app=/opt/s3dyeh-pdf-runtime
site=pdf.s3dyeh.com
frontend=/root/docker/frontend
shared=$frontend/nginx/default.conf
webroot=$frontend/certbot/www
base=$frontend/certbot/conf/s3dyeh-pdf
vhost=$base/site.conf
include='include /etc/letsencrypt/s3dyeh-pdf/site.conf;'
network=s3dyeh-pdf-private
cd "$app"
exec 9>"$app/proxy.lock"
flock -n 9 || { echo 'Another PDF setup is running'; exit 1; }

restart_pdf() {
    docker compose config --quiet &&
        docker compose up -d --no-deps --no-build --pull never --wait --wait-timeout 150 pdf
}

idle() {
    docker compose exec -T pdf python -c '
import json,urllib.request as u
if json.load(u.urlopen("http://127.0.0.1:8765/health",timeout=10))["active"]:
    raise SystemExit("There are active jobs. Wait until they finish.")'
}

test_onnx() {
    docker compose exec -T pdf realsoft-pdf doctor --config /app/config.json
    local input=/dev/null
    if [[ -f pdf.password ]]; then input=pdf.password; fi
    docker compose exec -T pdf python -c "$(cat <<'PY'
import sys, base64
import pymupdf as pdf
from urllib.request import Request, urlopen
from realsoft_pdf import ParseResult

d = pdf.open()
p = d.new_page(width=500, height=240)
p.insert_htmlbox((30,30,470,100), '<div dir="rtl" style="font-size:28pt">إجمالي الصادرات</div>')
p.insert_text((60,155), "PDF TEST 2025", fontsize=24)
img = p.get_pixmap(dpi=200).tobytes("png")
req = Request("http://127.0.0.1:8765/parse?suffix=png&tier=basic&ocr_mode=ocr&format=zip", data=img, headers={"Content-Type":"application/octet-stream"})
password=sys.stdin.buffer.read().strip()
if password:
    req.add_header("Authorization","Basic "+base64.b64encode(b"pdf:"+password).decode())
with urlopen(req, timeout=180) as res:
    result = ParseResult.from_zip(res.read())
p = result.pages[0]
print(p.status, p.processing, repr(p.text))
assert p.processing.get("layout") and p.processing.get("route")=="forced_ocr"
assert p.status=="ocr_extracted" and result.search("اجمالي") and "2025" in p.text
print("ONNX PASS")
PY
)" < "$input"
}

enable_onnx() {
    if [[ -e docker-compose.override.yml || -e config-onnx.json ]]; then
        echo "Existing runtime settings found. Testing without overwriting."
        test_onnx
        return
    fi
    idle
    test -f docker-compose.yml
    test -f config.json
    for f in layout.onnx layout.yml detection.onnx recognition.onnx recognition.yml; do
        test -s "models/$f" || { echo "Missing $f"; exit 1; }
    done
    python3 - <<'PY'
import json
with open("config.json") as f: cfg=json.load(f)
cfg["local"]={"modelDirectory":"/models","modelRevision":"arabic-onnx-v1","onnxProvider":"CPUExecutionProvider"}
with open("config-onnx.json","x") as f: json.dump(cfg,f)
PY
    chmod 644 config-onnx.json
    cat >docker-compose.override.yml <<'YAML'
services:
  pdf:
    volumes:
      - ./config-onnx.json:/app/config.json:ro
      - ./models:/models:ro
YAML
    if ! restart_pdf || ! test_onnx; then
        local failed
        failed=$(mktemp -d "$app/onnx-failed.XXXXXXXX")
        mv docker-compose.override.yml config-onnx.json "$failed/"
        restart_pdf
        echo "Restored previous configuration. Failed settings in $failed"
        exit 1
    fi
}

check_access() {
    docker compose exec -T pdf python -c '
import sys,base64,urllib.request as u,urllib.error
url="http://127.0.0.1:8765/"
headers={"Host":"pdf.s3dyeh.com"}
try:
    u.urlopen(u.Request(url,headers=headers),timeout=8)
except urllib.error.HTTPError as e:
    if e.code!=401: raise
else:
    raise SystemExit("Anonymous access was not rejected")
headers["Authorization"]="Basic "+base64.b64encode(b"pdf:"+sys.stdin.buffer.read().strip()).decode()
r=u.urlopen(u.Request(url,headers=headers),timeout=8)
if r.status!=200 or "قارئ المستندات".encode() not in r.read(): raise SystemExit("Authenticated viewer failed")
print("AUTH PASS")' < pdf.password
}

secure_pdf() {
    if grep -Fq '# PDF-only authenticated upstream' docker-compose.override.yml; then
        check_access
        return
    fi
    idle
    test_onnx
    test -e config-onnx.json
    test "$(docker inspect -f '{{.HostConfig.NetworkMode}}' s3dyeh-pdf-app)" = none
    if docker network inspect "$network" >/dev/null 2>&1; then
        test "$(docker network inspect -f '{{index .Labels "com.docker.compose.project"}}' "$network")" = s3dyeh-pdf ||
            { echo "Network name in use"; exit 1; }
    fi
    if [[ ! -e pdf.password ]]; then
        (set -C; openssl rand -hex 24 > pdf.password)
    fi
    test "$(wc -c < pdf.password)" -eq 49
    grep -Eq '^[0-9a-f]{48}$' pdf.password
    chmod 600 pdf.password
    local digest backup
    digest=$(tr -d '\n' < pdf.password | sha256sum | cut -d' ' -f1)
    backup=$(mktemp -d "$app/isolated-backup.XXXXXXXX")
    cp docker-compose.override.yml "$backup/"
    echo "Backup: $backup"
    cat >"$backup/gateway.py" <<'PY'
"""Single-account HTTPS upstream. Only attach this service to a trusted proxy."""

import base64
import binascii
import hashlib
import os
import re
import secrets
from pathlib import Path

from starlette.datastructures import Headers
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import HTMLResponse, PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from realsoft_pdf.server import _UI, create_app

HOST = "pdf.s3dyeh.com"
# The CPU deployment includes layout and OCR, without the optional vision weights.
VIEWER = re.sub(r'<option value="(?:standard|advanced)">[^<]*</option>', "", _UI)


VIEWER = VIEWER.replace("تتم المعالجة محلياً على هذا الجهاز.", "عند بدء الاستخراج يُرسل الملف إلى خادم المعالجة ويُحفظ مؤقتًا في الذاكرة.")


def application() -> ASGIApp:
    digest = os.environ["PDF_PASSWORD_SHA256"]
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Invalid PDF password digest")
    app = create_app(Path(__file__).with_name("config.json"), max_jobs=2)

    async def authenticated(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        if scope["path"] == "/health" and (scope.get("client") or ("",))[0] == "127.0.0.1":
            await app(scope, receive, send)
            return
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
        if headers.get("origin") not in (None, "https://" + HOST):
            await PlainTextResponse("Invalid origin", 403)(scope, receive, send)
            return
        if scope["path"] == "/" and scope["method"] == "GET":
            await HTMLResponse(VIEWER)(scope, receive, send)
            return
        # The inner viewer only accepts loopback hosts. Validate externally first.
        forwarded = [(k, v) for k, v in scope["headers"] if k not in (b"host", b"authorization")]
        forwarded.append((b"host", b"127.0.0.1"))
        await app({**scope, "headers": forwarded}, receive, send)

    return TrustedHostMiddleware(authenticated, allowed_hosts=[HOST, "127.0.0.1"])
PY
    install -m 644 "$backup/gateway.py" "$app/pdf_gateway.py"
    cat >"$backup/new.yml" <<YAML
# PDF-only authenticated upstream
services:
  pdf:
    network_mode: !reset null
    networks: [pdf_only]
    environment:
      PDF_PASSWORD_SHA256: "$digest"
    volumes:
      - ./config-onnx.json:/app/config.json:ro
      - ./models:/models:ro
      - ./pdf_gateway.py:/app/pdf_gateway.py:ro
    command: [python, -m, uvicorn, pdf_gateway:application, --factory, --host, 0.0.0.0, --port, '8765', --no-access-log, --no-proxy-headers]
networks:
  pdf_only:
    name: s3dyeh-pdf-private
    internal: true
YAML
    docker compose -f docker-compose.yml -f "$backup/new.yml" config --quiet
    cp "$backup/new.yml" docker-compose.override.yml
    if ! restart_pdf || ! check_access || ! test_onnx; then
        cp "$backup/docker-compose.override.yml" docker-compose.override.yml
        restart_pdf
        echo "Restored isolated ONNX configuration"
        exit 1
    fi
    echo 'Private PDF service ready. No host port published.'
}

check_host() {
    check_access
    test -f "$shared" && test -d "$webroot" || { echo 'Unexpected frontend layout'; exit 1; }
    for pair in "$shared:/etc/nginx/conf.d/default.conf" "$webroot:/var/www/certbot" "$frontend/certbot/conf:/etc/letsencrypt"; do
        docker inspect nginx --format '{{range .Mounts}}{{printf "%s:%s\n" .Source .Destination}}{{end}}' |
            grep -Fx "$pair" >/dev/null || { echo "Missing bind mount $pair"; exit 1; }
    done
    docker exec nginx cat /etc/nginx/conf.d/default.conf | cmp - "$shared"
    docker exec nginx nginx -t
    test "$(docker inspect -f '{{.State.Health.Status}}' "$(docker compose ps -q pdf)")" = healthy ||
        { echo 'PDF is not healthy yet'; exit 1; }
}

connect_proxy() {
    test "$(docker network inspect "$network" -f '{{.Internal}}')" = true || { echo "Expected internal network"; exit 1; }
    if ! docker network inspect "$network" -f '{{range .Containers}}{{println .Name}}{{end}}' | grep -Fx nginx >/dev/null; then
        docker network connect "$network" nginx
    fi
}

cert() {
    certbot "$@" --config-dir "$base/acme" --work-dir "$app/acme-work" --logs-dir "$app/acme-logs" --cert-name "$site"
}

install_renewal() {
    local unit=/etc/systemd/system/s3dyeh-pdf-renew
    for file in "$unit.service" "$unit.timer"; do
        if [[ -e "$file" ]] && ! grep -Fxq '# Managed by s3dyeh-pdf' "$file"; then
            echo "Existing unit $file needs review"
            exit 1
        fi
    done
    if [[ "$script" != "$app/proxy-maintenance.sh" ]]; then
        install -m 700 "$script" "$app/proxy-maintenance.sh"
    fi
    cat > "$unit.service" <<'SERVICE'
# Managed by s3dyeh-pdf
[Unit]
Description=Renew pdf.s3dyeh.com certificate
After=docker.service network-online.target
[Service]
Type=oneshot
ExecStart=/bin/bash /opt/s3dyeh-pdf-runtime/proxy-maintenance.sh renew
SERVICE
    cat > "$unit.timer" <<'TIMER'
# Managed by s3dyeh-pdf
[Unit]
Description=Check pdf.s3dyeh.com certificate twice daily
[Timer]
OnCalendar=*-*-* 03,15:00:00
RandomizedDelaySec=30m
Persistent=true
[Install]
WantedBy=timers.target
TIMER
    chmod 644 "$unit.service" "$unit.timer"
    systemctl daemon-reload
    systemctl enable --now s3dyeh-pdf-renew.timer
    systemctl is-active s3dyeh-pdf-renew.timer
}

write_site() {
    cat <<'HTTP'
server {
    listen 80;
    access_log off;
    server_name pdf.s3dyeh.com;
    location ^~ /.well-known/acme-challenge/ {
        root /var/www/certbot;
        try_files $uri =404;
    }
    location / { return 308 https://pdf.s3dyeh.com$request_uri; }
}
server {
    listen 443 ssl;
    server_name pdf.s3dyeh.com;
HTTP
    if [[ "$1" == prepare ]]; then
        echo '    ssl_reject_handshake on;'
        echo '    return 444;'
    else
        cat <<'TLS'
    ssl_certificate /etc/letsencrypt/s3dyeh-pdf/acme/live/pdf.s3dyeh.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/s3dyeh-pdf/acme/live/pdf.s3dyeh.com/privkey.pem;
    resolver 127.0.0.11 valid=15s ipv6=off;
    access_log off;
    client_max_body_size 128m;
    location / {
        set $pdf_backend s3dyeh-pdf-app:8765;
        proxy_pass http://$pdf_backend;
        proxy_http_version 1.1;
        proxy_set_header Host pdf.s3dyeh.com;
        proxy_set_header X-Forwarded-Proto https;
        proxy_set_header X-Forwarded-For $remote_addr;
        proxy_request_buffering off;
        proxy_buffering off;
        proxy_read_timeout 900s;
        add_header Cache-Control "private, no-store" always;
        add_header X-Frame-Options DENY always;
        add_header X-Content-Type-Options nosniff always;
        add_header Referrer-Policy no-referrer always;
    }
TLS
    fi
    echo '}'
}

activate() {
    local mode=$1 backup first=0
    backup=$(mktemp -d "$app/nginx-backup.XXXXXXXX")
    cp "$shared" "$backup/default.conf"
    echo "Backup: $backup"
    if grep -Fxq "$include" "$shared"; then
        cp "$vhost" "$backup/site.conf"
    else
        if [[ "$mode" != prepare || -e "$vhost" ]] || docker exec nginx nginx -T 2>/dev/null | grep -F "$site" >/dev/null; then
            echo 'Unexpected existing configuration. Stopping.'
            exit 1
        fi
        first=1
    fi
    write_site "$mode" > "$base/site.new"
    cmp "$shared" "$backup/default.conf"
    mv "$base/site.new" "$vhost"
    if ((first)); then
        # The main config is a single-file bind mount. Preserve its inode.
        printf '\n%s\n' "$include" >> "$shared"
    fi
    if ! docker exec nginx nginx -t || ! docker exec nginx nginx -s reload; then
        if ((first)); then
            cat "$backup/default.conf" > "$shared"
            mv "$vhost" "$backup/failed.conf"
        else
            cp "$backup/site.conf" "$vhost"
        fi
        docker exec nginx nginx -t
        echo 'New configuration failed. Restored the previous files.'
        exit 1
    fi
}

case "$1" in
    onnx) enable_onnx ;;
    check) test_onnx ;;
    secure) secure_pdf ;;
    prepare)
        check_host
        connect_proxy
        mkdir -p "$base"
        if ! grep -Fxq "$include" "$shared"; then activate prepare; fi
        sleep 2
        curl --noproxy '*' -fsS --resolve "$site:80:127.0.0.1" -o /dev/null -w '%{redirect_url}' "http://$site/" |
            grep -Fx "https://$site/"
        echo 'HTTP ready. Add DNS A record pdf -> 194.195.87.213'
        ;;
    enable)
        check_host
        grep -Fxq "$include" "$shared"
        connect_proxy
        python3 -c 'import socket,sys; a={x[4][0] for x in socket.getaddrinfo("pdf.s3dyeh.com",443)}; sys.exit(0 if a=={"194.195.87.213"} else "Unexpected DNS: "+str(a))'
        cert certonly --webroot -w "$webroot" -d "$site" --keep-until-expiring
        activate enable
        sleep 2
        test "$(curl --noproxy '*' --resolve "$site:443:127.0.0.1" -sS -o /dev/null -w '%{http_code}' "https://$site/")" = 401
        printf 'user = "pdf:%s"\n' "$(cat pdf.password)" |
            curl --noproxy '*' --resolve "$site:443:127.0.0.1" -fsS -K - "https://$site/health"
        echo
        echo 'HTTPS and authentication verified'
        install_renewal
        ;;
    renew)
        connect_proxy
        cert renew --quiet --deploy-hook 'docker exec nginx nginx -t && docker exec nginx nginx -s reload'
        ;;
    reconnect) connect_proxy ;;
    *) echo "Usage: bash $0 onnx|check|secure|prepare|enable|renew|reconnect"; exit 2 ;;
esac
