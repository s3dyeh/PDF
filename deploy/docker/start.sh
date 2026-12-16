#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
sha256sum --check --quiet SHA256SUMS
docker compose version
command -v openssl >/dev/null
if [ ! -e pdf.password ]; then
    (set -C; openssl rand -hex 24 > pdf.password)
fi
test "$(wc -c < pdf.password)" -eq 49
grep -Eq '^[0-9a-f]{48}$' pdf.password
digest=$(tr -d '\n' < pdf.password | sha256sum | cut -d' ' -f1)
printf 'PDF_PASSWORD_SHA256=%s\n' "$digest" > .env
docker compose config --quiet
docker compose up -d --build --no-deps --wait --wait-timeout 120 pdf
docker compose ps pdf
