#!/usr/bin/env bash
# Update only the existing, private Gradio deployment. Pull from Git separately.
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/.."
runtime=/opt/s3dyeh-pdf-runtime
case "$#" in
    0) set -- update ;;
    1) ;;
    *) echo "Usage: bash deploy/update.sh [stage|activate|verify|rollback]" >&2; exit 2 ;;
esac
test -d "$runtime" || { echo "Missing PDF runtime $runtime" >&2; exit 1; }
exec 9>"$runtime/proxy.lock"
flock -n 9 || { echo "Another PDF operation is active." >&2; exit 1; }
exec python3 -I deploy/update.py "$1"
