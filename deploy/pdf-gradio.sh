#!/usr/bin/env bash
# Backward-compatible commands for the previous in-repository Gradio helper.
set -euo pipefail
case "${1:-}" in
    stage|activate|verify|rollback) exec bash "$(dirname "$(realpath "$0")")/update.sh" "$@" ;;
    *) echo "Use bash deploy/update.sh [stage|activate|verify|rollback]" >&2; exit 2 ;;
esac
