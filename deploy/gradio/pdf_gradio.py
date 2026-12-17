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
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from realsoft_pdf.gradio_ui import _CSS, create_ui
from realsoft_pdf.server import create_app

HOST = "pdf.s3dyeh.com"
ORIGIN = "https://" + HOST


def application() -> ASGIApp:
    digest = os.environ["PDF_PASSWORD_SHA256"]
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Invalid PDF password digest")
    config = Path(os.environ.get("PDF_CONFIG", "/app/config.json"))
    api = create_app(config, max_jobs=2)
    ui = create_ui(config, hosted=True)
    Path(ui.GRADIO_CACHE).mkdir(parents=True, exist_ok=True)
    ui.queue(default_concurrency_limit=1, max_size=6)
    parent = FastAPI(lifespan=api.router.lifespan_context, docs_url=None, redoc_url=None, openapi_url=None)
    gr.mount_gradio_app(
        parent,
        ui,
        path="/",
        root_path=ORIGIN,
        server_port=8765,
        footer_links=[],
        css=_CSS,
        ssr_mode=False,
        enable_monitoring=False,
        mcp_server=False,
        max_file_size=128 * 1024 * 1024,
        show_error=False,
        blocked_paths=["/app", "/models", "/etc", "/proc", "/sys", "/run", "/root"],
        theme=gr.themes.Soft(
            primary_hue="blue",
            neutral_hue="slate",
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
        if path == "/_pdf_jobs" and (scope.get("client") or ("",))[0] == "127.0.0.1":
            queue = ui._queue
            await JSONResponse({"busy": bool(len(queue) or any(queue.active_jobs))})(scope, receive, send)
            return
        if path == "/health" and (scope.get("client") or ("",))[0] == "127.0.0.1":
            await api(scope, receive, send)
            return
        headers = Headers(scope=scope)
        scheme, _, token = headers.get("authorization", "").partition(" ")
        try:
            user, _, password = base64.b64decode(token, validate=True).partition(b":")
        except (ValueError, binascii.Error):
            user, password = b"", b""
        if (
            scheme.lower() != "basic"
            or user != b"pdf"
            or not secrets.compare_digest(hashlib.sha256(password).hexdigest(), digest)
        ):
            denied = PlainTextResponse("Authentication required", 401, {"WWW-Authenticate": 'Basic realm="PDF"'})
            await denied(scope, receive, send)
            return
        if headers.get("origin") not in (None, ORIGIN):
            await PlainTextResponse("Invalid origin", 403)(scope, receive, send)
            return
        is_api = path in {"/health", "/parse", "/tasks", "/openapi.json"} or path.startswith("/tasks/")
        clean = [
            (k, v)
            for k, v in scope["headers"]
            if k not in (b"authorization", b"host", b"forwarded", b"x-gradio-server")
            and not k.startswith(b"x-forwarded-")
        ]
        clean.append((b"host", b"127.0.0.1" if is_api else HOST.encode()))
        forwarded = {**scope, "headers": clean, "scheme": "https", "server": (HOST, 443)}
        await (api if is_api else parent)(forwarded, receive, send)

    return TrustedHostMiddleware(protected, allowed_hosts=[HOST, "127.0.0.1"])
