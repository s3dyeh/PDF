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
