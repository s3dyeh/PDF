"""Single-image Nuqta OCR using its documented Markdown mode."""

from __future__ import annotations

import base64
import http.client
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.parse import urlsplit

from .book_ocr import _run_book_cli, book_cache_path
from .runtime import PdfRuntime

# Official Nuqta model-card Markdown mode, supported by the trained model.
MARKDOWN_PROMPT = ("Convert this document to Markdown: headings, paragraphs, lists and tables "
                   "in reading order. Include only the diacritics visible in the image.")
_MAX_RESPONSE = 2 * 1024 * 1024


@dataclass(frozen=True)
class Reading:
    text: str
    complete: bool
    reason: str
    calls: int = 1
    cache_hit: bool = False


def _repeated_tail(text: str) -> str | None:
    """Stop a repeated natural-language answer without treating numeric tables as loops."""
    tail = text[-4000:]
    for size in range(24, min(400, len(tail) // 4) + 1):
        repeats = 4 if size >= 96 else 8
        fragment = tail[-size:]
        if len(tail) < size * repeats or not tail.endswith(fragment * repeats):
            continue
        words = re.findall(r"[^\W\d_]+", re.sub(r"<[^>]*>", " ", fragment))
        if len(set(words)) >= 3:
            return text[:-(repeats - 1) * size]
    return None


def _server_read(image: bytes, runtime: PdfRuntime, max_tokens: int,
                 on_text: Callable[[int], None] | None = None) -> Reading:
    url = urlsplit(runtime.arabic_book_api_base.rstrip("/") + "/chat/completions")
    payload = {"model": runtime.arabic_book_model_id, "temperature": 0, "top_k": 1, "repeat_penalty": 1,
               "frequency_penalty": 0, "presence_penalty": 0, "max_tokens": max_tokens, "stream": True,
               "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": [
                   {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(image).decode("ascii")}},
                   {"type": "text", "text": MARKDOWN_PROMPT},
               ]}]}
    connection_type = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    deadline = monotonic() + runtime.arabic_book_timeout
    connection = connection_type(url.hostname, url.port, timeout=runtime.arabic_book_timeout)
    text = ""
    reason = "incomplete"
    last_check = 0
    thinking = 0
    try:
        connection.request("POST", url.path, body=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        sock = connection.sock
        response = connection.getresponse()
        with response:
            if response.status != 200:
                return Reading("", False, f"http_{response.status}")
            while True:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    reason = "timeout"
                    break
                if sock is not None:
                    sock.settimeout(remaining)
                line = response.readline(_MAX_RESPONSE + 1)
                if not line:
                    break
                if len(line) > _MAX_RESPONSE:
                    reason = "response_limit"
                    break
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                try:
                    choice = json.loads(data)["choices"][0]
                except (ValueError, KeyError, TypeError, IndexError):
                    continue
                chunk = choice.get("delta", {}).get("content")
                reasoning = choice.get("delta", {}).get("reasoning_content")
                if isinstance(reasoning, str):
                    thinking += len(reasoning)
                    if thinking > 256 and not text:
                        reason = "unexpected_thinking"
                        break
                if isinstance(chunk, str):
                    text += chunk
                if text.lstrip().startswith("<think>") and "</think>" not in text and len(text) > 256:
                    text, reason = "", "unexpected_thinking"
                    break
                if len(text) > _MAX_RESPONSE:
                    reason = "response_limit"
                    break
                if len(text) - last_check >= 128:
                    last_check = len(text)
                    if on_text:
                        on_text(last_check)
                    trimmed = _repeated_tail(text)
                    if trimmed is not None:
                        text, reason = trimmed, "repeated_output"
                        break
                if finish := choice.get("finish_reason"):
                    reason = str(finish)
                    break
    except (TimeoutError, OSError, http.client.HTTPException):
        reason = "timeout" if monotonic() >= deadline - 1 else "transport_error"
    finally:
        connection.close()
    text = re.sub(r"^\s*<think>.*?</think>\s*", "", text, flags=re.S).strip()
    if on_text:
        on_text(len(text))
    return Reading(text, reason == "stop" and bool(text), reason)


def read_page(image: bytes, runtime: PdfRuntime, max_tokens: int, on_text: Callable[[int], None] | None = None) -> Reading:
    """Cache completed readings and never repeat an inference after an incomplete answer."""
    try:
        cached = book_cache_path(runtime, image, prompt=MARKDOWN_PROMPT, max_tokens=max_tokens)
    except OSError:
        cached = None
    if cached is not None:
        try:
            value = json.loads(cached.read_text(encoding="utf-8"))
            if isinstance(value.get("text"), str) and value["text"]:
                return Reading(value["text"], True, "stop", 0, True)
        except (OSError, ValueError, AttributeError):
            pass
    if runtime.arabic_book_api_base:
        result = _server_read(image, runtime, max_tokens, on_text)
    else:
        paths = (runtime.arabic_book_executable, runtime.arabic_book_model, runtime.arabic_book_projection)
        if not all(path and Path(path).is_file() for path in paths):
            return Reading("", False, "model_unavailable", 0)
        executable, model, projection = (str(path) for path in paths)
        text, _ = _run_book_cli(executable, model, projection, image, runtime, prompt=MARKDOWN_PROMPT,
                                max_tokens=max_tokens, minimum_chars=1)
        result = Reading(text.strip(), bool(text.strip()), "stop" if text.strip() else "incomplete")
    if cached is not None and result.complete:
        try:
            cached.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=cached.parent, delete=False, mode="w", encoding="utf-8") as stream:
                temporary = Path(stream.name)
                json.dump({"text": result.text}, stream, ensure_ascii=False)
            try:
                os.replace(temporary, cached)
            finally:
                temporary.unlink(missing_ok=True)
        except OSError:
            pass
    return result
