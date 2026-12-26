"""Single-image Nuqta OCR using its documented Markdown mode."""

from __future__ import annotations

import base64
import http.client
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from socket import socket
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
from urllib.parse import urlsplit

from .book_ocr import _run_book_cli, book_cache_path
from .runtime import PdfRuntime

# Official Nuqta model-card Markdown mode, supported by the trained model.
MARKDOWN_PROMPT = ("Convert this document to Markdown: headings, paragraphs, lists and tables "
                   "in reading order. Include only the diacritics visible in the image.")
_MAX_RESPONSE = 2 * 1024 * 1024
_SLOT_WAIT_SECONDS = 15


@dataclass(frozen=True)
class Reading:
    text: str
    complete: bool
    reason: str
    calls: int = 1
    cache_hit: bool = False


@dataclass
class NuqtaRun:
    """Remember a persistent service failure across the batches of one document."""

    blocked_reason: str | None = None


def _slot_status(runtime: PdfRuntime) -> str | None:
    """Check the llama-server slot before uploading any image."""
    if not runtime.arabic_book_api_base:
        return "server_unavailable"
    headers = runtime.arabic_book_headers()
    if headers is None:
        return "missing_api_key"
    if not runtime.arabic_book_check_slots or runtime.arabic_book_api_dialect != "llama.cpp":
        return None
    url = urlsplit(runtime.arabic_book_api_base)
    base = url.path.rstrip("/").removesuffix("/v1")
    connection_type = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    connection = connection_type(url.hostname, url.port, timeout=5)
    # A slot query wakes a sleeping llama-server and can time out during model reload.
    # The OCR POST already allows for the longer cold-start time.
    try:
        connection.request("GET", base + "/props", headers=headers)
        with connection.getresponse() as response:
            if response.status == 200:
                properties = json.loads(response.read(_MAX_RESPONSE))
                if isinstance(properties, dict) and properties.get("is_sleeping") is True:
                    return None
    except (OSError, http.client.HTTPException, ValueError):
        pass  # A proxy or an older server may not expose this optional endpoint.
    finally:
        connection.close()
    try:
        connection.request("GET", base + "/slots?fail_on_no_slot=1", headers=headers)
        with connection.getresponse() as response:
            if response.status in {429, 503}:
                return "server_busy"
            if response.status in {401, 403}:
                return f"http_{response.status}"
            if response.status in {404, 405, 501}:
                return None  # Other OpenAI-compatible servers need not expose slots.
            if response.status != 200:
                return "server_unavailable"
            slots = json.loads(response.read(_MAX_RESPONSE))
            if isinstance(slots, list) and slots and all(isinstance(slot, dict) and slot.get("is_processing") for slot in slots):
                return "server_busy"
    except (OSError, http.client.HTTPException):
        return "server_unavailable"
    except ValueError:
        return None
    finally:
        connection.close()
    return None


def _wait_for_slot(runtime: PdfRuntime, on_text: Callable[[int], None] | None) -> str | None:
    deadline = monotonic() + min(_SLOT_WAIT_SECONDS, runtime.arabic_book_timeout)
    while (status := _slot_status(runtime)) == "server_busy" and monotonic() < deadline:
        if on_text:
            on_text(0)
        sleep(min(2, max(0, deadline - monotonic())))
    return status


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


def _closed_tables(text: str) -> bool:
    return len(re.findall(r"<table\b", text, re.I)) == len(re.findall(r"</table\s*>", text, re.I))


def _server_read(image: bytes, runtime: PdfRuntime, max_tokens: int,
                 on_text: Callable[[int], None] | None = None, *, prompt: str = MARKDOWN_PROMPT,
                 response_schema: dict | None = None) -> Reading:
    if not runtime.arabic_book_api_base:
        return Reading("", False, "server_unavailable", 0)
    headers = runtime.arabic_book_headers()
    if headers is None:
        return Reading("", False, "missing_api_key", 0)
    if blocked := _wait_for_slot(runtime, on_text):
        return Reading("", False, blocked, 0)
    url = urlsplit(runtime.arabic_book_api_base.rstrip("/") + "/chat/completions")
    payload = {"model": runtime.arabic_book_model_id, "temperature": 0,
               "frequency_penalty": 0, "presence_penalty": 0, "max_tokens": max_tokens, "stream": True,
               "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": [
                   {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(image).decode("ascii")}},
                   {"type": "text", "text": prompt},
               ]}]}
    llama = runtime.arabic_book_api_dialect == "llama.cpp"
    if llama:
        payload.update(top_k=1, repeat_penalty=1, reasoning_effort="none", reasoning_format="none")
    if response_schema is not None:
        payload["response_format"] = ({"type": "json_schema", "schema": response_schema} if llama else
                                      {"type": "json_schema", "json_schema": {
                                          "name": "nuqta_rows", "schema": response_schema, "strict": True}})
    connection_type = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    deadline = monotonic() + runtime.arabic_book_timeout
    connection = connection_type(url.hostname, url.port, timeout=runtime.arabic_book_timeout)
    text = ""
    reason = "incomplete"
    response_started = False
    try:
        connection.request("POST", url.path, body=json.dumps(payload).encode(),
                           headers={"Content-Type": "application/json", **headers})
        sock = connection.sock
        response = connection.getresponse()
        response_started = True
        with response:
            if response.status != 200:
                return Reading("", False, "server_busy" if response.status in {429, 503} else f"http_{response.status}")
            if "application/json" in (response.getheader("Content-Type") or ""):
                try:
                    choice = json.loads(response.read(_MAX_RESPONSE))["choices"][0]
                    text = choice["message"].get("content") or ""
                    reason = choice.get("finish_reason") or "incomplete"
                except (ValueError, TypeError, KeyError, IndexError, AttributeError):
                    reason = "invalid_response"
            else:
                text, reason = _read_events(response, sock, runtime.arabic_book_timeout, deadline, on_text)
    except TimeoutError:
        reason = "timeout"
    except (OSError, http.client.HTTPException):
        reason = "transport_error" if response_started else "server_unavailable"
    finally:
        connection.close()
    if not isinstance(text, str):
        return Reading("", False, "invalid_response")
    text = re.sub(r"^\s*<think>.*?</think>\s*", "", text, flags=re.S).strip()
    if text.startswith("<think>"):
        text, reason = "", "unexpected_thinking"
    if on_text:
        on_text(len(text))
    return Reading(text, reason == "stop" and bool(text), reason if text or reason != "stop" else "empty_response")


def _read_events(response: http.client.HTTPResponse, sock: socket | None, timeout: int, deadline: float,
                 on_text: Callable[[int], None] | None) -> tuple[str, str]:
    """Allow active decoding to finish and time out only when output stops progressing."""
    text = ""
    reason = "incomplete"
    last_check = 0
    thinking = 0
    try:
        while True:
            remaining = deadline - monotonic()
            if remaining <= 0:
                reason = "timeout"
                break
            if sock is not None:
                try:
                    sock.settimeout(remaining)
                except OSError:
                    # HTTPResponse may retain its reader after HTTPConnection closes its socket.
                    pass
            line = response.readline(_MAX_RESPONSE + 1)
            if not line:
                break
            if len(line) > _MAX_RESPONSE:
                reason = "response_limit"
                break
            if not line.startswith(b"data:"):
                if line.startswith(b":") and on_text:
                    on_text(len(text))
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            try:
                event = json.loads(data)
                if isinstance(event, dict) and event.get("error"):
                    reason = "server_error"
                    break
                choice = event["choices"][0]
            except (ValueError, KeyError, TypeError, IndexError):
                continue
            if not isinstance(choice, dict) or not isinstance(delta := choice.get("delta", {}), dict):
                continue
            chunk = delta.get("content")
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(reasoning, str):
                thinking += len(reasoning)
                if thinking > 256 and not text:
                    reason = "unexpected_thinking"
                    break
            if isinstance(chunk, str) and chunk:
                text += chunk
                deadline = monotonic() + timeout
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
    except TimeoutError:
        reason = "timeout"
    except (OSError, http.client.HTTPException):
        reason = "transport_error"
    return text, reason


def read_page(image: bytes, runtime: PdfRuntime, max_tokens: int, on_text: Callable[[int], None] | None = None,
              run: NuqtaRun | None = None, *, prompt: str = MARKDOWN_PROMPT,
              validator: Callable[[str], bool] | None = None, response_schema: dict | None = None,
              text_evidence_only: bool = False) -> Reading:
    """Cache complete responses and respect the document's service availability."""
    closed_tables = prompt == MARKDOWN_PROMPT and not text_evidence_only
    try:
        cache_prompt = prompt if response_schema is None else prompt + "\n" + json.dumps(response_schema, sort_keys=True)
        if text_evidence_only:
            cache_prompt += "\n[text evidence]"
        cached = book_cache_path(runtime, image, prompt=cache_prompt, max_tokens=max_tokens)
    except OSError:
        cached = None
    if cached is not None:
        try:
            value = json.loads(cached.read_text(encoding="utf-8"))
            text = value.get("text")
            if (isinstance(text, str) and text and (not closed_tables or _closed_tables(text))
                    and (validator is None or validator(text))):
                return Reading(text, True, "stop", 0, True)
        except (OSError, ValueError, AttributeError):
            pass
    if run and run.blocked_reason:
        return Reading("", False, run.blocked_reason, 0)
    if runtime.nuqta_client is not None:
        if prompt != MARKDOWN_PROMPT or response_schema is not None:
            return Reading("", False, "unsupported_response_schema", 0)
        try:
            text = runtime.nuqta_client.read_markdown(image)
        except Exception:
            # The application owns the transport and its error types.
            result = Reading("", False, "server_unavailable")
        else:
            if not isinstance(text, str):
                result = Reading("", False, "invalid_response")
            elif not text.strip():
                result = Reading("", False, "empty_response")
            else:
                result = Reading(text.strip(), True, "stop")
                if on_text:
                    on_text(len(result.text))
    elif runtime.arabic_book_api_base:
        if response_schema is not None:
            result = _server_read(image, runtime, max_tokens, on_text, prompt=prompt, response_schema=response_schema)
        elif prompt != MARKDOWN_PROMPT:
            result = _server_read(image, runtime, max_tokens, on_text, prompt=prompt)
        else:
            result = _server_read(image, runtime, max_tokens, on_text)
    else:
        paths = (runtime.arabic_book_executable, runtime.arabic_book_model, runtime.arabic_book_projection)
        if not all(path and Path(path).is_file() for path in paths):
            result = Reading("", False, "model_unavailable", 0)
        else:
            executable, model, projection = (str(path) for path in paths)
            options = {"image_max_tokens": 512} if text_evidence_only else {}
            text, _ = _run_book_cli(executable, model, projection, image, runtime, prompt=prompt,
                                    max_tokens=max_tokens, minimum_chars=1, **options)
            result = Reading(text.strip(), bool(text.strip()), "stop" if text.strip() else "incomplete")
    if closed_tables and result.complete and not _closed_tables(result.text):
        result = replace(result, complete=False, reason="incomplete_table")
    if result.complete and validator is not None and not validator(result.text):
        result = replace(result, complete=False, reason="invalid_response")
    if run and result.reason in {"server_busy", "server_unavailable", "model_unavailable", "missing_api_key", "http_401", "http_403", "http_404",
                                 "http_502", "http_504"}:
        run.blocked_reason = result.reason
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
