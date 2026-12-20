"""Recover single-column Arabic book lines and verify printed identifiers."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import subprocess
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

from .digits import numeric_literal
from .extract import _unit
from .historical_digits import glyph_components, glyph_feature
from .runtime import PdfRuntime

_IDENTIFIER = re.compile(r"(?<![\d/])(?P<number>\d{1,5})[ \t]*[-–][ \t]*(?=[\u0600-\u06ff])")
_BOOK_PROMPT = ("Transcribe the Arabic text in this image exactly as written. "
                "Include only the diacritics (tashkeel) that are visible in the image.")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req: Request, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


def _json_request(url: str, timeout: int, payload: dict | None = None) -> dict:
    request = Request(url, data=json.dumps(payload).encode("utf-8") if payload is not None else None,
                      headers={"Content-Type": "application/json"})
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    with opener.open(request, timeout=timeout) as response:
        data = response.read(2 * 1024 * 1024 + 1)
    if len(data) > 2 * 1024 * 1024:
        raise ValueError("Arabic book OCR response exceeds the configured limit")
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("Arabic book OCR returned an invalid response")
    return value


def check_book_server(runtime: PdfRuntime) -> bool:
    """Check availability and the exact configured model without reading a document."""
    if not runtime.arabic_book_api_base or not runtime.arabic_book_model_id:
        return False
    base = runtime.arabic_book_api_base.rstrip("/")
    url = urlsplit(base)
    health = urlunsplit((url.scheme, url.netloc, "/health", "", ""))
    try:
        _json_request(health, 5)
        models = _json_request(base + "/models", 5)
        return any(row.get("id") == runtime.arabic_book_model_id for row in models.get("data", []))
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def _read_book_server(image: bytes, runtime: PdfRuntime, *, prompt: str = _BOOK_PROMPT, max_tokens: int = 4096) -> str:
    if not runtime.arabic_book_api_base or not runtime.arabic_book_model_id:
        return ""
    payload = {"model": runtime.arabic_book_model_id, "temperature": 0, "top_k": 1,
               "repeat_penalty": 1, "max_tokens": max_tokens, "stream": False,
               "chat_template_kwargs": {"enable_thinking": False},
               "messages": [{"role": "user", "content": [
                   {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(image).decode("ascii")}},
                   {"type": "text", "text": prompt},
               ]}]}
    try:
        result = _json_request(runtime.arabic_book_api_base.rstrip("/") + "/chat/completions",
                               runtime.arabic_book_timeout, payload)
        choice = result["choices"][0]
        if choice["finish_reason"] != "stop" or not isinstance(choice["message"]["content"], str):
            return ""
        return choice["message"]["content"].strip()
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return ""


def _spans(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def book_line_boxes(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Find the dense line cores and retain margins for their printed diacritics."""
    height, width = gray.shape
    ink = gray < 140
    projection = ink[:, round(width * .035):round(width * .965)].sum(axis=1)
    smooth = np.convolve(projection, np.ones(5) / 5, mode="same")
    runs: list[tuple[int, int]] = []
    for a, b in _spans(smooth >= max(12, width * .017)):
        top, bottom = int(a), int(b)
        if (runs and top - runs[-1][1] <= round(width * .004)
                and min(bottom - top, runs[-1][1] - runs[-1][0]) < round(width * .012)):
            runs[-1] = (runs[-1][0], bottom)
        else:
            runs.append((top, bottom))
    runs = [(a, b) for a, b in runs if b - a >= width * .012 and smooth[a:b].max() >= width * .035]
    boxes = []
    for i, (a, b) in enumerate(runs):
        previous = runs[i - 1][1] if i else 0
        following = runs[i + 1][0] if i + 1 < len(runs) else height
        top, bottom = max(previous, a - round(width * .014)), min(following, b + round(width * .014))
        if i and previous < a:
            top = max(top, previous + int(np.argmin(projection[previous:a])))
        if i + 1 < len(runs) and b < following:
            bottom = min(bottom, b + int(np.argmin(projection[b:following])))
        active = np.flatnonzero(ink[top:bottom].sum(axis=0) >= 2)
        if not len(active):
            continue
        left, right = max(0, int(active[0]) - 6), min(width, int(active[-1]) + 7)
        if right - left < width * .035:
            continue
        # Exclude rules and ornamental borders. Keep the adjacent text lines.
        line_ink = ink[top:bottom, left:right]
        if line_ink.sum(axis=1).max() >= .83 * (right - left) and bottom - top < width * .026:
            continue
        boxes.append((left, top, right, bottom))
    return boxes


def digit_feature(crop: np.ndarray) -> np.ndarray:
    """Remove thin printing bridges and isolate the principal connected glyph."""
    padded = np.pad(crop, ((2, 2), (2, 2)), constant_values=255)
    clean = np.asarray(Image.fromarray(padded).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3)))
    pending = set(zip(*np.where(clean < 180)))
    largest = []
    while pending:
        stack = [pending.pop()]
        points = []
        while stack:
            y, x = stack.pop()
            points.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    neighbor = (y + dy, x + dx)
                    if neighbor in pending:
                        pending.remove(neighbor)
                        stack.append(neighbor)
        if len(points) > len(largest):
            largest = points
    mask = np.full(clean.shape, 255, dtype=np.uint8)
    if largest:
        ys, xs = zip(*largest)
        mask[ys, xs] = 0
    return glyph_feature(mask)


class BookDigits:
    """Independent classifier trained on printed Arabic book identifiers."""

    def __init__(self, model: dict) -> None:
        self.labels = np.array(model["labels"])
        features = np.frombuffer(base64.b64decode(model["features"]), dtype=np.uint8)
        self.features = features.reshape(len(self.labels), -1).astype(np.float32) / 255
        self.classes = sorted(set(self.labels))

    def classify(self, crop: np.ndarray) -> str | None:
        feature = digit_feature(crop).astype(np.float32) / 255
        distance = np.mean((self.features - feature) ** 2, axis=1)
        ranks = sorted((float(distance[self.labels == c].min()), c) for c in self.classes)
        if ranks[0][0] > .08 or ranks[1][0] - ranks[0][0] < .012:
            return None
        return str(ranks[0][1])


@lru_cache(maxsize=1)
def book_digits() -> BookDigits:
    model = files("s3dyeh").joinpath("resources", "arabic_book_digits.json")
    return BookDigits(json.loads(model.read_text(encoding="utf-8")))


def identifier_glyphs(gray: np.ndarray, box: tuple[int, int, int, int]) -> list[tuple[int, int, int, int]]:
    """Locate a right-aligned numeral run to the right of a short printed dash."""
    left, top, right, bottom = box
    height = bottom - top
    offset = max(left, right - int(max(140, height * 3.4)))
    components = [b for b in glyph_components(gray[top:bottom, offset:right]) if b[4] >= 5]
    candidates = []
    for a, y, c, end, _ in components:
        width, glyph_height = c - a, end - y
        if width < 1.65 * glyph_height or width < 8 or glyph_height > max(9, .22 * height):
            continue
        digits = [item for item in components if item[0] >= c + 2]
        if not 1 <= len(digits) <= 5:
            continue
        if any(d[2] - d[0] > height or d[3] - d[1] > .9 * height for d in digits):
            continue
        typical = max(d[3] - d[1] for d in digits)
        if typical < max(12, .25 * height) or max(d[3] for d in digits) - min(d[1] for d in digits) > 1.2 * typical:
            continue
        if any(second[0] - first[2] > .65 * typical for first, second in zip(digits, digits[1:])):
            continue
        if not all(abs((d[1] + d[3]) / 2 - (y + end) / 2) < .95 * typical for d in digits):
            continue
        if not 3 <= digits[0][0] - c <= 1.25 * typical:
            continue
        if not max(d[3] for d in digits) - .35 * typical <= end <= max(d[3] for d in digits) + .45 * typical:
            continue
        candidates.append(digits)
    if not candidates:
        return []
    return [(int(offset + a), int(top + y), int(offset + c), int(top + end)) for a, y, c, end, _ in candidates[-1]]


def render_book_page(page: pymupdf.Page) -> tuple[np.ndarray, list[tuple[int, int, int, int]]] | None:
    """Require repeated broad text lines in a portrait scan before using the book route."""
    if page.rect.is_empty or page.rect.width >= page.rect.height:
        return None
    scale = min(4.0, 3200 / max(page.rect.width, page.rect.height))
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width)
    boxes = book_line_boxes(gray)
    if len(boxes) < 8 or sum(right - left >= pixmap.width * .5 for left, _, right, _ in boxes) < 6:
        return None
    return gray, boxes


def read_identifier(gray: np.ndarray, box: tuple[int, int, int, int]) -> str | None:
    glyphs = identifier_glyphs(gray, box)
    if len(glyphs) < 2:
        return None
    labels = [book_digits().classify(gray[y:b, x:r]) for x, y, r, b in glyphs]
    if all(labels):
        return "".join(label for label in labels if label is not None)
    return None


def _identifier_box(gray: np.ndarray, box: tuple[int, int, int, int], sx: float, sy: float) -> list[float]:
    glyphs = identifier_glyphs(gray, box)
    if not glyphs:
        return [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]
    return [min(g[0] for g in glyphs) * sx, min(g[1] for g in glyphs) * sy,
            max(g[2] for g in glyphs) * sx, max(g[3] for g in glyphs) * sy]


def _arabic_key(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def _fragment_text(fragments: list[tuple[str, pymupdf.Rect]]) -> str:
    """Keep non-overlapping OCR fragments in Arabic reading order."""
    chosen: list[tuple[str, pymupdf.Rect]] = []
    for text, rect in sorted(fragments, key=lambda x: len(_arabic_key(x[0])), reverse=True):
        if any((rect & other).get_area() >= .5 * min(rect.get_area(), other.get_area()) for _, other in chosen):
            continue
        chosen.append((text, rect))
    return " ".join(text for text, _ in sorted(chosen, key=lambda x: -x[1].x1)).strip()


def _leading_number(text: str, value: str) -> str:
    # The glyph model reads the source numeral to the right of the dash. It is
    # safe to replace a corrupted leading read without dropping the line's prose.
    match = re.match(r"^\s*\d+\s*(?:[-–]\s*)?", text)
    if match and any(c.isdigit() for c in match.group()):
        return value + " - " + text[match.end():].lstrip()
    if not text:
        return value
    return value + " - " + text


def recover_book_lines(
    page: pymupdf.Page,
    fragments: list[tuple[str, pymupdf.Rect]],
    verified: list[dict],
    number: int,
) -> tuple[list[dict], dict] | None:
    """Retain spatially anchored single-engine lines and report their review state."""
    rendered = render_book_page(page)
    if rendered is None:
        return None
    gray, boxes = rendered
    sx, sy = page.rect.width / gray.shape[1], page.rect.height / gray.shape[0]
    units, uncertain, identifiers = [], [], []
    for box in boxes:
        x, y, r, b = box
        rect = pymupdf.Rect(x * sx, y * sy, r * sx, b * sy)
        parts = [(text, bounds) for text, bounds in fragments
                 if rect.y0 <= (bounds.y0 + bounds.y1) / 2 <= rect.y1 and (rect & bounds).get_area() > 0]
        text = _fragment_text(parts)
        confirmed = any(_arabic_key(u["textContent"]) == _arabic_key(text)
                        and (pymupdf.Rect(u["locatorJson"]["bbox"]) & rect).get_area() >= rect.get_area() * .35
                        for u in verified) if text else False
        if (value := read_identifier(gray, box)) is not None:
            old = text
            text = _leading_number(text, value)
            identifiers.append({"value": value, "bbox": _identifier_box(gray, box, sx, sy), "line_bbox": list(rect)})
            if numeric_literal(old) != numeric_literal(text):
                confirmed = False
        if not text:
            continue
        locator = f"page:{number}:book-line:{len(units) + 1}"
        units.append(_unit(locator, locator, text, extraction_method="s3dyeh-ocr-book-line", page=number, bounds=list(rect)))
        if not confirmed:
            uncertain.append(locator)
    if not units:
        return None
    return units, {"source_lines": len(boxes), "recovered_lines": len(units), "identifiers": identifiers,
                   "unverified_locators": uncertain, "method": "arabic-book-lines"}


def reconcile_identifiers(text: str, evidence: dict) -> tuple[str, dict]:
    """Correct only an isolated disagreement bracketed by matching source identifiers."""
    source = [item["value"] for item in evidence.get("identifiers", [])]
    matches = list(_IDENTIFIER.finditer(text))
    observed = [numeric_literal(match["number"]) for match in matches]
    opcodes = SequenceMatcher(a=source, b=observed, autojunk=False).get_opcodes()
    repairs = []
    for index, (tag, a, b, c, d) in enumerate(opcodes):
        if (tag != "replace" or b - a != 1 or d - c != 1 or not 0 < index < len(opcodes) - 1
                or opcodes[index - 1][0] != "equal" or opcodes[index + 1][0] != "equal"):
            continue
        span = matches[c].span("number")
        original = matches[c]["number"]
        value = source[a]
        replacement = value.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")) if not original.isascii() else value
        repairs.append((span, replacement, {"before": observed[c], "after": value,
                                             "bbox": evidence["identifiers"][a]["bbox"]}))
    for (start, end), value, _ in reversed(repairs):
        text = text[:start] + value + text[end:]
    final = Counter(numeric_literal(match["number"]) for match in _IDENTIFIER.finditer(text))
    expected = Counter(source)
    # Some recognizers return the whole page as one paragraph. The printed
    # identifier and dash give us a source-supported paragraph boundary.
    text = _IDENTIFIER.sub(lambda match: "\n\n" + match.group(), text).strip()
    text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text)
    return text, {"source_identifiers": dict(expected), "model_identifiers": dict(Counter(observed)),
                  "missing_identifiers": dict(expected - final), "identifier_repairs": [row[2] for row in repairs]}


@lru_cache(maxsize=8)
def _asset_digest(path: str, size: int, changed: int) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def book_cache_path(runtime: PdfRuntime, image_bytes: bytes, *, prompt: str = _BOOK_PROMPT, max_tokens: int = 4096) -> Path | None:
    """Key the local cache by exact source pixels, model assets and decoding policy."""
    if not runtime.arabic_book_cache_dir:
        return None
    digest = hashlib.sha256(image_bytes)
    if runtime.arabic_book_api_base and runtime.arabic_book_revision:
        digest.update(runtime.arabic_book_revision.encode("utf-8"))
        digest.update((runtime.arabic_book_model_id or "").encode("utf-8"))
    else:
        for path in (runtime.arabic_book_model, runtime.arabic_book_projection):
            if not path:
                return None
            stat = Path(path).stat()
            digest.update(_asset_digest(path, stat.st_size, stat.st_mtime_ns).encode("ascii"))
    digest.update(prompt.encode("utf-8"))
    digest.update(str(max_tokens).encode("ascii"))
    digest.update(b"gguf-book-transcription-v1:temperature=0:context=8192")
    return Path(runtime.arabic_book_cache_dir) / f"{digest.hexdigest()}.json"


def recognize_visual_book(page: pymupdf.Page, runtime: PdfRuntime, evidence: dict) -> tuple[str, dict] | None:
    """Read a source page using a configured, offline multimodal GGUF model."""
    paths = (runtime.arabic_book_executable, runtime.arabic_book_model, runtime.arabic_book_projection)
    local_ready = all(path and Path(path).is_file() for path in paths)
    if not runtime.arabic_book_api_base and not local_ready:
        return None
    executable, model, projection = (str(path) for path in paths)
    scale = math.sqrt((2_400_000 if evidence.get("identifiers") else 1_500_000) / page.rect.get_area())
    max_tokens = 4096 if evidence.get("identifiers") else min(4096, max(256, 128 + 96 * evidence.get("source_lines", 0)))
    started = perf_counter()
    image_bytes = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")
    cached = book_cache_path(runtime, image_bytes, max_tokens=max_tokens)
    text, gpu_layers, cache_hit = "", 0, False
    if cached is not None and cached.is_file():
        try:
            value = json.loads(cached.read_text(encoding="utf-8"))
            if isinstance(value.get("text"), str) and len(value["text"]) >= 80:
                text, gpu_layers, cache_hit = value["text"], value.get("gpu_layers", 0), True
        except (OSError, ValueError):
            pass
    if not cache_hit and runtime.arabic_book_api_base:
        text = _read_book_server(image_bytes, runtime, max_tokens=max_tokens)
    if not text and local_ready:
        text, gpu_layers = _run_book_cli(executable, model, projection, image_bytes, runtime, max_tokens=max_tokens)
    text = re.sub(r"^\s*<think>\s*</think>\s*", "", text).strip()
    if len(text) < 80 or not any("ARABIC" in unicodedata.name(c, "") for c in text if c.isalpha()):
        return None
    if cached is not None and not cache_hit:
        try:
            cached.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=cached.parent, delete=False, mode="w", encoding="utf-8") as stream:
                temporary = Path(stream.name)
                json.dump({"text": text, "gpu_layers": gpu_layers}, stream, ensure_ascii=False)
            try:
                os.replace(temporary, cached)
            finally:
                temporary.unlink(missing_ok=True)
        except OSError:
            pass
    text, checks = reconcile_identifiers(text, evidence)
    metadata = {"model": runtime.arabic_book_model_id or Path(model).name, "method": "local-gguf-arabic-book",
                **checks, "model_text_chars": len(text), "gpu_layers": gpu_layers,
                "cache_hit": cache_hit, "elapsed_seconds": round(perf_counter() - started, 2)}
    return text, metadata


def _run_book_cli(executable: str, model: str, projection: str, image_bytes: bytes,
                  runtime: PdfRuntime, *, prompt: str = _BOOK_PROMPT, max_tokens: int = 4096,
                  minimum_chars: int = 80) -> tuple[str, int]:
    text, gpu_layers = "", 0
    with TemporaryDirectory(prefix="s3dyeh-book-ocr-") as name:
        image = Path(name) / "page.png"
        image.write_bytes(image_bytes)
        command = [executable, "-m", model, "--mmproj", projection, "--image", str(image),
                   "--temp", "0", "-c", "8192", "--image-max-tokens", "4096", "-n", str(max_tokens),
                   "-t", str(runtime.arabic_book_threads), "-tb", str(runtime.arabic_book_threads),
                   "--no-warmup", "-p", prompt]
        attempts = [runtime.arabic_book_gpu_layers] if not runtime.arabic_book_gpu_layers else [runtime.arabic_book_gpu_layers, 0]
        for gpu_layers in attempts:
            options = ["-ngl", str(gpu_layers)]
            if not gpu_layers or not runtime.arabic_book_gpu_vision:
                options.append("--no-mmproj-offload")
            if gpu_layers:
                options.extend(["-ub", "128"])
            try:
                result = subprocess.run(command + options, cwd=Path(executable).parent, capture_output=True,
                                        timeout=runtime.arabic_book_timeout, check=True)
            except (OSError, subprocess.SubprocessError):
                continue
            text = result.stdout.decode("utf-8", errors="replace").strip()
            if len(text) >= minimum_chars:
                break
    return text, gpu_layers


def book_reading_complete(text: str, evidence: dict, audit: dict) -> bool:
    """Require substantial text and no missing visually detected identifiers."""
    return (not audit.get("missing_identifiers") and len(text.split()) >= max(20, 3 * evidence.get("source_lines", 0)))


def visual_book_evidence(page: pymupdf.Page) -> dict | None:
    """Locate source lines and independent identifiers on a book-shaped scan."""
    if page.get_text().strip() or not page.get_image_info():
        return None
    rendered = render_book_page(page)
    if rendered is None:
        return None
    gray, boxes = rendered
    sx, sy = page.rect.width / gray.shape[1], page.rect.height / gray.shape[0]
    identifiers = [{"value": value, "bbox": _identifier_box(gray, box, sx, sy), "line_bbox": [x * sx, y * sy, r * sx, b * sy]}
                   for box in boxes if (value := read_identifier(gray, box)) is not None
                   for x, y, r, b in [box]]
    return {"source_lines": len(boxes), "identifiers": identifiers}


def extract_visual_book(page: pymupdf.Page, runtime: PdfRuntime, evidence: dict) -> dict | None:
    """Route an explicitly configured reader to a supported image-only book page."""
    reading = recognize_visual_book(page, runtime, evidence)
    if reading is None:
        return None
    text, audit = reading
    number = page.number + 1
    locator = f"page:{number}:arabic-book-model"
    unit = _unit(locator, locator, text, extraction_method="s3dyeh-ocr-book-model", page=number,
                 bounds=list(page.rect * page.derotation_matrix))
    complete = book_reading_complete(text, evidence, audit)
    return {"ok": True, "units": [unit], "coverage": {"pages": [{"page": number, "status": "ocr_extracted" if complete else "needs_ocr"}]},
            "pageProcessing": [{"page": number, "route": "scan", "ocr_language": "ara", "issues": [] if complete else ["book_model_review"],
                                "ocr_calls": {"arabic_book_model": 1}, "arabic_book_ocr": {
                                    **evidence, **audit, "unverified_locators": [] if complete else [locator]}}]}
