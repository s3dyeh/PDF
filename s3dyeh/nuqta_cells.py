"""Read isolated source table cells using the configured Nuqta OCR model."""

from __future__ import annotations

import io
import json
import os
import re
import unicodedata
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from .book_ocr import _read_book_server, _run_book_cli, book_cache_path, check_book_server
from .digits import normalize_digits, numeric_literal, printed_numeric_ink
from .runtime import PdfRuntime
from .statistical_checks import literal_number

_NUMBER_PROMPT = ("Transcribe only the printed number in this isolated table cell. Preserve every digit, sign, "
                  "decimal mark, percent sign and year range exactly as printed. Output the value only. "
                  "If unreadable, return an empty string.")
_TEXT_PROMPT = ("Transcribe only the text printed in this isolated table cell, in its correct reading order. "
                "Preserve the Arabic and English text, digits and visible diacritics. Output only the printed text. "
                "If unreadable, return an empty string.")
_PERIOD = re.compile(r"\d{2,4}\s*[-–/]\s*\d{2,4}")


def _number_key(value: str) -> str | None:
    normalized = numeric_literal(printed_numeric_ink(normalize_digits(value.strip())))
    if literal_number(normalized) is not None:
        return normalized.replace(",", "").replace(" ", "")
    if _PERIOD.fullmatch(normalized):
        return "".join(normalized.split())
    return None


def _text_key(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())


def _cell_image(crop: np.ndarray, bounds: tuple[int, int, int, int], padding: int) -> bytes:
    left, top, right, bottom = bounds
    array = crop[top:bottom, left:right]
    image = Image.fromarray(array).convert("RGB")
    factor = min(3.0, max(1.0, 64 / image.height), 1600 / max(image.size))
    if factor != 1.0:
        image = image.resize(tuple(max(1, round(length * factor)) for length in image.size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (image.width + 2 * padding, image.height + 2 * padding), "white")
    canvas.paste(image, (padding, padding))
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue()


class NuqtaCellReader:
    """Use Nuqta for uncertain cell text while preserving the local grid geometry."""

    def __init__(self, runtime: PdfRuntime) -> None:
        self.runtime = runtime
        self.available = runtime.nuqta_table_cells_enabled
        self.calls = 0
        self.repairs = 0

    def _read(self, image: bytes, prompt: str, limit: int) -> str:
        try:
            cache = book_cache_path(self.runtime, image, prompt=prompt, max_tokens=limit)
        except OSError:
            cache = None
        if cache is not None:
            try:
                cached = json.loads(cache.read_text(encoding="utf-8"))
                if isinstance(cached.get("text"), str):
                    return cached["text"]
            except (OSError, ValueError, TypeError, AttributeError):
                pass
        if not self.available:
            return ""
        self.calls += 1
        if self.runtime.arabic_book_api_base:
            text = _read_book_server(image, self.runtime, prompt=prompt, max_tokens=limit)
            if not text and not check_book_server(self.runtime):
                self.available = False
        else:
            paths = (self.runtime.arabic_book_executable, self.runtime.arabic_book_model,
                     self.runtime.arabic_book_projection)
            if not all(path and Path(path).is_file() for path in paths):
                self.available = False
                return ""
            executable, model, projection = (str(path) for path in paths)
            text, _ = _run_book_cli(executable, model, projection, image, self.runtime,
                                    prompt=prompt, max_tokens=limit, minimum_chars=1)
        text = re.sub(r"^\s*<think>\s*</think>\s*", "", text).strip()
        if cache is not None and text:
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=cache.parent, delete=False, mode="w", encoding="utf-8") as stream:
                    temporary = Path(stream.name)
                    json.dump({"text": text}, stream, ensure_ascii=False)
                try:
                    os.replace(temporary, cache)
                finally:
                    temporary.unlink(missing_ok=True)
            except OSError:
                pass
        return text

    def read(self, crop: np.ndarray, *, numeric: bool, candidates: list[str] | None = None,
             alternate: np.ndarray | None = None, require_candidate: bool = False) -> tuple[str, str] | None:
        """Require agreement with a local reading or two separately rendered cell crops."""
        if not self.available or not crop.size:
            return None
        gray = crop if crop.ndim == 2 else crop.mean(axis=2)
        ys, xs = np.where(gray < 185)
        if len(xs) < 4:
            return None
        margin = max(2, round((ys.max() - ys.min() + 1) * .12))
        bounds = (max(0, int(xs.min()) - margin), max(0, int(ys.min()) - margin),
                  min(gray.shape[1], int(xs.max()) + 1 + margin), min(gray.shape[0], int(ys.max()) + 1 + margin))
        prompt, limit = (_NUMBER_PROMPT, 64) if numeric else (_TEXT_PROMPT, 256)
        key = _number_key if numeric else _text_key
        first = self._read(_cell_image(crop, bounds, 8), prompt, limit)
        value = key(first)
        if not value:
            return None
        text = numeric_literal(printed_numeric_ink(normalize_digits(first))) if numeric else first
        if any(key(candidate) == value for candidate in candidates or []):
            self.repairs += 1
            return text, "nuqta_cell_candidate"
        if require_candidate:
            return None
        second_crop = alternate if alternate is not None and alternate.shape[:2] == crop.shape[:2] else crop
        second = self._read(_cell_image(second_crop, bounds, 16), prompt, limit)
        if key(second) != value:
            return None
        self.repairs += 1
        return text, "nuqta_cell_consensus"
