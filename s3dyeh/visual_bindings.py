"""Blindly re-read unverified visual bindings without showing the proposed numbers."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from decimal import Decimal
from typing import Any

import pymupdf

from . import usage
from .statistical_checks import literal_number
from .statistical_panels import marks
from .vllm import VLLM

# Extraction tolerances and evidence requirements.
_TWO_COLUMN_VISUAL_PANEL_HEADERS = 2
_MAX_VISUAL_BINDING_VALUES = 250
_MAX_VISUAL_BINDING_RENDER_SCALE = 3.2
_VISUAL_BINDING_RENDER_EDGE_PIXELS = 3400


Record = dict[str, Any]
_AXIS = re.compile(r"^(?:العام|الفترة|السنة|السنه|الشهر|الربع|الترتيب|year|period|rank|month|quarter)$", re.I)


def _value(text: str) -> Decimal | None:
    return literal_number(text.strip().replace("،", ",").lstrip("%٪").replace("٪", "%"))


def _questions(panel: Record) -> tuple[Record, list[str]]:
    masked = []
    expected = []
    # KPI descriptions sometimes quote the value again ("an increase of 12%").
    # Mask those copies without creating extra answer slots or hiding axis years.
    measures = {
        _value(v)
        for row in panel["rows"]
        for h, v in zip(panel["headers"], row, strict=True)
        if _value(v) is not None and not _AXIS.fullmatch(h.strip())
    }

    def redact(match: re.Match[str]) -> str:
        token = match[0]
        if re.fullmatch(r"(?:19|20)\d{2}", token):
            return token
        return "…" if _value(token) in measures else token

    def hide_copies(text: str) -> str:
        return re.sub(r"(?<!\d)[+-]?\d+(?:[,،]\d{3})*(?:\.\d+)?[%٪]?(?!\d)", redact, text)

    for row in panel["rows"]:
        data = []
        for h, v in zip(panel["headers"], row, strict=True):
            if _value(v) is not None and not _AXIS.fullmatch(h.strip()):
                expected.append(v)
                data.append(f"[{len(expected)}]")
            else:
                data.append(v if _AXIS.fullmatch(h.strip()) else hide_copies(v))
        masked.append(data)
    return {
        **panel,
        "title": hide_copies(panel["title"]),
        "rows": masked,
        "notes": [note for note in panel.get("notes", []) if not re.search(r"\d", note)],
    }, expected


def _same_value(a: str, b: str) -> bool:
    return _value(a) is not None and _value(a) == _value(b) and bool(re.search("[%٪]", a)) == bool(re.search("[%٪]", b))


def verify_bindings(native: pymupdf.Page, reader: VLLM, panels: list[Record], pending: list[int]) -> Record:
    """Use the full image, hidden numeric cells and independently extracted PDF literals."""
    source = list(marks(native))
    prompts = {}
    expected = {}
    for i in pending:
        p = panels[i]
        masked, values = _questions(p)
        if not values or len(values) > _MAX_VISUAL_BINDING_VALUES:
            continue
        x0, y0, x1, y1 = p["bbox"]
        printed = Counter(
            a.number
            for a in source
            if a.number is not None
            and x0 - 20 <= a.x * 1000 / native.rect.width <= x1 + 20
            and y0 - 20 <= a.y * 1000 / native.rect.height <= y1 + 20
        )
        if not Counter(map(_value, values)) <= printed:
            continue
        key = f"panel_{i}"
        prompts[key] = masked
        expected[key] = values
    if not prompts:
        return {}
    zoom = min(_MAX_VISUAL_BINDING_RENDER_SCALE, _VISUAL_BINDING_RENDER_EDGE_PIXELS / max(native.rect.width, native.rect.height))
    image = native.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False).tobytes("png")
    result: Record = {
        "method": "masked_cells_with_native_literals",
        "scope": "page",
        "image_sha256": hashlib.sha256(image).hexdigest(),
        "confirmed_panels": [],
        "requested": list(prompts),
    }
    try:
        repeat = usage.model_request("page", native.number + 1, lambda: reader.read_bindings(image, prompts))
    except (OSError, RuntimeError, ValueError) as exc:
        return {**result, "error": type(exc).__name__}
    result["readings"] = repeat
    for key, values in expected.items():
        check = repeat.get(key)
        if not isinstance(check, dict) or check.get("uncertain") != [] or check.get("labels_match") is not True:
            continue
        read = check.get("values")
        index = int(key.split("_")[1])
        panel = panels[index]
        if not isinstance(read, list) or len(read) != len(values):
            continue

        def matches(a: str, b: str, header: str) -> bool:
            if not isinstance(b, str) or _value(a) is None or _value(a) != _value(b):
                return False
            if _same_value(a, b):
                return True
            # '%' can be printed once on the column rather than repeated.
            return bool(
                re.search(r"%|٪|percent|نسبة", header, re.I)
                or len(panel["headers"]) == _TWO_COLUMN_VISUAL_PANEL_HEADERS
                and re.search(r"\brate\b|نسبة", panel["title"], re.I)
            )

        columns = [
            h
            for r in panel["rows"]
            for h, v in zip(panel["headers"], r, strict=True)
            if _value(v) is not None and not _AXIS.fullmatch(h.strip())
        ]
        if all(matches(a, b, h) for a, b, h in zip(values, read, columns, strict=True)):
            result["confirmed_panels"].append(index)
    return result
