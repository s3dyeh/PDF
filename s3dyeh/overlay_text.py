"""Review sparse OCR overlay pages whose main text is drawn into artwork."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pymupdf

from . import usage
from .pdf import Block, Page
from .vllm import VLLM, object_schema

# Extraction tolerances and evidence requirements.
_MIN_OVERLAY_WORDS = 20
_MAX_OVERLAY_RENDER_SCALE = 3.0
_MAX_OVERLAY_RENDER_EDGE_PIXELS = 3000


_TEXT = {"type": "string"}
_SCHEMA = object_schema(
    kind={"type": "string", "enum": ["cover", "contact", "other"]},
    lines={"type": "array", "items": _TEXT},
    uncertain={"type": "array", "items": _TEXT},
)
_CHECK = object_schema(complete={"type": "boolean"}, discrepancies={"type": "array", "items": _TEXT})


def needs_overlay_review(page: Page, native: pymupdf.Page) -> bool:
    return (
        page.processing.get("route") == "overlay"
        and page.status == "ocr_extracted"
        and not page.tables
        and not any(b.role in {"chart", "map"} for b in page.images)
        and len(native.get_text().split()) < _MIN_OVERLAY_WORDS
    )


def review_overlay(native: pymupdf.Page, page: Page, reader: VLLM) -> tuple[Page, dict]:
    """Release cover/contact text only after a separate whole-page check."""
    n = page.page_idx + 1
    zoom = min(_MAX_OVERLAY_RENDER_SCALE, _MAX_OVERLAY_RENDER_EDGE_PIXELS / max(native.rect.width, native.rect.height))
    png = native.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False).tobytes("png")
    record = dict(
        locator=f"page:{n}:overlay-text-review",
        task="text",
        page=n,
        scope="page",
        model=reader.model,
        image_sha256=hashlib.sha256(png).hexdigest(),
        requires_review=True,
        status="incomplete",
    )
    try:
        feedback = ""
        for attempt in range(2):
            found = usage.model_request(
                "overlay_text",
                n,
                lambda: reader.request(
                    "overlay_text",
                    "Read the entire page. If it is a publication cover or contact page, transcribe every "
                    "meaningful foreground text line in its original language, including title, organization, date, edition, "
                    "contact information and logo wording. Ignore decorative background sample charts, noise, and icon shapes. "
                    "If this page contains substantive document data classify as other. Do not invent translations or digits. "
                    + feedback,
                    _SCHEMA,
                    png,
                    max_tokens=3000,
                ),
            )
            record["reading"] = found
            if found["kind"] not in {"cover", "contact"} or found["uncertain"] or not found["lines"]:
                record["reason"] = "overlay_read_incomplete"
                return page, record
            check = usage.model_request(
                "overlay_text",
                n,
                lambda: reader.request(
                    "overlay_text_check",
                    "Check every proposed line against the ENTIRE visible page, including all "
                    "foreground text in both languages. Verify spelling, numbers and meaningful omissions. For a "
                    "publication cover ignore background sample charts and decorative icon shapes. Confirm complete "
                    "only if every line is accurately transcribed and no foreground text is missing. Ignore whitespace differences that do not change words or numbers. Proposed lines: "
                    + json.dumps(found["lines"], ensure_ascii=False),
                    _CHECK,
                    png,
                    max_tokens=2000,
                ),
            )
            record["confirmation"] = check
            if check["complete"] and not check["discrepancies"]:
                break
            record.setdefault("previous_attempts", []).append(dict(reading=found, confirmation=check))
            feedback = "Previous transcription discrepancies to correct: " + json.dumps(
                check["discrepancies"], ensure_ascii=False
            )
        else:
            record["reason"] = "overlay_confirmation_failed"
            return page, record
    except (KeyError, TypeError, OSError, RuntimeError, ValueError):
        record["reason"] = "overlay_request_failed"
        return page, record
    lines = [line.strip() for line in found["lines"] if isinstance(line, str) and line.strip()]
    if not lines:
        return page, record
    text = "\n".join(dict.fromkeys(lines))
    record.update(status="verified", requires_review=False, original_blocks=[b.to_dict() for b in page.blocks])
    block = Block(n, f"page:{n}:verified-overlay-text", tuple(native.rect), text)
    # Keep the original artwork available to visual exports, and its transcription once.
    images = [replace(b, text="", role="page_preview") for b in page.images]
    processing = {**page.processing, "overlay_review": "verified"}
    processing.pop("visual_auto_reason", None)
    if processing.get("visual_page_review"):
        processing["visual_page_review"] = {"required": False, "status": "verified", "reason": "confirmed_overlay_text"}
    return replace(
        page, blocks=[block, *page.qr_codes, *images], text=text, processing=processing
    ), record
