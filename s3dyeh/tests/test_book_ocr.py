from __future__ import annotations

import numpy as np
import pymupdf
import pytest

from s3dyeh import ParseResult, book_ocr
from s3dyeh.pdf import Block, Page
from s3dyeh.runtime import PdfRuntime


def test_book_ocr_retains_unverified_prose_and_source_number(monkeypatch: pytest.MonkeyPatch) -> None:
    gray = np.full((200, 100), 255, dtype=np.uint8)
    boxes = [(10, 20, 90, 40), (10, 60, 90, 80)]
    monkeypatch.setattr(book_ocr, "render_book_page", lambda _: (gray, boxes))
    monkeypatch.setattr(book_ocr, "read_identifier", lambda _, box: "75" if box == boxes[0] else None)
    fragments = [("٧٦ - عن ابن عباس", pymupdf.Rect(10, 20, 90, 40)),
                 ("وهذا لفظ مسلم", pymupdf.Rect(10, 60, 90, 80))]
    with pymupdf.open() as document:
        page = document.new_page(width=100, height=200)
        recovered = book_ocr.recover_book_lines(page, fragments, [], 1)
    assert recovered is not None
    units, audit = recovered
    assert [unit["textContent"] for unit in units] == ["75 - عن ابن عباس", "وهذا لفظ مسلم"]
    assert audit["identifiers"][0]["value"] == "75"
    assert audit["unverified_locators"] == [unit["locator"] for unit in units]


def test_book_review_text_is_available_for_audit_but_withheld_from_retrieval() -> None:
    locator = "page:1:arabic-book-model"
    text = "عن ابن عباس رضي الله عنه"
    block = Block(1, locator, (10, 10, 100, 40), text)
    page = Page(0, text, "needs_ocr", [block], 100, 100,
                processing={"arabic_book_ocr": {"unverified_locators": [locator]}})
    evidence = ParseResult([page]).pre_ingest(languages=("ar",))
    assert evidence.passages[0]["requires_review"]
    assert list(evidence.retrieval_passages()) == []


def test_book_model_identifier_repair_uses_matching_source_neighbors() -> None:
    evidence = {"identifiers": [{"value": value, "bbox": [1, 2, 3, 4]} for value in ("75", "76", "77")]}
    text, checks = book_ocr.reconcile_identifiers("٧٥ - الأول ٧٩ - الثاني ٧٧ - الثالث", evidence)
    assert "٧٦ - الثاني" in text
    assert checks["missing_identifiers"] == {}
    assert checks["identifier_repairs"] == [{"before": "79", "after": "76", "bbox": [1, 2, 3, 4]}]
    text, checks = book_ocr.reconcile_identifiers("٧٩ - الأول ٧٦ - الثاني ٧٧ - الثالث", evidence)
    assert "٧٩ - الأول" in text
    assert checks["missing_identifiers"] == {"75": 1}


def test_book_server_uses_exact_configured_large_model(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def response(url: str, timeout: int, payload: dict | None = None) -> dict:
        calls.append((url, timeout, payload))
        if url.endswith("/health"):
            return {"status": "ok"}
        if url.endswith("/models"):
            return {"data": [{"id": "nuqta-arabic-ocr-4b"}]}
        return {"choices": [{"finish_reason": "stop", "message": {"content": "النص العربي المشكول"}}]}

    monkeypatch.setattr(book_ocr, "_json_request", response)
    runtime = PdfRuntime(arabic_book_api_base="http://nuqta-ocr:8080/v1", arabic_book_model_id="nuqta-arabic-ocr-4b",
                         arabic_book_revision="pinned", arabic_book_timeout=900)
    assert runtime.arabic_book_enabled and book_ocr.check_book_server(runtime)
    assert book_ocr._read_book_server(b"image", runtime) == "النص العربي المشكول"
    url, timeout, payload = calls[-1]
    assert url.endswith("/chat/completions") and timeout == 900
    assert payload["model"] == "nuqta-arabic-ocr-4b" and payload["temperature"] == 0
    assert payload["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_book_ocr_complete_pages_are_retrievable_with_ocr_confidence() -> None:
    locator = "page:1:arabic-book-model"
    text = "عن ابن عباس رضي الله عنه"
    block = Block(1, locator, (10, 10, 100, 40), text)
    page = Page(0, text, "ocr_extracted", [block], 100, 100,
                processing={"arabic_book_ocr": {"unverified_locators": [], "source_identifiers": {"1": 1}}})
    evidence = ParseResult([page]).pre_ingest(languages=("ar",))
    assert len(list(evidence.retrieval_passages())) == 1
    assert evidence.passages[0]["confidence"] == .75
