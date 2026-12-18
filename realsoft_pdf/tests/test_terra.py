import base64
import json
from pathlib import Path
from unittest.mock import Mock

import pymupdf
import pytest

from realsoft_pdf import Block, Page, ParseResult, TerraReader, engine, parse
from realsoft_pdf.layout import Region
from realsoft_pdf.page_review import review_exclusions

httpx = pytest.importorskip("httpx")


def _response(rows: dict, *, status: str = "completed") -> httpx.Response:
    return httpx.Response(
        200,
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
        json={"status": status, "output": [{"type": "reasoning"}, {"content": [{"type": "output_text", "text": json.dumps(rows)}]}],
              "usage": {"input_tokens": 301, "output_tokens": 35}},
    )


def test_extracted_infographic_triggers_whole_page_reader_with_no_detected_tables(monkeypatch):
    from realsoft_pdf import routing
    from realsoft_pdf.positioned_visual import PositionedVisual
    from realsoft_pdf.visual_pages import visual_review_reason

    with pymupdf.open() as pdf:
        native = pdf.new_page(width=400, height=500)
        for i in range(27):
            native.draw_rect((10, 15 + i * 3, 25, 17 + i * 3), color=(0, 0, 1))
        for x, y, label in [(60, 100, "Network stations"), (60, 150, "First"), (60, 210, "Second"),
                             (240, 150, "100"), (240, 210, "200"), (60, 270, "Third"),
                             (240, 270, "300"), (60, 320, "Printed values")]:
            native.insert_text((x, y), label, fontsize=14)
        page = Page(0, "Network stations", "extracted", [Block(1, "title", (45, 80, 200, 105), "Network stations")],
                    400, 500, processing={"route": "native", "tier": "basic", "tier_path": ["flash", "basic"], "tier_reasons": []})
        reason = visual_review_reason(native, page, PositionedVisual(native))
        assert reason and reason["required"]
        page.processing["visual_page_review"] = reason
        doc = ParseResult([page], 1, "auto", "auto", document_id="a" * 64)
        assert not doc.pre_ingest().visual_targets()
        reader = TerraReader(api_key="test", page_context=True)
        response = {"headings": ["Network stations"], "text": [], "uncertain": [], "panels": [
            {"kind": "chart", "title": "Network stations", "bbox": [40, 230, 900, 620],
             "headers": ["Category", "Value"], "rows": [["First", "100"], ["Second", "200"], ["Third", "300"]], "notes": []}]}
        call = Mock(return_value=response)
        monkeypatch.setattr(reader, "review_visual_page", call)
        result = routing.review_pages(doc, pdf, None, {}, lambda: reader, fallback=True, available=True,
                                      review_only=True, page_context=True, on_progress=None)
        assert call.call_count == 1
        image = pymupdf.Pixmap(call.call_args.args[0])
        assert abs(image.width / image.height - native.rect.width / native.rect.height) < 0.01
        assert result.pages[0].processing["tier"] == "standard"
        assert result.pages[0].processing["visual_page_review"]["status"] == "verified"
        assert result.tables[0].cells[-1] == ["Third", "300"] and not result.tables[0].requires_review
        assert {r["task"] for r in result.vision_reviews} == {"visual_page", "chart"}


@pytest.mark.parametrize("tier", ["auto", "basic", "standard", "advanced"])
def test_terra_reviews_selected_crops_without_releasing_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tier: str,
) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.draw_rect((30, 40, 160, 130), fill=(0, 0, 0))
        page.draw_rect((30, 200, 160, 360), fill=(0, 0, 0))
        source = pdf.tobytes()
    for name in ("layout.onnx", "layout.yml"):
        (tmp_path / name).touch()
    config = tmp_path / "config.json"
    config.write_text('{"version":1,"local":{"modelDirectory":"."},"terra":{"enabled":true}}', "utf8")
    model = Mock()
    model.regions.return_value = model.detailed.return_value = [
        Region("table", pymupdf.Rect(30, 40, 160, 130), .99),
        Region("chart", pymupdf.Rect(30, 200, 160, 360), .99),
    ]
    monkeypatch.setattr(engine, "Layout", lambda _: model)
    monkeypatch.setattr(engine, "extract_with_recovery", lambda *_a, **_kw: {
        "ok": True, "units": [], "coverage": {"pages": [{"page": 1, "status": "needs_ocr"}]},
    })
    monkeypatch.setenv("OPENAI_API_KEY", "mock-test-key")
    post = Mock(return_value=_response({"rows": [["السنة", "القيمة"], ["2025", "1,234.00"]], "uncertain": []}))
    monkeypatch.setattr(httpx, "post", post)

    doc = parse(source, config=config, tier=tier)
    assert post.call_count == 2
    assert not doc.tables[0].cells and not doc.charts[0].visual_rows
    assert not doc.pre_ingest().table_facts
    assert {entry["task"] for entry in doc.vision_reviews} == {"table", "chart"}
    assert all(entry["model"] == "gpt-6.1-terra" and entry["requires_review"] for entry in doc.vision_reviews)
    assert doc.usage["vlm"]["input_tokens"] == 602
    assert doc.usage["vlm"]["output_tokens"] == 70
    expected_images = {doc.tables[0].preview, doc.charts[0].data}
    for call in post.call_args_list:
        request = call.kwargs["json"]
        assert call.args == ("https://api.openai.com/v1/responses",)
        assert not call.kwargs["follow_redirects"]
        assert request["model"] == "gpt-6.1-terra" and request["store"] is False
        assert request["text"]["format"]["strict"] is True
        image = request["input"][0]["content"][1]["image_url"]
        assert base64.b64decode(image.split(",")[1]) in expected_images

    post.reset_mock()
    config.write_text('{"version":1,"local":{"modelDirectory":"."}}', "utf8")
    assert not parse(source, config=config, tier="basic").vision_reviews
    post.assert_not_called()


def test_terra_rejects_incomplete_or_uncertain_transcriptions(monkeypatch: pytest.MonkeyPatch) -> None:
    post = Mock(side_effect=[
        _response({"rows": [], "uncertain": []}, status="incomplete"),
        _response({"rows": [["Year", "Count"], ["2025", "8"]], "uncertain": ["count"]}),
        _response({"rows": [["Year", "Count"], ["2025"]], "uncertain": []}),
        _response({"latex": r"x^{2}", "uncertain": []}),
    ])
    monkeypatch.setattr(httpx, "post", post)
    reader = TerraReader(api_key="mock-test-key")
    image = b"\x89PNG\r\n\x1a\n"
    with pytest.raises(ValueError, match="incomplete"):
        reader.recognize(image, "chart")
    assert reader.recognize(image, "table") == []
    assert reader.recognize(image, "chart") == []
    assert reader.recognize(image, "formula") == r"x^{2}"


def test_whole_page_terra_sends_one_full_page_for_multiple_unresolved_regions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=440, height=640)
        page.draw_rect((20, 40, 200, 160), fill=(0, 0, 0))
        page.draw_rect((40, 200, 265, 410), fill=(0, 0, 0))
        pixels = page.get_pixmap(matrix=pymupdf.Matrix(2.4, 2.4), colorspace=pymupdf.csRGB, alpha=False).tobytes("png")
        source = pdf.tobytes()
    for name in ("layout.onnx", "layout.yml"):
        (tmp_path / name).touch()
    config = tmp_path / "config.json"
    config.write_text('{"version":1,"local":{"modelDirectory":"."}}', "utf8")
    model = Mock()
    model.regions.return_value = [
        Region("table", pymupdf.Rect(20, 40, 200, 160), .99),
        Region("chart", pymupdf.Rect(40, 200, 265, 410), .99),
    ]
    monkeypatch.setattr(engine, "Layout", lambda _: model)
    monkeypatch.setattr(engine, "extract_with_recovery", lambda *_a, **_kw: {
        "ok": True, "units": [], "coverage": {"pages": [{"page": 1, "status": "needs_ocr"}]},
    })
    key = Mock(return_value="test-key")
    reader = TerraReader(api_key=key, page_context=True)
    key.assert_not_called()
    post = Mock(return_value=_response({
        "r1": {"status": "complete", "rows": [["Year", "Value"], ["2024", "10"]], "uncertain": []},
        "r2": {"status": "partial", "rows": [["Year", "Series"], ["2025", "123"]], "uncertain": ["unit"]},
        "r3": {"status": "not_data", "segments": [], "uncertain": []},
    }))
    monkeypatch.setattr(httpx, "post", post)

    doc = parse(source, config=config, vision=reader)
    post.assert_called_once()
    key.assert_called_once()
    content = post.call_args.kwargs["json"]["input"][0]["content"]
    assert base64.b64decode(content[1]["image_url"].split(",")[1]) == pixels
    assert '"role": "table"' in content[0]["text"] and '"role": "chart"' in content[0]["text"]
    assert doc.usage["vlm"]["tasks"] == {"page": 1}
    assert [review["status"] for review in doc.vision_reviews] == ["candidate", "partial", "skipped"]
    assert all(review["scope"] == "page" and review["requires_review"] for review in doc.vision_reviews)
    assert not doc.pre_ingest().table_facts


def test_unread_prose_gets_one_whole_page_review_without_releasing_model_text(monkeypatch: pytest.MonkeyPatch) -> None:
    from realsoft_pdf import routing

    with pymupdf.open() as pdf:
        native = pdf.new_page(width=400, height=500)
        native.insert_text((40, 40), "Existing heading")
        pixels = native.get_pixmap(matrix=pymupdf.Matrix(2.4, 2.4), colorspace=pymupdf.csRGB, alpha=False).tobytes("png")
        native = pdf.new_page(width=400, height=500)
        block = Block(1, "heading", (40, 20, 200, 50), "Existing heading")
        numeric = Block(1, "numeric", (40, 160, 200, 190), "النسبة 1234")
        page = Page(0, block.text + "\n\n" + numeric.text, "needs_ocr", [block, numeric], 400, 500,
                    processing={"tier": "basic", "tier_path": ["flash", "basic"], "tier_reasons": ["ocr_required"]})
        clean = Page(1, "Clean", "ocr_extracted", [], 400, 500, processing={"tier": "basic"})
        result = ParseResult([page, clean], 2, "auto")
        post = Mock(return_value=_response({"r1": {"status": "complete", "uncertain": [], "segments": [
            {"text": "Existing heading", "bbox": [100, 40, 500, 100]},
            {"text": "نص إضافي", "bbox": [100, 200, 800, 300]},
            {"text": "النسبة 12.34", "bbox": [100, 320, 500, 380]},
        ]}}))
        monkeypatch.setattr(httpx, "post", post)
        reviewed = routing.review_pages(result, pdf, None, {}, lambda: TerraReader(api_key="test", page_context=True),
                                        fallback=True, available=True, review_only=True, page_context=True, on_progress=None)
    post.assert_called_once()
    content = post.call_args.kwargs["json"]["input"][0]["content"]
    assert base64.b64decode(content[1]["image_url"].split(",")[1]) == pixels
    assert '"role": "text"' in content[0]["text"] and "Existing heading" in content[0]["text"]
    assert reviewed.pages[0].text == page.text and reviewed.pages[0].status == "needs_ocr"
    assert len(reviewed.vision_reviews) == 1
    review = reviewed.vision_reviews[0]
    assert review["status"] == "candidate" and review["page"] == 1
    assert [s["text"] for s in review["segments"]] == ["نص إضافي", "النسبة 12.34"]
    assert review["segments"][0]["relationship"] == "new_text"
    assert review["segments"][1]["relationship"] == "alternative_reading"
    assert review["segments"][1]["local_locators"] == ["numeric"]
    evidence = reviewed.pre_ingest()
    assert evidence.text_reviews == [review]
    assert evidence.retrieval_dict().get("text_reviews") is None
    assert all("نص إضافي" not in p["text"] for p in evidence.retrieval_passages())


def test_partial_text_retry_retains_previous_reading_and_uses_entire_rotated_page(monkeypatch: pytest.MonkeyPatch) -> None:
    from realsoft_pdf.page_review import _retry_rotation, retry_text_page

    prior = {"locator": "page:1:text-review", "task": "text", "page": 1, "status": "partial", "uncertain": ["small label"],
             "segments": [{"text": "First reading", "bbox": [20, 20, 80, 40], "relationship": "new_text"}]}
    with pymupdf.open() as pdf:
        native = pdf.new_page(width=400, height=500)
        native.insert_text((40, 40), "First reading")
        expected = native.get_pixmap(matrix=pymupdf.Matrix(5, 5).prerotate(270), colorspace=pymupdf.csRGB, alpha=False).tobytes("png")
        page = Page(0, "", "needs_ocr", [], 400, 500)
        post = Mock(return_value=_response({"r1": {"status": "complete", "uncertain": [], "segments": [
            {"text": "Second reading", "bbox": [400, 500, 500, 750]},
        ]}}))
        monkeypatch.setattr(httpx, "post", post)
        result = retry_text_page(native, page, prior, TerraReader(api_key="test", page_context=True), rotation=270)
    post.assert_called_once()
    content = post.call_args.kwargs["json"]["input"][0]["content"]
    assert base64.b64decode(content[1]["image_url"].split(",")[1]) == expected
    assert "small label" in content[0]["text"]
    assert result["status"] == "candidate" and result["uncertain"] == []
    assert [s["text"] for s in result["segments"]] == ["First reading", "Second reading"]
    assert result["segments"][1]["bbox"] == (100.0, 200.0, 200.0, 250.0)
    with pymupdf.open() as pdf, pymupdf.open() as source:
        raster = source.new_page(width=400, height=300).get_pixmap()
        sideways = pdf.new_page(width=300, height=400)
        sideways.insert_image(sideways.rect, pixmap=raster, rotate=270)
        assert _retry_rotation(sideways) == 270


def test_page_triage_excludes_report_artwork_and_subsumed_chart_fragments() -> None:
    title = Block(1, "title", (20, 30, 200, 80), "Consumer Prices Report June 2025\nEdition July 2025", role="doc_title")
    cover = Page(0, title.text, "extracted", [title], 440, 640)
    artwork = {"locator": "art", "role": "chart", "bbox": (0, 200, 440, 640), "chart_data": {}}
    assert review_exclusions(cover, [artwork], [artwork], []) == {"art": ("report_cover", None)}

    body = Page(12, "", "extracted", [], 440, 640)
    fragment = {"locator": "fragment", "role": "chart", "bbox": (320, 320, 380, 490), "chart_data": {}}
    chart = {"locator": "chart", "role": "chart", "bbox": (40, 315, 390, 520), "chart_data": {}}
    heading = {"locator": "divider", "role": "table", "bbox": (0, 10, 440, 50), "cells": [["Safety on the roads", "04"]]}
    assert review_exclusions(body, [chart, fragment, heading], [chart, fragment], [heading]) == {
        "fragment": ("contained_chart_fragment", "chart"), "divider": ("section_heading", None),
    }
