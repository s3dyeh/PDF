"""Auto should ask a page reader about artwork even after a successful native pass."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pymupdf
import pytest

from realsoft_pdf import Page, ParseResult, TerraReader, engine, parse, routing
from realsoft_pdf.visual_pages import apply_visual_page

EMPTY = {"headings": [], "text": [], "panels": [], "uncertain": []}


def _configured(tmp_path: Path, settings: dict) -> Path:
    config = tmp_path / "pdf.json"
    config.write_text(json.dumps({"version": 1, "terra": settings}), "utf8")
    return config


def _vector_pdf() -> bytes:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=420, height=350)
        page.insert_text((30, 45), "Weekly readings")
        page.draw_circle((180, 150), 60, fill=(0.2, 0.8, 0.4))
        page.insert_text((155, 150), "321")
        page.insert_text((260, 155), "812")
        page = pdf.new_page()
        page.insert_text((50, 50), "A plain paragraph on a separate page.")
        return pdf.tobytes()


def test_configured_auto_discovers_artwork_with_no_ocr_or_prior_alert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    review = Mock(return_value=EMPTY)
    monkeypatch.setattr(TerraReader, "review_visual_page", review)
    source = _vector_pdf()
    for settings in ({"enabled": False, "pageContext": True}, {"enabled": True}):
        doc = parse(source, config=_configured(tmp_path, settings))
        assert not doc.usage["vlm"]["calls"]
    review.assert_not_called()
    config = _configured(tmp_path, {"enabled": True, "pageContext": True})
    doc = parse(source, config=config)
    review.assert_called_once()
    assert doc.usage["vlm"]["pages"] == [1]
    assert doc.usage["llm"]["calls"] == 0
    assert doc.usage["ocr"]["pages"] == []
    assert doc.pages[0].processing["visual_auto_reason"] == "vector_artwork"
    assert doc.pages[0].processing["tier"] == "standard"
    assert "321" in doc.markdown() and "plain paragraph" in doc.markdown()
    assert doc.vision_reviews[0]["reason"] == "no_statistical_panel"
    assert not doc.vision_reviews[0]["requires_review"]
    review.reset_mock()
    assert parse(source, config=config, page_range="2").usage["vlm"]["calls"] == 0
    assert parse(source, config=config, image_analysis=False).usage["vlm"]["calls"] == 0
    assert parse(source, config=config, tier="flash").usage["vlm"]["calls"] == 0
    review.assert_not_called()
    monkeypatch.delenv("OPENAI_API_KEY")
    blocked = parse(source, config=config)
    assert blocked.usage["details"][0]["blocked_reason"] == "vision_unavailable"
    assert "321" in blocked.markdown()
    with pytest.raises(ValueError, match="pageContext"):
        parse(source, config=_configured(tmp_path, {"enabled": True, "pageContext": "false"}))


@pytest.mark.parametrize("role", ["infographic", "chart", "embedded_artwork"])
def test_full_page_reader_receives_even_locally_recognized_panels(role: str, monkeypatch: pytest.MonkeyPatch) -> None:
    with pymupdf.open() as pdf:
        native = pdf.new_page(width=480, height=320)
        native.insert_text((20, 28), "Printed heading")
        blocks = []
        if role == "embedded_artwork":
            native.insert_image(native.rect, stream=native.get_pixmap().tobytes("png"))
        else:
            figure = engine._figure(native, pymupdf.Rect(10, 20, 230, 240), 1)
            blocks.append(replace(figure, role=role, visual_rows=[["Group", "Amount"], ["Local", "17"]]))
        page = Page(
            0, "Printed heading", "extracted", blocks, 480, 320, processing=routing.start({"route": "native"}, "auto")
        )
        reader = TerraReader(api_key="test", page_context=True)
        answer = {
            **EMPTY,
            "panels": [
                {
                    "kind": "chart",
                    "title": "Supplies",
                    "bbox": [20, 50, 890, 950],
                    "headers": ["Name", "Amount"],
                    "rows": [["West", "17"]],
                    "notes": [],
                }
            ],
        }
        request = Mock(return_value=answer)
        monkeypatch.setattr(reader, "review_visual_page", request)
        result = routing.review_pages(
            ParseResult([page], 1, "auto", "auto"),
            pdf,
            None,
            {},
            lambda: reader,
            fallback=True,
            available=True,
            page_context=True,
            review_only=True,
            on_progress=None,
        )
        request.assert_called_once()
        png = pymupdf.Pixmap(request.call_args.args[0])
        assert (png.width, png.height) == (1200, 800)
        assert result.pages[0].processing["visual_auto_reason"] == role
        assert "West" in result.markdown()
        assert result.tables[0].requires_review and not result.pre_ingest().table_facts


def test_named_column_swaps_cannot_pass_native_verification() -> None:
    with pymupdf.open() as pdf:
        native = pdf.new_page(width=430, height=330)
        native.draw_rect(native.rect, fill=(1, 1, 1))
        for y, row in [(60, ["City", "First", "Second"]), (125, ["West", "24", "91"])]:
            for x, value in zip((35, 180, 320), row, strict=True):
                native.insert_text((x, y), value)
        panel = {
            "kind": "chart",
            "title": "Survey",
            "headers": ["City", "First", "Second"],
            "rows": [["West", "91", "24"]],
            "bbox": [0, 0, 1000, 1000],
            "notes": [],
        }
        record = {"status": "candidate", "result": {"panels": [panel]}}
        result, _ = apply_visual_page(native, Page(0, "", "extracted"), record)
        assert result.tables[0].requires_review


def test_no_numeric_hint_in_blind_card_readback() -> None:
    from realsoft_pdf.visual_bindings import _questions

    panel = {
        "headers": ["Indicator", "Value", "Period", "Comparison"],
        "title": "Traffic increased 12%",
        "rows": [["Road traffic", "12%", "2025", "Up 12% on the same quarter of 2024"]],
    }
    prompt, expected = _questions(panel)
    assert expected == ["12%"] and "12" not in str(prompt)
    assert prompt["rows"][0][1:] == ["[1]", "2025", "Up … on the same quarter of 2024"]
    assert panel["rows"][0][1] == "12%"


def test_hosted_auto_uses_service_configuration_for_page_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gr = pytest.importorskip("gradio")
    from realsoft_pdf import gradio_ui

    monkeypatch.setattr(gradio_ui, "_checkout_env", Mock(side_effect=AssertionError("No local keys on host")))
    config = _configured(tmp_path, {"enabled": True, "pageContext": True})
    source = tmp_path / "graphic.pdf"
    source.write_bytes(_vector_pdf())
    monkeypatch.setenv("OPENAI_API_KEY", "test-hosted-key")
    review = Mock(return_value=EMPTY)
    monkeypatch.setattr(TerraReader, "review_visual_page", review)
    app = gradio_ui.create_ui(config, hosted=True)
    assert "test-hosted-key" not in str(app.config)
    fn = next(dep for dep in app.fns.values() if dep.api_name == "extract")
    status = next(c for c in fn.outputs if c.elem_id == "job-status")
    result = list(fn.fn(str(source), "", True, gr.EventData(fn.inputs[0], {})))[-1]
    review.assert_called_once()
    assert result[fn.outputs[0]].usage["vlm"]["pages"] == [1]
    assert gradio_ui.ui("ui.terra_calls", count=1, failed=0, pages="1") in result[status]
    monkeypatch.delenv("OPENAI_API_KEY")
    result = list(fn.fn(str(source), "", True, gr.EventData(fn.inputs[0], {})))[-1]
    assert gradio_ui.ui("ui.terra_unavailable") in result[status]
    review.assert_called_once()
