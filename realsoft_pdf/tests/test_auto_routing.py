"""Integration checks for independent escalation and reuse of the first page pass."""

from collections import Counter
from pathlib import Path
from typing import Callable
from unittest.mock import Mock

import pymupdf
import pytest

from realsoft_pdf import Library, ParseResult, engine, parse
from realsoft_pdf.layout import Layout, Region


def test_mixed_auto_stages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_runtime_config: Callable) -> None:
    source = tmp_path / "mixed.pdf"
    with pymupdf.open() as pdf:
        for n in range(4):
            page = pdf.new_page()
            page.insert_text((50, 60), f"Merchandise exports region {n + 1}")
            if n:
                page.set_rotation(90)
        pdf.save(source)
    for name in ("layout.onnx", "layout.yml"):
        (tmp_path / name).touch()
    pdf_runtime_config(local={"modelDirectory": str(tmp_path), "modelRevision": "test"})

    calls = Counter()
    layout = object.__new__(Layout)

    def regions(page: pymupdf.Page, clip: pymupdf.Rect | None = None) -> list[Region]:
        calls[page.number + 1, "tile" if clip is not None else "base"] += 1
        if clip is not None or page.number < 2:
            return []
        return [Region("table", pymupdf.Rect(30, 100, 210, 240), 0.99)]

    monkeypatch.setattr(layout, "regions", regions)
    monkeypatch.setattr(engine, "Layout", lambda _: layout)
    answer = "<fcel>Year<fcel>Output<nl><fcel>2025<fcel>999999<nl>"
    reader = Mock()
    reader.recognize.side_effect = [answer, "", answer]
    native = Mock(wraps=engine.extract_with_recovery)
    monkeypatch.setattr(engine, "extract_with_recovery", native)
    doc = parse(source, vision=reader, batch_size=2)
    assert native.call_count == 2
    assert doc.tier == "auto"
    assert [p.processing["tier_path"] for p in doc.pages] == [
        ["flash"],
        ["flash", "basic"],
        ["flash", "basic", "standard"],
        ["flash", "basic", "standard", "advanced"],
    ]
    assert doc.usage["final_tiers"] == {"flash": 1, "basic": 1, "standard": 1, "advanced": 1}
    assert calls == {(2, "base"): 1, (3, "base"): 1, (4, "base"): 1, (4, "tile"): 4}
    assert doc.usage["layout"]["calls"] == 7
    assert doc.usage["vlm"]["calls"] == 3
    assert doc.usage["llm"]["calls"] == 0
    assert [detail["vlm_calls"] for detail in doc.usage["details"]] == [0, 0, 1, 2]
    assert all(r["status"] == "candidate" for r in doc.vision_reviews)
    assert reader.recognize.call_args_list[1].args[0] != reader.recognize.call_args_list[2].args[0]
    assert not doc.pre_ingest().table_facts
    restored = ParseResult.from_zip(doc.render("zip"))
    assert restored.usage == doc.exported_usage
    assert restored.pages[-1].processing == doc.pages[-1].processing
    assert restored.pre_ingest().document["tier"] == "auto"


def test_auto_does_not_open_missing_models_for_simple_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "native.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((30, 90), "Exports of merchandise during 2025")
        pdf.save(path)
    monkeypatch.setattr(engine, "Layout", lambda *_: pytest.fail("unexpected layout"))
    monkeypatch.setattr(engine.TerraReader, "__init__", lambda *_: pytest.fail("unexpected visual reader"))
    library = Library(tmp_path / "index.db")
    basic = library.index(path, tier="basic")
    auto = library.index(path)
    assert not auto["cached"] and auto["ref"] != basic["ref"]
    assert library.index(path)["cached"]
    for record in [basic, auto]:
        result = library.get(record["ref"])
        assert record["ref"].endswith("/tier:" + result.tier)
        assert result.window(page=1)["blocks"][0]["citation"].startswith(record["ref"])
    assert library.get(auto["ref"]).pages[0].processing["tier_path"] == ["flash"]


def test_formula_retries_only_when_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_runtime_config: Callable
) -> None:
    for name in ("layout.onnx", "layout.yml"):
        (tmp_path / name).touch()
    pdf_runtime_config(local={"modelDirectory": str(tmp_path), "modelRevision": "test"})
    layout = object.__new__(Layout)

    def regions(page: pymupdf.Page, clip: pymupdf.Rect | None = None) -> list[Region]:
        if clip:
            return []
        return [Region("display_formula", pymupdf.Rect(120, 100, 220, 140), 0.99)]

    monkeypatch.setattr(layout, "regions", regions)
    monkeypatch.setattr(engine, "Layout", lambda _: layout)
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((40, 70), "Additional calculation")
        page.set_rotation(90)
        data = pdf.tobytes()
    unavailable = parse(data)
    assert unavailable.pages[0].processing["tier"] == "basic"
    assert unavailable.pages[0].processing["blocked_reason"] == "vision_unavailable"
    assert not unavailable.usage["vlm"]["calls"]
    reader = Mock()
    reader.recognize.side_effect = ["", "x^2"]
    result = parse(data, vision=reader)
    assert result.pages[0].processing["tier"] == "advanced"
    assert result.formulas[0].text == "x^2"
    assert result.usage["vlm"]["tasks"] == {"formula": 2}
    assert result.usage["layout"]["calls"] == 5
    assert result.usage["llm"]["calls"] == 0
    reader.recognize.reset_mock(side_effect=True)
    reader.recognize.return_value = "x^2"
    result = parse(data, vision=reader)
    assert result.pages[0].processing["tier"] == "standard"
    assert result.usage["layout"]["calls"] == 1
    reader.recognize.assert_called_once()
