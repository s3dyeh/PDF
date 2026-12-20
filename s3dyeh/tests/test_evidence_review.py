from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pymupdf
import pytest

from s3dyeh import Block, Image, Page, ParseResult, Table
from s3dyeh.visual import _restore_year


def _sample() -> ParseResult:
    grid = [["Item", "Ton", "Other"], ["East", "101", "32"], ["West", "119", "33"], ["Total", "219", "65"]]
    table = Table(1, "t", (10, 10, 220, 200), "", grid, 1, [], "t.csv", preview=b"table")
    image = Image(
        1,
        "f",
        (10, 250, 210, 400),
        "Exports",
        "f.png",
        200,
        150,
        b"chart",
        role="chart",
        chart_data={"kind": "line", "series": [{"method": "geometry", "requires_review": True}]},
    )
    copy = Block(1, "copy", (14, 45, 195, 87), "East ١٠١ 32")
    other = Block(1, "other", (14, 207, 195, 237), "East 101 32")
    return ParseResult([Page(0, "", "extracted", [copy, table, other, image])], 1, document_id="a" * 64)


def test_quarantine_precedes_children_and_export(tmp_path: Path) -> None:
    generator = Mock(return_value="[]")
    doc = _sample().pre_ingest(generate=generator)
    assert generator.call_count == 1
    blocked = next(p for p in doc.passages if p["locator"] == "copy")
    assert blocked["review_sources"] == [{"table_id": doc.tables[0]["id"], "row": 1}]
    assert not any(doc.index[blocked["id"]].values())
    assert doc.quality_report["quarantined_text_copies"] == 1
    assert [p["locator"] for p in doc.retrieval_passages() if p["kind"] == "text"] == ["other"]
    export = doc.save(tmp_path / "audit")
    rows = [json.loads(row) for row in (export / "retrieval_passages.jsonl").read_text("utf8").splitlines()]
    assert rows == list(doc.retrieval_passages())
    assert not any(p["locator"] == "copy" for p in rows)


def test_blocked_cell_with_matching_label_and_safe_sibling() -> None:
    src = _sample()
    box = (15, 35, 170, 50)
    src.pages[0].blocks.extend(
        [
            Block(1, "bad", box, "East 101"),
            Block(1, "good", box, "East 32"),
            Block(1, "unrelated", box, "Observation 101"),
        ]
    )
    doc = src.pre_ingest(build_index=False, extract_sentences=False)
    remaining = {p["locator"] for p in doc.retrieval_passages()}
    assert "bad" not in remaining and {"good", "unrelated"} <= remaining


def test_explanation_is_not_authorization_to_release() -> None:
    source = _sample()
    doc = source.pre_ingest()
    check = doc.tables[0]["checks"][0]
    assert check["status"] == "mismatch" and check["observed"] == "219"
    assert check["reconciliation"] == {
        "classification": "possible_measurement_rounding",
        "delta": "-1",
        "measurement_rounding_bound": "1.5",
    }
    assert not any(f["column"] == 1 for f in doc.table_facts)
    source.tables[0].cells[0][1] = "Count"
    assert source.pre_ingest().quality_report["reconciliation"] == {"unresolved_conflict": 1}
    source.tables[0].cells[0][1] = "Ton"
    source.tables[0].cells[-1][1] = "200"
    assert source.pre_ingest().quality_report["reconciliation"] == {"unresolved_conflict": 1}


def test_preserve_identity_across_order_and_tier() -> None:
    source = _sample()
    a = source.pre_ingest()
    source.pages[0].blocks.reverse()
    source.pages[0].blocks[0] = replace(source.pages[0].blocks[0], locator="renumbered", filename="different.png")
    b = replace(source, tier="advanced").pre_ingest()
    assert a.figures[0]["citation"] != b.figures[0]["citation"]
    assert a.figures[0]["id"] == b.figures[0]["id"]
    assert a.tables[0]["id"] == b.tables[0]["id"]
    assert set(a.index) == set(b.index)
    assert replace(source, document_id="b" * 64).pre_ingest().tables[0]["id"] != b.tables[0]["id"]


def test_review_is_bounded_and_never_promotes_suggestions() -> None:
    src = _sample()
    doc = src.pre_ingest()
    model = Mock()
    model.recognize.side_effect = ["<fcel>Year<fcel>Value<nl><fcel>2024<fcel>888888<nl>", RuntimeError()]
    with pytest.raises(ValueError):
        doc.vision_candidates(model, locators=["t", "f"], limit=1)
    progress = []
    attempts = doc.vision_candidates(
        model, locators=["f", "t", "f"], on_progress=lambda n, total: progress.append((n, total))
    )
    assert progress == [(0, 2), (1, 2), (2, 2)]
    assert [call.args for call in model.recognize.call_args_list] == [(b"chart", "chart"), (b"table", "table")]
    assert [r["status"] for r in attempts] == ["candidate", "error"]
    assert attempts[0]["comparison"] == "no_reference"
    reopened = ParseResult.from_zip(replace(src, vision_reviews=tuple(attempts)).render("zip")).pre_ingest()
    assert reopened.figures[0]["vision_review"]["cells"][1][1] == "888888"
    assert reopened.quality_report["vision_reviews"] == {"candidate": 1, "error": 1}
    assert "888888" not in str(list(reopened.retrieval_passages()))
    assert "888888" not in str(reopened.table_facts)


def test_year_repair_requires_complete_aligned_column() -> None:
    with pymupdf.open() as pdf:
        p = pdf.new_page(width=400, height=200)
        rows = [
            ["Item", "2024", "2023", "2022", "2021", "Region"],
            ["North", "112", "11", "9", "6", "N"],
            ["East", "240", "36", "31", "12", "E"],
            ["South", "46", "33", "25", "22", "S"],
        ]
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                p.insert_text((20 + j * 60, 30 + i * 30), v, fontsize=10)
        missing = [["Item 2024", *rows[0][2:]], *[[r[0], *r[2:]] for r in rows[1:]]]
        t = Table(1, "t", (0, 0, 400, 200), "", missing, 1, [], "t.csv")
        restored = _restore_year(p, t)
        assert restored and restored.cells == rows and restored.column_header_paths[1] == ["2024"]
        missing[2][1] = "37"
        assert _restore_year(p, t) is None
        missing[2][1] = "36"
        p.insert_text((80, 145), "393")
        assert _restore_year(p, t) is None


def test_same_abstention_on_different_pie_is_a_failure() -> None:
    from s3dyeh.tests.chart_benchmark_helpers import source_matches

    key = "page:193:figure:3"
    regions = {key: [434, 303, 784, 537]}
    objects = {key: {"page": 193, "bbox": [438, 58, 784, 292]}}
    assert not source_matches([[("abstain", key)]], [[[key]]], objects, regions)
    objects[key]["bbox"] = regions[key]
    assert source_matches([[("abstain", key)]], [[[key]]], objects, regions)
    assert not source_matches([[("42", key, 2, 5)]], [[[key, 2, 4]]], objects, regions)


def test_advanced_routes_held_regions_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from s3dyeh import engine

    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((30, 30), "Document")
        source = pdf.tobytes()
    for name in ("layout.onnx", "layout.yml"):
        (tmp_path / name).touch()
    runtime = Mock(local_model_dir=tmp_path, table_structure_dir=None)
    layout = Mock()
    layout.regions.return_value = layout.detailed.return_value = []
    monkeypatch.setattr(engine, "load_pdf_runtime", lambda: runtime)
    monkeypatch.setattr(engine, "Layout", lambda _: layout)
    monkeypatch.setattr(engine, "_page_result", lambda *args, **kwargs: _sample().pages[0])
    reader = Mock()
    reader.recognize.return_value = ""

    def parse(tier: str) -> ParseResult:
        return engine.parse(source, tier=tier, ocr_mode="txt", vllm=reader if tier == "advanced" else None)

    assert not parse("basic").vision_reviews
    result = parse("advanced")
    assert [call.args for call in reader.recognize.call_args_list] == [(b"table", "table"), (b"chart", "chart")]
    assert result.pre_ingest().quality_report["vision_reviews"] == {"incomplete": 2}
    assert result.pre_ingest().tables[0]["vision_review"]["table_id"] == result.pre_ingest().tables[0]["id"]
    assert reader.recognize.call_count == 2


def test_basic_auto_reviews_only_failed_ocr_and_never_publishes_vision_values(monkeypatch: pytest.MonkeyPatch) -> None:
    from s3dyeh import engine

    with pymupdf.open() as pdf:
        for _ in range(2):
            pdf.new_page().insert_text((30, 30), "Document")
        source = pdf.tobytes()
    failed = replace(_sample().pages[0], status="needs_ocr")
    clean = Page(1, "", "ocr_extracted", [replace(failed.tables[0], page_number=2, locator="clean")])
    good = replace(failed.tables[0], locator="good", bbox=(240, 180, 340, 220), cells=[["Item", "Ton"], ["East", "32"]])
    failed.blocks.append(good)
    monkeypatch.setattr(engine, "_page_result", lambda page, *args, **kwargs: (failed, clean)[page.number])
    monkeypatch.setattr(engine, "load_pdf_runtime", lambda: Mock(local_model_dir=None, table_structure_dir=None))
    monkeypatch.setattr(engine, "extract_with_recovery", lambda *args, **kwargs: {
        "ok": True, "units": [], "coverage": {"pages": [
            {"page": 1, "status": "needs_ocr"}, {"page": 2, "status": "ocr_extracted"},
        ]},
    })
    reader = Mock()
    reader.recognize.return_value = "<fcel>Year<fcel>Value<nl><fcel>2024<fcel>888888<nl>"

    result = engine.parse(source, tier="basic", vllm=reader)
    assert [call.args for call in reader.recognize.call_args_list] == [(b"table", "table"), (b"chart", "chart")]
    assert {review["locator"] for review in result.vision_reviews} == {"t", "f"}
    assert result.usage["vllm"]["calls"] == 2
    assert result.usage["vllm"]["tasks"] == {"table": 1, "chart": 1}
    assert result.usage["vllm"]["total_tokens"] is None
    assert result.pages[0].status == "needs_ocr"
    evidence = result.pre_ingest()
    assert evidence.tables[0]["vision_review"]["cells"][1][1] == "888888"
    assert "888888" not in json.dumps(evidence.table_facts)


def test_basic_auto_reviews_unread_layout_tables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from s3dyeh import engine
    from s3dyeh.layout import Region

    with pymupdf.open() as pdf:
        pdf.new_page().draw_rect(pymupdf.Rect(25, 40, 180, 150))
        source = pdf.tobytes()
    for name in ("layout.onnx", "layout.yml"):
        (tmp_path / name).touch()
    from s3dyeh import runtime as engine_runtime

    monkeypatch.setattr(engine, "load_pdf_runtime", lambda: engine_runtime.PdfRuntime(local_model_dir=str(tmp_path), vllm_enabled=True))
    model = Mock()
    model.regions.return_value = [Region("table", pymupdf.Rect(25, 40, 180, 150), .99)]
    monkeypatch.setattr(engine, "Layout", lambda _: model)
    load = Mock(return_value=None)
    monkeypatch.setattr(engine.VLLM, "__init__", load)
    monkeypatch.setattr(engine.VLLM, "recognize", lambda *_: [["Year", "Value"], ["2024", "888888"]])
    recovery = {"ok": True, "units": [], "coverage": {"pages": [{"page": 1, "status": "extracted"}]}}
    monkeypatch.setattr(engine, "extract_with_recovery", lambda *args, **kwargs: recovery)

    assert not engine.parse(source, tier="basic").vision_reviews
    load.assert_not_called()
    recovery["coverage"]["pages"][0]["status"] = "needs_ocr"
    result = engine.parse(source, tier="basic")
    load.assert_called_once()
    (attempt,) = result.vision_reviews
    (table,) = result.tables
    assert attempt["locator"] == table.locator and attempt["status"] == "candidate"
    assert table.requires_review and not table.cells and table.preview.startswith(b"\x89PNG")
    assert not result.pre_ingest().table_facts

    printed = Table(1, "page:1:ruled:0", (25, 40, 180, 150), "Year | Value\n2024 | 24",
                    [["Year", "Value"], ["2024", "24"]], 1, [], "printed.csv")

    def recover_printed(native: pymupdf.Page, page: Page, images: bool, *, cited: frozenset[str]) -> Page:
        assert not page.tables
        return replace(page, text=printed.text, blocks=[*page.blocks, printed])

    monkeypatch.setattr(engine, "recover_printed_page", recover_printed)
    load.reset_mock()
    recovered = engine.parse(source, tier="basic")
    assert recovered.tables == [printed]
    assert recovered.pages[0].text == printed.text
    assert not recovered.vision_reviews
    load.assert_not_called()


@pytest.mark.parametrize(
    "answer,reason",
    [
        ("<fcel><fcel><nl><fcel><fcel><nl>", "empty_cells"),
        ("<fcel>US<fcel>International<nl><fcel>40%<fcel>60%<nl>", "category_mismatch"),
    ],
)
def test_reject_ungrounded_visual_grid(answer: str, reason: str) -> None:
    src = _sample()
    src.pages[0].images[0].chart_data["categories"] = ["Asia", "Europe"]
    reader = Mock()
    reader.recognize.return_value = answer
    item = src.pre_ingest().vision_candidates(reader, locators=["f"])[0]
    assert item["status"] == "rejected" and item["reason"] == reason
