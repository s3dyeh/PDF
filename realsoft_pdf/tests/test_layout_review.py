"""No network calls. Exercise the actual pre-ingestion and Terra adapter boundaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pymupdf
import pytest

from realsoft_pdf import Page, ParseResult, Table, TerraReader


def sample(ambiguous: bool = True) -> ParseResult:
    headers = [["Region", "Home", "", "Abroad", ""], ["Item", "Units", "Rate", "Units", "Rate"]]
    paths = [["Region"], ["Home", "Units"], ["Rate"], ["Abroad", "Units"], ["Rate"]]
    if not ambiguous:
        headers = [["Item", "One", "Two", "Three", "Four"]]
        paths = [[v] for v in headers[0]]
    cells = [
        *headers,
        ["North", "8181", "6", "7", "8"],
        ["Youth", "4", "5", "6", "7"],
        ["Adult", "5", "6", "7", "8"],
        ["South", "1", "2", "3", "4"],
        ["Youth", "1", "1", "2", "2"],
        ["Adult", "2", "3", "4", "5"],
    ]
    table = Table(
        1, "grid", (10, 10, 400, 250), "\n".join(" | ".join(r) for r in cells), cells, len(headers), paths, "grid.csv"
    )
    return ParseResult([Page(0, table.text, "extracted", [table], 440, 310)], 1, "basic", "auto")


def accept(prompt: str) -> str:
    data = json.loads(prompt.rsplit("\n", 1)[1])
    assert "8181" not in prompt
    return json.dumps({"id": data["id"], "choices": list(range(len(data["options"])))})


def test_resolve_missing_header_and_row_scope_without_editing_source() -> None:
    doc = sample()
    original = doc.tables[0].to_dict()
    initial = doc.pre_ingest()
    assert not initial.quality_report["numeric_cells"]
    ev = doc.pre_ingest(table_resolver=accept)
    assert ev.quality_report["layout_review"]["calls"] == 1
    assert ev.tables[0]["column_paths"][4] == ["Abroad", "Rate"]
    assert ev.quality_report["numeric_cells"] == 24
    f = next(f for f in ev.table_facts if f["row"] == 3 and f["column"] == 2)
    assert f["section_labels"] == [{"row": 2, "column": 0, "value": "North"}]
    assert f["column_path"] == ["Home", "Rate"]
    assert f["numeric_value"] == "5"
    assert doc.tables[0].to_dict() == original
    assert doc.pre_ingest().table_facts == initial.table_facts
    assert not ev.triples


@pytest.mark.parametrize("bad", ["timeout", "malformed", "duplicate", "wrong", "extra", "index", "type", "abstain"])
def test_reject_invalid_or_stale_answers(bad: str) -> None:
    doc = sample()

    def invalid(prompt: str) -> str:
        if bad == "timeout":
            raise TimeoutError("private error")
        if bad == "malformed":
            return "{not-json"
        d = json.loads(accept(prompt))
        if bad == "duplicate":
            return accept(prompt)[:-1] + ',"id":"wrong"}'
        if bad == "wrong":
            d["id"] = "stale"
        if bad == "extra":
            d["cells"] = [["123"]]
        if bad == "index":
            d["choices"] = [-1]
        if bad == "type":
            d["choices"] = [True]
        if bad == "abstain":
            d["choices"] = []
        return json.dumps(d)

    ev = doc.pre_ingest(table_resolver=invalid)
    assert not ev.quality_report["numeric_cells"]
    assert "private error" not in ev.to_json()
    assert ev.tables[0]["layout_review"]["status"] in {"abstained", "invalid", "error"}


def test_bounded_and_separate_from_text_generation() -> None:
    doc = sample(False)

    def stop(_: str) -> str:
        pytest.fail("unexpected call")

    assert doc.pre_ingest(table_resolver=stop, max_table_reviews=0).quality_report["layout_review"]["calls"] == 0
    assert not doc.pre_ingest(table_resolver=stop, extract_table_facts=False).table_facts
    with pytest.raises(ValueError):
        doc.pre_ingest(table_resolver=stop, max_table_reviews=-1)
    ev = doc.pre_ingest(table_resolver=accept)
    assert ev.tables[0]["layout_review"]["applied_rows"] == [2, 3, 5, 6]
    assert [f["numeric_value"] for f in ev.table_facts if "numeric_value" in f] == [
        f["numeric_value"] for f in doc.pre_ingest().table_facts if "numeric_value" in f
    ]


def test_matching_source_for_visual_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "original.pdf"
    with pymupdf.open() as pdf:
        p = pdf.new_page(width=440, height=310)
        p.insert_text((25, 45), "Home Abroad")
        pdf.save(src)
    doc = sample()
    from dataclasses import replace

    doc = replace(doc, document_id=hashlib.sha256(src.read_bytes()).hexdigest())
    reader = TerraReader(api_key="fixture")

    def fake(phase: str, instruction: str, schema: dict, image: bytes, *, max_tokens: int) -> dict:
        assert phase == "table_layout" and image.startswith(b"\x89PNG")
        assert set(schema["required"]) == {"id", "choices"}
        return json.loads(accept(instruction))

    monkeypatch.setattr(reader, "request", fake)
    resolver = reader.table_resolver(doc, src)
    assert doc.pre_ingest(table_resolver=resolver).quality_report["numeric_cells"] == 24
    src.write_bytes(b"changed")
    assert doc.pre_ingest(table_resolver=resolver).quality_report["numeric_cells"] == 0
