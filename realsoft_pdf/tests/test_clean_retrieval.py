"""The retrieval projection is a different view of the same reviewed evidence."""

import json

from realsoft_pdf import Block, Page, ParseResult, Table
from realsoft_pdf.analytics import wide_label_origins


def test_wide_merged_label_requires_unambiguous_released_span():
    t = dict(
        cells=[["Grand total", "", "2023", "9"], ["", "", "2024", "11"]],
        column_paths=[["Code"], ["Item"], ["Year"], ["Value"]],
        year_columns=[2],
        cellSpans=[[0, 0, 2, 2]],
        row_quality=[dict(row=i, status="ready", excluded_columns=[]) for i in range(2)],
    )
    assert wide_label_origins(t)[1, 1] == (0, 0)
    t["cells"][1][1] = "Other"
    assert not wide_label_origins(t)
    t["cells"][1][1] = ""
    t["row_quality"][0]["status"] = "withheld"
    assert not wide_label_origins(t)


def test_compact_export_keeps_values_scopes_and_citations(tmp_path):
    rows = [
        ["Item", "2024", "2023", "البيان"],
        ["Imports:-", "150", "100", "الواردات:-"],
        ["- Recorded", "130", "90", "- مسجلة"],
        ["- Other", "20", "10", "- أخرى"],
        ["Exports", "60", "50", "الصادرات"],
    ]
    blocks = [
        Block(1, "title", None, "Trade indicators", role="caption"),
        Block(1, "unit", None, "Mn. R.O", role="unit"),
        Table(1, "t", None, "", rows, 1, [], "t.csv"),
        Block(1, "url", None, "www.example.org"),
    ]
    result = ParseResult([Page(0, "", "extracted", blocks)])
    doc = result.pre_ingest()
    before = doc.to_json()
    target = tmp_path / "clean.json"
    doc.save(target, detailed=False)
    clean = json.loads(target.read_bytes())
    assert doc.to_json() == before
    assert clean["profile"] == result.render("pre_ingestion_clean")["profile"] == "retrieval"
    assert "chunks" not in clean and "cells" not in clean["tables"][0]
    assert len(clean["table_facts"]) == 8
    assert all(f["citation"] and f["source_page"] == 1 and "numeric_value" in f for f in clean["table_facts"])
    assert len(clean["passages"]) == 4
    assert "الواردات" in clean["passages"][1]["text"]
    assert "الواردات" not in clean["passages"][-1]["text"]
    assert "www.example.org" not in target.read_text(encoding="utf8")


def test_compact_rejects_damaged_cells_even_in_row_text():
    rows = [["Item", "2024", "2023"], ["East", "5101", "30"], ["West", "7302", "40"], ["Total", "9999", "70"]]
    doc = ParseResult([Page(0, "", "extracted", [Table(1, "t", None, "", rows, 1, [], "t.csv")])]).pre_ingest()
    clean = doc.retrieval_dict()
    assert {f["value"] for f in clean["table_facts"]} == {"30", "40", "70"}
    for p in clean["passages"]:
        assert all(literal not in p["text"] for literal in ("5101", "7302", "9999"))
