from __future__ import annotations

import json
from pathlib import Path

import pytest

from realsoft_pdf import Block, Page, ParseResult, Table


def _doc(rows: list[list[str]], *, status: str = "extracted", flagged: bool = False) -> ParseResult:
    table = Table(1, "t", None, "", rows, 1, [], "t.csv", requires_review=flagged)
    return ParseResult([Page(0, "", status, [table])])


def _mixed() -> ParseResult:
    return _doc(
        [
            ["Item", "2024", "2023"],
            ["East", "5101", "30"],
            ["West", "7302", "40"],
            ["Total", "9999", "70"],
        ]
    )


def test_failed_column_cannot_leak_through_text_facts_or_index(tmp_path: Path) -> None:
    doc = _mixed()
    result = doc.pre_ingest()
    table = result.tables[0]
    assert table["requires_review"] and table["review_scope"] == "partial"
    assert 0 < table["confidence"] < 1
    assert table["cells"] == doc.tables[0].cells
    assert [p["row"] for p in result.retrieval_passages()] == [1, 2, 3]
    for p, original in zip(result.retrieval_passages(), table["cells"][1:], strict=True):
        assert original[1] not in p["text"] and "2024" not in p["text"]
        assert "2023: " + original[2] in p["text"]
        assert p["excluded_columns"] == [1]
        assert result.index[p["id"]]["table_facts"] == [p["id"] + ":c0", p["id"] + ":c2"]
    assert {f["column"] for f in result.table_facts} == {0, 2}
    assert all(f["confidence"] == 1.0 for f in result.table_facts if f["column"] == 2)
    assert result.quality_report["cells_withheld"] == 3
    folder = result.save(tmp_path / "evidence")
    audit = json.loads((folder / "table_review.json").read_text("utf8"))[0]
    assert [r["excluded_columns"] for r in audit["row_quality"]] == [[1], [1], [1]]
    assert all(r["cell_confidence"][1] == 0 for r in audit["row_quality"])
    for file in ("retrieval_passages.jsonl", "table_facts.jsonl"):
        records = [json.loads(s) for s in (folder / file).read_text("utf8").splitlines()]
        assert all("9999" not in r.get("text", "") and r.get("value") != "9999" for r in records)
    assert doc.pre_ingest().to_dict() == result.to_dict()


def test_no_index_or_fact_generation_still_redacts_partial_rows() -> None:
    result = _mixed().pre_ingest(build_index=False, extract_table_facts=False)
    assert not result.index and not result.table_facts
    assert len(list(result.retrieval_passages())) == 3
    assert all("9999" not in p["text"] for p in result.retrieval_passages())
    assert result.quality_report["rows_partially_released"] == 3


@pytest.mark.parametrize("bad", [["Damaged", "17 19"], ["Damaged"]])
def test_local_row_damage_preserves_unrelated_rows(bad: list[str]) -> None:
    result = _doc([["Item", "Count"], ["East", "5101"], bad, ["West", "7302"]]).pre_ingest()
    assert [p["row"] for p in result.retrieval_passages()] == [1, 3]
    assert [p["row"] for p in result.passages if p["requires_review"]] == [2]
    assert result.quality_report["rows_withheld"] == 1
    assert {f["row"] for f in result.table_facts} == {1, 3}


def test_packed_measure_is_omitted_without_cutting_delimiters_in_other_cells() -> None:
    result = _doc([["Item", "Count", "Value"], ["شرق | West", "12 13", "98"]]).pre_ingest()
    (p,) = result.retrieval_passages()
    assert p["text"] == "Item: شرق | West | Value: 98"
    assert [f["column"] for f in result.table_facts] == [0, 2]


def test_invalid_equation_blocks_whole_row_if_only_labels_remain() -> None:
    doc = _doc([["Item", "Total", "Female", "Male"], ["A", "123", "1", "2"], ["B", "7", "4", "3"]])
    result = doc.pre_ingest()
    assert [p["row"] for p in result.retrieval_passages()] == [2]
    assert "123" in result.passages[0]["text"] and result.passages[0]["requires_review"]
    assert result.passages[0]["confidence"] == 0
    assert {f["row"] for f in result.table_facts} == {2}


def test_paired_percentage_cannot_reveal_held_amount() -> None:
    result = _doc(
        [
            ["Item", "%", "2024", "%", "2023", "البيان"],
            ["East", "51.1", "5101", "30", "30", "شرق"],
            ["West", "48.9", "4899", "70", "70", "غرب"],
            ["Total", "100", "9999", "100", "100", "الجملة"],
        ]
    ).pre_ingest()
    assert {f["column"] for f in result.table_facts} == {0, 3, 4, 5}
    assert all(p["excluded_columns"] == [1, 2] for p in result.retrieval_passages())


def test_structural_risk_blocks_table_even_if_arithmetic_would_match() -> None:
    rows = [["Item", "2025"], ["East", "20"], ["West", "10"], ["Total", "30"]]
    result = _doc(rows, flagged=True).pre_ingest()
    assert result.tables[0]["review_scope"] == "table"
    assert result.tables[0]["confidence"] == 0
    assert not result.table_facts and not list(result.retrieval_passages())


def test_confidence_is_reproducible_and_distinguishes_ocr_and_rounding() -> None:
    rows = [["Item", "Value", "Other"], ["East", "2.1", "-"], ["West", "3.1", "-"], ["Total", "5.1", "-"]]
    native = _doc(rows).pre_ingest()
    ocr = _doc(rows, status="ocr_extracted").pre_ingest()
    assert native.table_facts[1]["arithmetic_status"] == "rounded"
    assert 0 < ocr.table_facts[1]["confidence"] < native.table_facts[1]["confidence"] < 1
    assert native.table_facts[0]["confidence"] < native.table_facts[1]["confidence"]
    assert native.quality_report["confidence_policy"] == ocr.quality_report["confidence_policy"]


def test_damage_in_one_row_does_not_disable_checks_on_other_rows() -> None:
    doc = _doc([["Item", "Total", "Female", "Male"], ["A", "17 18", "1", "2"], ["B", "9", "4", "3"]])
    result = doc.pre_ingest()
    assert result.tables[0]["review_reasons"] == ["packed_numbers", "arithmetic_mismatch"]
    assert {f["row"] for f in result.table_facts} == {1}
    assert result.tables[0]["row_quality"][1]["status"] == "withheld"


def test_exact_share_is_withheld_when_the_total_conflicts() -> None:
    result = _doc([["Item", "% Female", "Total", "Female", "Male"], ["A", "50", "10", "5", "6"]]).pre_ingest()
    assert result.quality_report["arithmetic_checks"] == {"mismatch": 1, "exact": 1}
    assert not result.table_facts and not list(result.retrieval_passages())


def test_body_conflicts_keep_paragraph_and_table_order() -> None:
    doc = _mixed()
    doc.pages[0].blocks.insert(0, Block(1, "before", None, "Before"))
    doc.pages[0].blocks.append(Block(1, "after", None, "After"))
    result = doc.pre_ingest()
    assert [p["locator"] for p in result.retrieval_passages()] == ["before", "t", "t", "t", "after"]
    assert set(result.index) == {p["id"] for p in result.passages}


def test_shared_label_damage_cannot_escape_via_an_inherited_cell() -> None:
    table = Table(
        1, "t", None, "", [["Item", "Value"], ["1 2", "100"], ["", "200"]], 1, [], "t.csv", cell_spans=[[1, 0, 2, 1]]
    )
    result = ParseResult([Page(0, "", "extracted", [table])]).pre_ingest()
    assert not list(result.retrieval_passages()) and not result.table_facts


def test_withheld_numbers_in_overlapping_prose_do_not_reenter_the_index() -> None:
    from dataclasses import replace

    doc = _mixed()
    doc.pages[0].blocks[0] = replace(doc.tables[0], bbox=(0, 0, 200, 200))
    doc.pages[0].blocks.append(Block(1, "copy", (10, 20, 80, 60), "East 5101 30"))
    result = doc.pre_ingest()
    copy = next(p for p in result.passages if p["locator"] == "copy")
    assert copy["requires_review"] and copy not in list(result.retrieval_passages())
    assert not result.index[copy["id"]]["sentences"]
    assert not any("5101" in p["text"] for p in result.retrieval_passages())


def test_inconsistent_later_total_revokes_earlier_facts_without_index() -> None:
    first = Table(1, "a", None, "", [["Item", "2024", "2023"], ["A", "500", "30"]], 1, [], "a.csv")
    last = Table(
        2, "b", None, "", [["Item", "2024", "2023"], ["B", "400", "20"], ["Total", "901", "50"]], 1, [], "b.csv"
    )
    doc = ParseResult(
        [
            Page(0, "", "extracted", [Block(1, "title", None, "1-2 Sales"), first]),
            Page(1, "", "extracted", [Block(2, "title", None, "Contd. 1-2"), last]),
        ]
    )
    result = doc.pre_ingest(build_index=False)
    assert not result.index
    assert [f["value"] for f in result.table_facts if f["column"] == 2] == ["30", "20", "50"]
    assert all(f["column"] != 1 for f in result.table_facts)
    assert all("2024" not in p["text"] for p in result.retrieval_passages())
