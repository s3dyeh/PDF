from __future__ import annotations

import pytest

from realsoft_pdf import Block, Page, ParseResult, Table
from realsoft_pdf.tables import PdfGrid, _PositionedWord, align_native_merged_headers, repair_statistical_grids


def _book(rows: list[list[str]], paths: list[list[str]] | None = None) -> ParseResult:
    caption = Block(1, "caption", None, "1 - 2\nWorkers\n٢٠٢٤", role="caption")
    table = Table(1, "tbl", None, "", rows, 1, paths or [], "t.csv", preview=b"preview")
    return ParseResult([Page(0, "", "extracted", [caption, table])])


def test_checks_are_exact_and_scope_gender_by_parent_header() -> None:
    rows = [
        ["Age Group", "Total", "Female", "Male", "Total", "Female", "Male"],
        ["15 -19", "١٬٢٣٤", "٢٣٤", "١٬٠٠٠", "٢٤", "٤", "٢٠"],
    ]
    paths = [["Age Group"]] + [
        [group, field] for group in ("Omani", "Expatriate") for field in ("Total", "Female", "Male")
    ]
    result = _book(rows, paths).pre_ingest()
    assert result.quality_report["arithmetic_checks"] == {"exact": 2}
    fact = result.table_facts[3]
    assert fact["value"] == "١٬٠٠٠" and fact["numeric_value"] == "1000"
    assert fact["year"] == 2024 and fact["gender"] == "male" and fact["nationality"] == "Omani"
    assert fact["age_group"] == "15 -19" and fact["arithmetic_status"] == "exact"
    rows[1][-1] = "٢١"
    failed = _book(rows, paths).pre_ingest()
    assert "arithmetic_mismatch" in failed.tables[0]["review_reasons"]
    assert failed.tables[0]["checks"][-1]["expected"] == "25"
    caption, safe = failed.retrieval_passages()
    assert caption["role"] == "caption" and "Expatriate" not in safe["text"]
    assert "١٬٠٠٠" in safe["text"] and safe["excluded_columns"] == [4, 5, 6]
    assert {f["column"] for f in failed.table_facts} == {0, 1, 2, 3}


def test_totals_skip_missing_values_and_do_not_treat_percent_as_counts() -> None:
    rows = [
        ["Governorate", "2023", "2022", "Rate %"],
        ["North", "5", "-", "40"],
        ["South", "8", "3", "50"],
        ["Total", "13", "9", "45"],
    ]
    result = _book(rows).pre_ingest()
    assert result.quality_report["arithmetic_checks"] == {"exact": 1}
    assert result.table_facts[1]["year"] == 2023
    assert "numeric_value" not in result.table_facts[2]
    assert result.table_facts[3]["unit"] == "%"
    rows[-1][1] = "14"
    assert _book(rows).pre_ingest().tables[0]["requires_review"]


def test_percentage_precision_and_nonadditive_rows() -> None:
    rows = [["Group", "% Female", "Total", "Female", "Male"], ["A", "33.3", "3", "1", "2"]]
    evidence = _book(rows).pre_ingest()
    assert {c["rule"] for c in evidence.tables[0]["checks"]} == {"female_share", "gender_total"}
    assert evidence.quality_report["arithmetic_checks"] == {"exact": 1, "rounded": 1}
    rows[1][1] = "33.5"
    assert _book(rows).pre_ingest().tables[0]["requires_review"]


def test_rates_and_prices_are_not_summed() -> None:
    doc = _book([["Age Group", "Total", "Female", "Male"], ["A", "11", "15", "7"]])
    doc.pages[0].blocks[0] = Block(1, "title", None, "معدلات الباحثين عن عمل", role="caption")
    assert not doc.pre_ingest().tables[0]["checks"]
    result = _book(
        [["Month", "Price", "Vessels"], ["Jan", "11", "4"], ["Feb", "13", "6"], ["Total", "12", "10"]]
    ).pre_ingest()
    assert [c["target"] for c in result.tables[0]["checks"]] == [[3, 2]]


def test_conflicting_bilingual_total_and_units() -> None:
    table = Table(
        1,
        "t",
        (0, 0, 250, 180),
        "",
        [["Item", "Value", "البيان"], ["A", "10", "أ"], ["Industries", "10", "الإجمالي"]],
        1,
        [],
        "t.csv",
    )
    unit = Block(1, "u", (0, 30, 100, 50), "عدد\nNo.")
    evidence = ParseResult([Page(0, "", "extracted", [table, unit])]).pre_ingest()
    assert "conflicting_total_labels" in evidence.tables[0]["review_reasons"]
    assert evidence.tables[0]["unit_locator"] == "u"
    assert not evidence.table_facts


def test_percentage_pair_requires_alternating_distinct_years() -> None:
    rows = [["Country", "%", "2024⁽¹⁾", "%", "2023", "الدولة"], ["A", "70", "7", "60", "6", "أ"]]
    evidence = _book(rows).pre_ingest()
    assert evidence.tables[0]["percentage_pairs"] == [[1, 2], [3, 4]]
    assert evidence.table_facts[1]["year"] == 2024
    assert evidence.table_facts[3]["year"] == 2023
    rows[0][4] = "2024"
    assert _book(rows).pre_ingest().tables[0]["requires_review"]


def test_nationality_breakdown_checked_separately_from_gender() -> None:
    paths = [["Age Group"]] + [
        [k, v] for k in ("Grand Total", "Expatriate", "Omani") for v in ("Total", "Female", "Male")
    ]
    rows = [["Age Group"] + ["Total", "Female", "Male"] * 3, ["15-19", "12", "6", "6", "7", "3", "4", "5", "3", "2"]]
    result = _book(rows, paths).pre_ingest()
    assert len(result.tables[0]["checks"]) == 6
    rows[1][1:4] = ["13", "7", "6"]
    failed = _book(rows, paths).pre_ingest()
    assert failed.quality_report["arithmetic_checks"] == {"mismatch": 2, "exact": 4}
    # Only the independently consistent male measurements and the label remain.
    assert {f["column"] for f in failed.table_facts} == {0, 3, 6, 9}
    assert failed.tables[0]["row_quality"][0]["excluded_columns"] == [1, 2, 4, 5, 7, 8]


def test_selective_visual_review_does_not_promote_model_values() -> None:
    from unittest.mock import Mock

    result = _book([["Item", "Amount"], ["Apples", "12 13"]]).pre_ingest()
    model = Mock()
    model.recognize.return_value = "<fcel>Item<fcel>Amount<nl><fcel>Apples<fcel>42<nl>"
    with pytest.raises(ValueError):
        result.vision_candidates(model, locators=["other"])
    candidates = result.vision_candidates(model, locators=["tbl", "tbl"])
    model.recognize.assert_called_once_with(b"preview", "table")
    assert candidates[0]["cells"][1][1] == "42" and candidates[0]["requires_review"]
    assert not result.table_facts and not any(p["kind"] == "table" for p in result.retrieval_passages())


def test_join_side_labels_only_when_rows_and_values_agree() -> None:
    top = tuple((x, 0, x + 40, 20) for x in (0, 40, 80))
    header = PdfGrid((0, 0, 120, 20), (0,), [["Total", "North", "South"]], top, (top,))
    ys = (30, 50, 70)
    rows = tuple(((0, y, 120, y + 20),) for y in ys)
    body = PdfGrid((0, 30, 120, 90), ys, [["7 3 4"]] * 3, rows[0], rows)
    side = PdfGrid((124, 30, 175, 90), ys, [["A"], ["B"], ["C"]])
    words = [_PositionedWord(145, 10, "Region")] + [
        _PositionedWord(x, y + 10, v) for y in ys for x, v in [(20, "7"), (60, "3"), (100, "4")]
    ]
    (fixed,) = repair_statistical_grids(None, (0, 0), [header, body, side], positioned_words=words)
    assert fixed.grid_indices == (0, 1, 2)
    assert fixed.cells[1] == ["7", "3", "4", "A"] and fixed.cells[0][-1] == "Region"
    assert not repair_statistical_grids(None, (0, 0), [header, body, side], positioned_words=words[:-1])


def test_split_rectangular_packed_region_with_multiple_physical_rows() -> None:
    top = tuple((x, 0, x + 40, 20) for x in (0, 40, 80))
    grid = PdfGrid(
        (0, 0, 120, 60),
        (0, 20, 40),
        [["Site", "North", "South"], ["A", "10 20\n30 40", ""], ["B", "", ""]],
        top,
        (top, ((0, 20, 40, 40), (40, 20, 120, 60), None), ((0, 40, 40, 60), None, None)),
    )
    words = [
        _PositionedWord(60, 30, "10"),
        _PositionedWord(100, 30, "20"),
        _PositionedWord(60, 50, "30"),
        _PositionedWord(100, 50, "40"),
    ]
    result = align_native_merged_headers(0, grid, 1, words)
    assert result and result.cells[1:] == [["A", "10", "20"], ["B", "30", "40"]]
    assert grid.cells[2] == ["B", "", ""]
    assert not align_native_merged_headers(0, grid, 1, words[:-1] + [_PositionedWord(70, 50, "40")])
    assert not align_native_merged_headers(0, grid, 1, words[:-1] + [_PositionedWord(100, 50, "41")])
