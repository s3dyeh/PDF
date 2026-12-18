from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from realsoft_pdf import Block, Page, ParseResult, Table, parse
from realsoft_pdf.extract import _text_frame
from realsoft_pdf.tables import (
    _FULL_MONTHS,
    PdfGrid,
    _detached_values,
    _expand_numeric_cells,
    _PositionedWord,
    _unruled_annual_header,
    comparison_card,
)


def _extract(columns: list[str], rows: list[list[str]]) -> dict:
    t = Table(1, "table", None, "", [columns, *rows], 1, [], "data.csv")
    return ParseResult([Page(0, "", "extracted", [t])]).pre_ingest().tables[0]


@pytest.mark.parametrize(
    ("title", "body", "year_header"),
    [
        ("عدد الرحلات الداخلية", "رحلة\n7,038 2026\n% 8.1\n6,509 2025", "السنة"),
        ("Number of internal flights", "Flights\n2026 7,038\n8.1%\n6,509\n2025", "Year"),
    ],
)
def test_comparison_card_recovers_year_values_and_printed_change(title: str, body: str, year_header: str) -> None:
    grid = PdfGrid((0, 0, 200, 100), (0, 20), [[title], [body]])
    result = comparison_card(1, grid)
    assert result is not None
    assert result.bounds == grid.bounds
    assert result.cells[0][0] == year_header
    assert result.cells[1:] == [["2026", "7,038", "8.1%"], ["2025", "6,509", ""]]
    assert not _extract(result.cells[0], result.cells[1:])["requires_review"]


def test_comparison_card_rejects_conflicting_or_ambiguous_year_values() -> None:
    for body in ("Flights\n2026 7,038\n9.0%\n2025 6,509", "Flights\n2026 7,038\n8.1%\n2025 2024"):
        assert comparison_card(1, PdfGrid((0, 0, 200, 100), (0, 20), [["Flights"], [body]])) is None


def test_comparison_cards_keep_the_shared_period_in_facts(tmp_path: Path) -> None:
    path = tmp_path / "comparison-cards.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=400)
        page.insert_text((145, 45), "Flight activity (Arrivals)")
        page.insert_text((150, 75), "Through October (2025-2026)")
        for x, title in ((40, "Internal flights"), (280, "International flights")):
            page.draw_rect(pymupdf.Rect(x, 110, x + 180, 240))
            page.draw_line((x, 140), (x + 180, 140))
            page.insert_text((x + 10, 130), title)
            page.insert_text((x + 10, 162), "Flights\n2026 7,038\n8.1%\n2025 6,509")
        pdf.save(path)
    result = parse(path, ocr_mode="txt", image_analysis=False)
    facts = result.pre_ingest().table_facts
    counts = [fact for fact in facts if fact.get("numeric_value") == "7038"]
    assert len(counts) == 2
    assert all(fact["year"] == 2026 and "Through October" in fact["embedding_text"] for fact in counts)


def test_parallel_translations_require_exclusive_scripts() -> None:
    info = _extract(["البلدة\nTown", "", "المدينة\nCity"], [["A", "بلدة", "X"], ["B", "قرية", "Y"]])
    assert info["column_paths"][:2] == [["Town"], ["البلدة"]]
    assert not info["requires_review"]
    assert _extract(["البلدة\nTown", "", "المدينة\nCity"], [["A", "42", "X"], ["B", "قرية", "Y"]])["requires_review"]


def test_repeated_percentages_must_have_distinct_partners() -> None:
    info = _extract(["Item", "%", "Quantity", "%", "Value", "البند"], [["A", "10", "1", "20", "2", "أ"]])
    assert info["column_paths"][1] == ["Quantity", "%"]
    assert info["column_paths"][3] == ["Value", "%"]
    assert not info["requires_review"]
    assert _extract(["Item", "%", "Quantity", "%", "Quantity", "البند"], [["A", "10", "1", "20", "2", "أ"]])[
        "requires_review"
    ]


@pytest.mark.parametrize("marker_y", [24, 30])
def test_year_superscript_requires_geometry_and_does_not_become_a_value(marker_y: int) -> None:
    bounds = tuple((x, 0, x + 50, 20) for x in range(0, 250, 50))
    head = PdfGrid((0, 0, 250, 20), (0,), [["Product", "A", "B", "Years", "المنتج"]], bounds, (bounds,))
    ys = (20, 40, 60)
    boxes = tuple(((0, y, 50, y + 20), (50, y, 200, y + 20), (200, y, 250, y + 20)) for y in ys)
    body = PdfGrid((0, 20, 250, 80), ys, [["P", "3 4 2024 1", "أ"] for y in ys], boxes[0], boxes)
    words = [_PositionedWord(x, y + 10, s) for y in ys for x, s in [(75, "3"), (125, "4"), (175, "2024")]]
    words.extend(_PositionedWord(188, y + marker_y - 20, "1") for y in ys)
    repaired = _detached_values(0, [head, body], words)
    if marker_y == 30:
        assert repaired is None
    else:
        assert repaired and repaired.cells[1][3] == "2024⁽¹⁾"


def test_row_year_does_not_leak_or_confuse_establishment_date() -> None:
    for heading in ("Years", "Year of Establishment"):
        rows = [["Item", heading, "Branches"], ["A", "1973", "58"], ["B", "", "16"]]
        table = Table(1, "table", None, "", rows, 1, [], "data.csv")
        doc = ParseResult([Page(0, "", "extracted", [table])]).pre_ingest()
        fields = {(f["row"], f["column"]): f for f in doc.table_facts}
        assert fields[1, 2].get("year") == (1973 if heading == "Years" else None)
        assert "year" not in fields[2, 2]
        assert "year_row" not in fields[1, 1]


@pytest.mark.parametrize(
    ("caption", "last", "ready"), [("Contd", "100", True), ("Contd", "99", False), ("Results", "100", False)]
)
def test_continuation_requires_all_columns_and_explicit_marker(caption: str, last: str, ready: bool) -> None:
    header = ["Item", "2024", "2023"]
    first = Table(1, "t1", None, "", [header, ["A", "1", "10"], ["B", "2", "20"]], 1, [], "one.pdf")
    second = Table(
        2, "t2", None, "", [header, ["C", "3", "30"], ["D", "4", "40"], ["Total", "10", last]], 1, [], "two.pdf"
    )
    doc = ParseResult(
        [Page(0, "", "extracted", [first]), Page(1, "", "extracted", [Block(2, "p", None, caption), second])]
    ).pre_ingest()
    before, after = doc.tables
    assert after["requires_review"] is not ready
    if ready:
        assert len(after["checks"]) == 2
        for check in after["checks"]:
            assert check["previous_table_id"] == before["id"]
            assert check["rule"] == "continued_column_total"
            assert check["expected"] == check["observed"]
    else:
        assert not any(f["table_id"] == after["id"] for f in doc.table_facts)
        assert not any(p.get("table_id") == after["id"] for p in doc.retrieval_passages())


def test_monthly_totals_do_not_add_prices_or_duplicate_counts() -> None:
    columns = ["Month", "Energy", "Prices"]
    values = [[month.title(), "10", "3"] for month in _FULL_MONTHS]
    info = _extract(columns, [*values, ["Total", "119", "3"]])
    assert [(c["rule"], c["status"]) for c in info["checks"]] == [("monthly_total", "mismatch")]
    assert info["requires_review"]


def test_monthly_overprint_needs_geometry_and_total() -> None:
    rows = [[month.title(), "1.0 2.0 3.0", "", ""] for month in _FULL_MONTHS]
    rows[-1][1] += "64.0"
    rows.append(["Total", "12.0 24.0 36.0", "", ""])
    tops = tuple(range(0, 130, 10))
    boxes = tuple(((0, y, 50, y + 10), (50, y, 200, y + 10), None, None) for y in tops)
    grid = PdfGrid((0, 0, 200, 130), tops, rows, boxes[0], boxes)
    edges = [0, 50, 100, 150, 200]
    words = [
        _PositionedWord(75 + i * 50, y + 5, str(float((i + 1) * (12 if y == 120 else 1))))
        for y in tops
        for i in range(3)
    ]
    fixed = _expand_numeric_cells(grid, 0, words, edges)
    assert fixed and fixed[11][3] == "3.0" and rows[11][1].endswith("3.064.0")
    rows[-1][1] = "12.0 24.0 39.0"
    words[-1] = _PositionedWord(175, 125, "39.0")
    assert _expand_numeric_cells(grid, 0, words, edges) is None


def test_joint_value_retains_both_labels_and_rejects_displaced_centers() -> None:
    boxes = (
        ((0, 0, 50, 20), (50, 0, 150, 40), None, (150, 0, 200, 20)),
        ((0, 20, 50, 40), None, None, (150, 20, 200, 40)),
    )
    rows = [["North", "8 9", "", "شمال"], ["South", "", "", "جنوب"]]
    grid = PdfGrid((0, 0, 200, 40), (0, 20), rows, boxes[0], boxes)
    edges = [0, 50, 100, 150, 200]
    words = [_PositionedWord(75, 20, "8"), _PositionedWord(125, 20, "9")]
    assert _expand_numeric_cells(grid, 0, words, edges) == [
        ["North + South", "8", "9", "شمال + جنوب"],
        ["", "", "", ""],
    ]
    assert _expand_numeric_cells(grid, 0, [words[0], _PositionedWord(125, 32, "9")], edges) is None


def test_nested_section_retains_parent_and_resets_with_next_airport() -> None:
    rows = [
        ["Item", "Total", "May", "البيان"],
        ["A:-", "", "", "أ:-"],
        ["Passengers", "", "", "الركاب"],
        ["Arrivals", "7", "3", "وصول"],
        ["B:-", "", "", "ب:-"],
        ["Arrivals", "10", "6", "وصول"],
    ]
    t = Table(1, "table", None, "", rows, 1, [], "table.pdf")
    doc = ParseResult([Page(0, "", "extracted", [t])]).pre_ingest()
    first, last = [f for f in doc.table_facts if f["column"] == 1]
    assert (first["parent_section_row"], first["section_row"]) == (1, 2)
    assert last["section_row"] == 4 and "parent_section_row" not in last
    assert "A:-" in doc.passages[2]["text"] and "A:-" not in doc.passages[-1]["text"]


def test_detached_year_panel_needs_complete_aligned_bands() -> None:
    tops = (60, 80, 100)
    body = PdfGrid((0, 60, 200, 120), tops, [["A", "1 2 3"], ["B", "1 2 3"], ["C", "1 2 3"]])
    axis = PdfGrid((204, 60, 250, 120), tops, [["أ"], ["ب"], ["ج"]])
    words = [
        _PositionedWord(x, y, v)
        for y, line in [(20, ["City", "2024", "2023", "2022", "المدينة"]), (50, ["Total", "3", "6", "9", "المجموع"])]
        for x, v in zip(range(25, 250, 50), line, strict=True)
    ]
    words.extend(_PositionedWord(x, y + 10, str(i)) for y in tops for i, x in enumerate((75, 125, 175), 1))
    repair = _unruled_annual_header(1, body, axis, words)
    assert repair and repair.grid_indices == (1, 2) and repair.cover_contiguous_bounds
    assert repair.cells[-1] == ["C", "1", "2", "3", "ج"]
    assert _unruled_annual_header(1, body, axis, words[:-1]) is None
    assert _unruled_annual_header(1, body, axis, words[2:]) is None


def test_frame_filter_keeps_a_real_single_cell_and_releases_a_caption() -> None:
    assert not _text_frame(PdfGrid((10, 10, 200, 30), (10,), [["Only cell"]]), 210, 300)
    assert _text_frame(PdfGrid((10, 10, 200, 30), (10, 20), [[""], ["National Accounts"]]), 210, 300)
    assert _text_frame(PdfGrid((210, 10, 240, 30), (10,), [["Outside"]]), 210, 300)


def test_merged_code_and_description_are_both_labels() -> None:
    rows = [["ISIC CODE", "Economic Activity", "2024"], ["Gross output", "", "34.0"]]
    t = Table(1, "t", None, "", rows, 1, [], "a.pdf", cell_spans=[[1, 0, 1, 2]])
    doc = ParseResult([Page(0, "", "extracted", [t])]).pre_ingest()
    assert doc.tables[0]["column_paths"][0] == ["ISIC CODE", "Economic Activity"]
    assert doc.table_facts[-1]["entity"] == "Gross output"
