from itertools import permutations
from pathlib import Path

import pymupdf
import pytest

from realsoft_pdf import Page, ParseResult, Table, parse
from realsoft_pdf.cell_assignment import _component, assign_cells, row_groups
from realsoft_pdf.ruled_tables import recover_printed_page
from realsoft_pdf.tables import PdfGrid, _PositionedWord, align_native_merged_headers


def test_optimum_is_independent_of_stream_order_and_beats_nearest_slot() -> None:
    # Each of the last three words straddles a divider. Their centers alone
    # would put all four readings into the upper left slot.
    words = [
        _PositionedWord(10, 10, "10", (6, 6, 14, 14)),
        _PositionedWord(19.5, 10, "20", (15, 6, 24, 14)),
        _PositionedWord(10, 19.5, "30", (6, 15, 14, 24)),
        _PositionedWord(19.5, 19.5, "40", (15, 15, 24, 24)),
    ]
    edges = [0, 20, 40]
    for order in permutations(words):
        assert assign_cells(list(order), edges, edges) == {(0, 0): "10", (0, 1): "20", (1, 0): "30", (1, 1): "40"}
    assert assign_cells([_PositionedWord(20, 10, "40", (15, 5, 25, 15))], edges, edges) is None
    assert assign_cells([words[0], words[0]], edges, edges) is None
    assert assign_cells([words[0], words[-1], words[-1]], edges, edges) is None
    assert assign_cells([_PositionedWord(41, 10, "22")], edges, edges) is None


def test_joint_assignment_compares_costs_and_abstains_on_near_ties() -> None:
    a, b, c = (0, 0), (0, 1), (0, 2)
    assert _component([{a: 0.1, b: 0.2}, {a: 0.1, c: 0.5}]) == [b, a]
    assert _component([{a: 0.1, b: 0.2}, {a: 0.1, c: 0.21}]) is None


def test_packed_rectangle_needs_agreement_with_both_text_layers() -> None:
    header = tuple((x, 0, x + 40, 20) for x in (0, 40, 80))
    body = ((0, 20, 40, 40), (40, 20, 120, 40), None)
    cells = [["Region", "2024", "2023"], ["East", "١١ ٢٢", ""]]
    grid = PdfGrid((0, 0, 120, 40), (0, 20), cells, header, (header, body))
    first = _PositionedWord(57, 30, "١١", (54, 25, 60, 35))
    second = _PositionedWord(79, 30, "٢٢", (74, 25, 84, 35))
    result = align_native_merged_headers(0, grid, 1, [second, first])
    assert result and result.cells[1] == ["East", "١١", "٢٢"]
    assert cells[1][1] == "١١ ٢٢"
    assert align_native_merged_headers(0, grid, 1, [first, _PositionedWord(79, 30, "٢٢")]) is None
    assert align_native_merged_headers(0, grid, 1, [first, _PositionedWord(92, 30, "٢٣")]) is None


def test_wrapped_lines_and_physical_row_boundaries() -> None:
    lines = [(10, ["Water", "", "إمدادات"]), (16, ["", "45", ""]), (22, ["supply", "", "المياه"])]
    assert row_groups(lines, 10, [1, 1, 1]) == [(0, 3)]
    assert row_groups(lines, 10, [1, 1, 2]) == [(0, 2), (2, 3)]
    assert row_groups(lines, 10, [1, 2, 3]) is None
    assert row_groups([(10, ["North", "4", ""]), (12, ["", "3", "شمال"])], 10, [1, 1]) is None


def test_vertical_measure_needs_distinct_rows_and_does_not_fill_missing_numbers() -> None:
    header = ((0, 0, 70, 20), (70, 0, 120, 20))
    geometry = (header, ((0, 20, 70, 40), (70, 20, 120, 60)), ((0, 40, 70, 60), None))
    rows = [["District", "Count"], ["East", "11\n22"], ["West", ""]]
    grid = PdfGrid((0, 0, 120, 60), (0, 20, 40), rows, header, geometry)
    words = [_PositionedWord(95, 29, "11"), _PositionedWord(95, 39, "22", (90, 34, 100, 44))]
    result = align_native_merged_headers(0, grid, 1, words)
    assert result and result.cells[1:] == [["East", "11"], ["West", "22"]]
    assert align_native_merged_headers(0, grid, 1, words[:1]) is None
    rows[2][0] = ""
    assert align_native_merged_headers(0, grid, 1, words) is None


def _population(page: pymupdf.Page) -> None:
    for x in (20, 150, 220, 350):
        page.draw_line((x, 30), (x, 145))
    for y in (30, 55, 145):
        page.draw_line((20, y), (350, y))
    for y, left, number, right in [
        (46, "District", "Population", "Local name"),
        (70, "East", "1,203", "East region"),
        (95, "West", "405", "West region"),
        (120, "North", "0", "North region"),
    ]:
        page.insert_text((28, y), left, fontsize=9)
        page.insert_text((160, y + (6 if y == 95 else 0)), number, fontsize=9)
        page.insert_text((230, y), right, fontsize=9)


@pytest.mark.parametrize("rotation", [0, 90])
def test_reconstructed_positions_survive_zip_and_link_to_released_facts(rotation: int) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=200)
        _population(page)
        page.set_rotation(rotation)
        raw = [["District", "Population", "Local name"], ["", "1,203\n405\n0", ""]]
        box = tuple(pymupdf.Rect(20, 30, 350, 145) * page.rotation_matrix)
        packed = Table(1, "source", box, "original", raw, 1, [], "t.csv")
        source = Page(0, "", "extracted", [packed])
        recovered = recover_printed_page(page, source, False)
        assert source.tables[0].cells == raw and recovered.tables[0].cells[2] == ["West", "405", "West region"]
        doc = ParseResult([recovered], 1)
        ev = ParseResult.from_zip(doc.render("zip")).pre_ingest()
        assert ev.quality_report["assigned_numeric_cells"] == 3
        assert ev.quality_report["assigned_tables"] == 1
        (fact,) = ev.search_facts("West Population")
        assert fact["value"] == "405" and fact["column_path"] == ["Population"]
        assert [s["value"] for s in fact["row_labels"]] == ["West", "West region"]
        assert pymupdf.Point(165, 98) * page.rotation_matrix in pymupdf.Rect(fact["value_bbox"])
        assert ev.quality_report["dangling_edges"] == 0


def test_parse_without_layout_model(tmp_path: Path) -> None:
    path = tmp_path / "population.pdf"
    with pymupdf.open() as pdf:
        _population(pdf.new_page(width=400, height=200))
        pdf.save(path)
    ev = parse(path, ocr_mode="txt", image_analysis=False).pre_ingest()
    assert [f["numeric_value"] for f in ev.table_facts if "numeric_value" in f] == ["1203", "405", "0"]


def test_repeated_section_labels_retain_parent() -> None:
    cells = [["Site", "2023", "2022", "Location"]]
    for place, amount in [("East", "12"), ("West", "23")]:
        cells.extend([[place, "", "", place], ["Flights", "", "", "Air"], ["Arrivals", amount, "8", "Incoming"]])
    boxes = {f"{i}:{j}": [10, 10, 20, 20] for i in (3, 6) for j in (1, 2)}
    table = Table(1, "site", None, "", cells, 1, [], "s.csv", value_boxes=boxes)
    ev = ParseResult([Page(0, "", "extracted", [table])]).pre_ingest()
    (fact,) = ev.search_facts("East Arrivals 2023")
    assert fact["value"] == "12" and fact["parent_section_row"] == 1
    assert "East" in fact["embedding_text"] and "West" not in fact["embedding_text"]
    assert not ev.search_facts("West Arrivals 2023 12")


def test_assignment_never_overrides_arithmetic_exclusions() -> None:
    cells = [
        ["Item", "2023", "2022", "Area"],
        ["East", "11", "3", "شرق"],
        ["West", "12", "4", "غرب"],
        ["Total", "999", "7", "المجموع"],
    ]
    boxes = {f"{i}:{j}": [10, 10, 20, 20] for i in (1, 2, 3) for j in (1, 2)}
    table = Table(1, "site", None, "", cells, 1, [], "site.csv", value_boxes=boxes)
    ev = ParseResult([Page(0, "", "extracted", [table])]).pre_ingest()
    assert ev.quality_report["assigned_numeric_cells"] == 3
    assert [f["value"] for f in ev.table_facts if "value_bbox" in f] == ["3", "4", "7"]
    assert "999" not in ev.rag_markdown() and not ev.search_facts("2023 East")
