from dataclasses import replace

from s3dyeh import Page, ParseResult, Table
from s3dyeh.positioned_tables import recover_positioned_grids
from s3dyeh.tables import PdfGrid, _PositionedWord


def test_detached_header_and_vertically_packed_values_follow_physical_rows():
    head = [["Crop", "2025", "", "2024", "", "المحصول"],
            ["", "Production", "Area", "Production", "Area", ""]]
    labels = [["Crop"], ["2025", "Production"], ["2025", "Area"],
              ["2024", "Production"], ["2024", "Area"], ["المحصول"]]
    header = PdfGrid((0, 0, 240, 40), (0, 20), head, row_cells=(
        ((0, 0, 40, 40), (40, 0, 120, 20), None, (120, 0, 200, 20), None, (200, 0, 240, 40)),
        (None, (40, 20, 80, 40), (80, 20, 120, 40), (120, 20, 160, 40), (160, 20, 200, 40), None),
    ))
    rows = [["Tomatoes", "100 10 90 9", "طماطم"],
            ["Cucumbers", "80 8 70 7\n60 6 50 5", "خيار"],
            ["Potatoes", "", "بطاطس"], ["Peppers", "40 4 30 3", "فلفل"]]
    body = PdfGrid((0, 45, 240, 125), (45, 65, 85, 105), rows, row_cells=(
        ((0, 45, 40, 65), (40, 45, 200, 65), (200, 45, 240, 65)),
        ((0, 65, 40, 85), (40, 65, 200, 105), (200, 65, 240, 85)),
        ((0, 85, 40, 105), None, (200, 85, 240, 105)),
        ((0, 105, 40, 125), (40, 105, 200, 125), (200, 105, 240, 125)),
    ))
    data = [["100", "10", "90", "9"], ["80", "8", "70", "7"],
            ["60", "6", "50", "5"], ["40", "4", "30", "3"]]
    words = [_PositionedWord(x, y, value) for y, row in zip((55, 75, 95, 115), data, strict=True)
             for x, value in zip((60, 100, 140, 180), row, strict=True)]
    units = {0: {"locatorJson": {"cells": head, "headerRowCount": 2, "columnHeaderPaths": labels}},
             1: {"locatorJson": {"cells": rows, "headerRowCount": 1}}}
    [(owner, [grid])] = recover_positioned_grids([header, body], units, words, words)
    assert owner == 0 and grid.grid_indices == (0, 1)
    assert grid.cells[2:] == [[old[0], *row, old[-1]] for old, row in zip(rows, data, strict=True)]
    assert grid.coverage_bounds == ((0, 0, 240, 40), (0, 45, 240, 125))
    conflicting = [replace(w, text="61") if w.text == "60" else w for w in words]
    assert recover_positioned_grids([header, body], units, conflicting, words) == []


def test_bilingual_measure_subcolumns_and_malformed_decimal_remain_local():
    cells = [["Item", "", "2020", "2019", "2018", "البيان", ""],
             ["Temperature", "Max.", "32.3", "35.8", "37.8", "عظمى", "درجة الحرارة"],
             ["", "Min.", "24.3", "17.6", "18.5", "صغرى", ""],
             ["Humidity", "Max.", "79.0", "87.0", "86.0", "عظمى", "الرطوبة"],
             ["", "Min.", "43.0", "13.0", "0..8", "صغرى", ""]]
    table = Table(1, "climate", None, "", cells, 1, [], "climate.csv",
                  cell_spans=[[0, 0, 1, 2], [0, 5, 1, 2], [1, 0, 2, 1], [1, 6, 2, 1], [3, 0, 2, 1], [3, 6, 2, 1]])
    evidence = ParseResult([Page(0, "", "extracted", [table])]).pre_ingest()
    [grid] = evidence.tables
    assert grid["review_reasons"] == ["invalid_numeric_cell"] and grid["review_scope"] == "partial"
    assert grid["row_quality"][-1]["excluded_columns"] == [4]
    assert len([f for f in evidence.table_facts if "numeric_value" in f]) == 11
    assert any(f["value"] == "24.3" and f.get("year") == 2020 and "Temperature" in f.get("subject_en", "") for f in evidence.table_facts)


def test_a_shared_numeric_cell_is_rendered_once_and_not_attributed_to_one_label():
    table = Table(1, "shared", None, "", [["Item", "2025", "2024", "البيان"],
        ["North", "31", "90", "شمال"], ["South", "25", "", "جنوب"],
        ["East", "10", "8", "شرق"]], 1, [], "shared.csv", cell_spans=[[1, 2, 2, 1]])
    evidence = ParseResult([Page(0, "", "extracted", [table])]).pre_ingest()
    [grid] = evidence.tables
    assert grid["review_reasons"] == ["shared_numeric_cell"] and grid["review_scope"] == "partial"
    assert grid["row_quality"][0]["excluded_columns"] == [2]
    assert {f["value"] for f in evidence.table_facts if "numeric_value" in f} == {"31", "25", "10", "8"}
    assert "| North | 31 | 90 |" in table.markdown() and "| South | 25 | 90 |" in table.markdown()
    assert '<td rowspan="2">90</td>' in table.html()
