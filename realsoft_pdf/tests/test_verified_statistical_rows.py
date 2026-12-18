"""Only publish recovered rows when the positioned numbers corroborate the ruled cells."""

from dataclasses import replace

from realsoft_pdf.tables import PdfGrid, _PositionedWord, _measure_totals_match, recover_unresolved_statistical_grid


def test_packed_rows_require_matching_numbers_at_each_position() -> None:
    headings = ["Item", "2025", "", "2026", "", "Category"]
    measures = ["", "Q1", "Q2", "Q1", "Q2", ""]
    data = [
        ["A", "1,234.50", "-5.0", "34.2", "0.0", "North"],
        ["B", "2.0", "8.3", "0.1", "9.1", "East"],
        ["C", "7.1", "—", "3.2", "10.0", "South"],
        ["D", "8.12", "15.0", "12.3", "0.2", "West"],
        ["E", "0.0", "7.1", "1.1", "4.7", "Central"],
    ]
    # The table reader reports one ruled cell spanning four data columns.
    raw = [headings, measures, *[[r[0], " ".join(v for v in r[1:5] if v != "—"), "", "", "", r[5]] for r in data]]
    geometry = [
        ((0, 0, 40, 40), (40, 0, 120, 20), None, (120, 0, 200, 20), None, (200, 0, 240, 40)),
        (None, (40, 20, 80, 40), (80, 20, 120, 40), (120, 20, 160, 40), (160, 20, 200, 40), None),
    ]
    for y in range(40, 140, 20):
        geometry.append(((0, y, 40, y + 20), (40, y, 200, y + 20), None, None, None, (200, y, 240, y + 20)))
    grid = PdfGrid((0, 0, 240, 140), tuple(range(0, 140, 20)), raw, row_cells=tuple(geometry))
    words = [
        _PositionedWord(x, y, value)
        for y, row in zip(range(10, 140, 20), [headings, measures, *data], strict=True)
        for x, value in zip(range(20, 240, 40), row, strict=True) if value
    ]
    repaired = recover_unresolved_statistical_grid(0, [grid], words, raw, 2)
    assert repaired is not None
    assert repaired.column_header_paths == [["Item"], ["2025", "Q1"], ["2025", "Q2"], ["2026", "Q1"], ["2026", "Q2"], ["Category"]]
    assert repaired.cells[1:] == data
    assert recover_unresolved_statistical_grid(0, [grid], words, [headings, measures, *data], 2) is None

    inconsistent = [replace(w, text="-0.1") if w.text == "0.1" else w for w in words]
    assert recover_unresolved_statistical_grid(0, [grid], inconsistent, raw, 2) is None


def test_measure_totals_allow_the_precision_of_the_published_values() -> None:
    data = [["33.3", "4.2", "A"], ["33.3", "4.2", "B"], ["33.3", "4.2", "C"], ["100.0", "12.7", "Total"]]
    assert _measure_totals_match(data)
    data[-1][1] = "13.0"
    assert not _measure_totals_match(data)
