"""Basic fallback must use actual printed rules and retain existing evidence."""

from dataclasses import replace
from types import SimpleNamespace

import pymupdf
import pytest
from fontTools.pens.recordingPen import RecordingPen

from realsoft_pdf import ParseResult, printed_text
from realsoft_pdf.pdf import Page, Table
from realsoft_pdf.printed_text import Ink, read_cell
from realsoft_pdf.ruled_tables import recover_printed_page
from realsoft_pdf.statistical_checks import year


def draw(native: pymupdf.Page, duplicate: bool = False) -> Page:
    for x in (25, 140, 198, 256, 314, 372):
        native.draw_line((x, 50 if x in (198, 314) else 25), (x, 175))
    for y in range(25, 176, 25):
        native.draw_line((25, y), (372, y))
    native.insert_text((175, 43), "*2021")
    native.insert_text((288, 43), "2022")
    for y, row in zip(
        (65, 90, 115, 140, 165),
        [
            ("Group", "A", "A" if duplicate else "B", "A", "B"),
            ("East", "1 234", "2,040.50", "36", "48"),
            ("West", "3", "9", "18", "21"),
            ("South", "52", "17", "24", "41"),
            ("North", "51", "18", "27", "43"),
        ],
        strict=True,
    ):
        for x, cell in zip((31, 145, 203, 261, 319), row, strict=True):
            native.insert_text((x, y), cell)
    bounds = tuple(pymupdf.Rect(25, 25, 372, 175) * native.rotation_matrix)
    table = Table(1, "source", bounds, "unsplit", [["Group"], ["East 1 234"]], 1, [["Group"]], "data.csv")
    return Page(0, table.text, "needs_ocr", [table], processing={"layout": True})


@pytest.mark.parametrize("rotation", [0, 90])
def test_grid_recovery(rotation: int) -> None:
    with pymupdf.open() as doc:
        native = doc.new_page(width=400, height=360)
        native.set_rotation(rotation)
        page = draw(native)
        result = recover_printed_page(native, page, True)
        assert result.status == page.status and result.processing["ruled_grids"] == 1
        (table,) = result.tables
        assert table.locator == "source" and table.original_text == "unsplit" and table.preview
        assert table.header_row_count == 2
        assert table.column_header_paths[2] == ["*2021", "B"]
        assert table.column_header_paths[3] == ["2022", "A"]
        assert table.cells[2] == ["East", "1,234", "2,040.50", "36", "48"]
        assert year("*2021") == 2021 and year("*2021-22") is None
        ev = ParseResult([result], 1).pre_ingest()
        assert ev.quality_report["dangling_edges"] == 0
        assert sum("numeric_value" in f for f in ev.table_facts) == 16
        assert page.tables[0].text == "unsplit"
        assert recover_printed_page(native, result, False) is result


def test_ambiguous_heading_is_left_for_review() -> None:
    with pymupdf.open() as doc:
        native = doc.new_page()
        page = draw(native, duplicate=True)
        assert recover_printed_page(native, page, False) is page


def test_preserve_clean_and_unconfigured_pages() -> None:
    with pymupdf.open() as doc:
        native = doc.new_page()
        page = draw(native)
        assert recover_printed_page(native, page, False, cited=frozenset({"source"})) is page
        plain = replace(page, processing={"layout": False})
        assert recover_printed_page(native, plain, False) is plain
        complete = replace(
            page.tables[0], cells=[["Key", "Metric"], ["North", "51"]], column_header_paths=[["Key"], ["Metric"]]
        )
        clean = replace(page, blocks=[complete], processing={"layout": True, "route": "damaged_text"})
        assert recover_printed_page(native, clean, False) is clean


def test_visual_space_with_overlapping_advance() -> None:
    letters = [Ink(0, 4, 10, 10, "س", "f", 1), Ink(4, 6, 10, 10, " ", "f", 2), Ink(4.5, 8, 10, 10, "و", "f", 3)]
    assert read_cell(letters) == "و س"
    letters[1] = replace(letters[1], left=4.5)
    assert read_cell(letters) == "وس"


@pytest.mark.parametrize(
    ("closed", "marks", "letter"), [(True, 0, "ص"), (True, 1, "ض"), (False, 0, "س"), (False, 2, "ش"), (False, 1, None)]
)
def test_outline_requires_supported_contours(
    monkeypatch: pytest.MonkeyPatch, closed: bool, marks: int, letter: str | None
) -> None:
    def draw_shape(pen: RecordingPen) -> None:
        def box(x: int, y: int, size: int) -> None:
            pen.moveTo((x, y))
            pen.lineTo((x + size, y))
            pen.lineTo((x + size, y + size))
            pen.lineTo((x, y + size))
            pen.closePath()

        box(0, -1, 9)
        if closed:
            box(2, 2, 2)
        for i in range(marks):
            box(i * 3, 10, 1)

    font = SimpleNamespace(charset=["slot"], CharStrings={"slot": SimpleNamespace(draw=draw_shape)})
    monkeypatch.setattr(printed_text, "_cff", lambda data: [font])
    assert printed_text._split_shape(b"", 0) == letter
    assert printed_text._split_shape(b"", 1) is None


def test_multiline_labels_stay_in_their_printed_band() -> None:
    with pymupdf.open() as doc:
        native = doc.new_page()
        page = draw(native)
        for y in (80, 105, 130, 155):
            native.insert_text((31, y), "Region", fontsize=8)
        result = recover_printed_page(native, page, False)
        (table,) = result.tables
        assert table.column_header_paths[0] == ["Group"]
        assert [r[0] for r in table.cells[2:]] == ["Region East", "Region West", "Region South", "Region North"]


def test_overhanging_label_stops_at_the_gap() -> None:
    with pymupdf.open() as doc:
        native = doc.new_page()
        page = draw(native)
        native.insert_text((16.8, 90), "W", fontsize=15)
        native.insert_text((11, 90), "9", fontsize=8)
        (table,) = recover_printed_page(native, page, False).tables
        assert table.cells[2][0] == "WEast"
