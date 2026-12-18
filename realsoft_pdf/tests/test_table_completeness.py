"""Local checks must run even when an incomplete submatrix initially looks usable."""

from collections.abc import Iterator
from dataclasses import replace
from unittest.mock import Mock

import pymupdf
import pytest

from realsoft_pdf import Page, ParseResult, Table, routing
from realsoft_pdf.table_completeness import _field, validate_page
from realsoft_pdf.table_review import review_table
from realsoft_pdf.tables import _PositionedWord

Sample = tuple[pymupdf.Document, Page, list[list[str]]]


def test_font_repair_keeps_row_headers_together() -> None:
    words = [
        _PositionedWord((a + b) / 2, 12, text, (a, 6, b, 18))
        for a, b, text in [(238, 242, "ا"), (227, 238, "ﻷ"), (206, 227, "سر"), (150, 202, "الشهري")]
    ]
    assert _field(words) == "الأسر الشهري"


@pytest.fixture()
def regular() -> Iterator[Sample]:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=450, height=290)
        rows = [
            ["Region", "Sales", "Cost", "Orders"],
            ["East", "103", "10", "5"],
            ["West", "-8", "10", "4"],
            ["North", "45", "20", "3"],
            ["South", "55", "21", "6"],
        ]
        for r, row in enumerate(rows):
            for c, s in enumerate(row):
                page.insert_text((45 + 85 * c, 50 + 30 * r), s)
        table = Table(1, "page:1:table:1", (31, 30, 360, 186), "raw", rows, 1, [], "source.csv")
        yield pdf, Page(0, "raw", "extracted", [table]), rows


@pytest.mark.parametrize("gap", ["row", "column", "outside", "first", "last", "blank"])
def test_complete_looking_submatrix_repaired(regular: Sample, gap: str) -> None:
    pdf, page, rows = regular
    cells = [r[:] for r in rows]
    box = page.tables[0].bbox
    if gap == "row":
        cells.pop(2)
    elif gap == "first":
        cells.pop(1)
    elif gap == "last":
        cells.pop()
        box = (31, 30, 360, 145)
    elif gap == "column":
        for row in cells:
            row.pop(2)
    elif gap == "outside":
        for row in cells:
            row.pop()
        box = (31, 30, 250, 185)
    else:
        cells[2][2] = ""
    page.blocks[0] = replace(page.tables[0], cells=cells, bbox=box)
    repaired = validate_page(pdf[0], page, True)
    assert repaired.tables[0].cells == rows
    assert repaired.tables[0].original_text == "raw"
    assert repaired.tables[0].preview.startswith(b"\x89PNG")
    assert page.tables[0].cells == cells
    again = validate_page(pdf[0], repaired, True)
    assert again.tables[0].cells == rows


def test_ready_and_conflicting(regular: Sample) -> None:
    pdf, page, rows = regular
    assert validate_page(pdf[0], page, True).tables == page.tables
    rows[2][1] = "8"
    checked = validate_page(pdf[0], page, False)
    assert checked.tables[0].cells[2][1] == "8"
    assert checked.tables[0].requires_review
    assert checked.processing["table_completeness"]["page:1:table:1"]["status"] == "conflict"


def test_paired_years_before_terra() -> None:
    with pymupdf.open() as pdf:
        native = pdf.new_page(width=400, height=300)
        native.insert_text((85, 55), "2026")
        native.insert_text((210, 55), "2025")
        for i, label in enumerate(("Local", "East", "West", "Other")):
            for x, value in zip((85, 139, 210), (str(300 + i), label, str(200 + i)), strict=True):
                native.insert_text((x, 82 + i * 26), value)
        box = (133, 94, 176, 169)
        labels = [["East"], ["West"], ["Other"]]
        t = Table(1, "frag", box, "raw", labels, 1, [], "source.csv")
        page = Page(
            0,
            "raw",
            "extracted",
            [t],
            processing={"tier": "basic", "tier_path": ["flash", "basic"], "tier_reasons": []},
        )
        target = ParseResult([page], 1).pre_ingest().visual_targets()["frag"]
        locate, transcribe = Mock(), Mock()
        local = review_table(native, target, locate=locate, transcribe=transcribe)
        assert local["transcription"]["rows_top_to_bottom"][0] == ["300", "Local", "200"]
        locate.assert_not_called()
        transcribe.assert_not_called()
        recovered = validate_page(native, page, True)
        result = ParseResult([recovered], 1, tier="auto")
        reader = Mock()
        output = routing.review_pages(result, pdf, None, {}, reader, fallback=True, available=True, on_progress=None)
        reader.assert_not_called()
        evidence = output.pre_ingest()
        assert not evidence.visual_targets()
        assert len([f for f in evidence.table_facts if "numeric_value" in f]) == 8
        assert evidence.tables[0]["label_columns"] == [1]
        assert evidence.tables[0]["cells"][0] == ["2026", "", "2025"]


def test_raster_lines_do_not_invent_cells() -> None:
    with pymupdf.open() as pdf:
        native = pdf.new_page(width=300, height=300)
        for x in (30, 110, 190, 270):
            native.draw_line((x, 30), (x, 230))
        for y in (30, 70, 110, 150, 190, 230):
            native.draw_line((30, y), (270, y))
        pix = native.get_pixmap()
        scan = pdf.new_page(width=300, height=300)
        scan.insert_image(scan.rect, pixmap=pix)
        t = Table(2, "scan", (29, 29, 271, 231), "raw", [["Item", "Value"], ["A", "23"]], 1, [], "scan.csv")
        checked = validate_page(scan, Page(1, "raw", "ocr_extracted", [t]), True)
        assert checked.tables[0].requires_review
        assert checked.tables[0].cells == t.cells
        assert checked.processing["table_completeness"]["scan"]["status"] == "ruling_gap"


def test_collapsed_cell_is_held(regular: Sample) -> None:
    pdf, page, rows = regular
    packed = "\n".join(" ".join(r[1:]) for r in rows[1:])
    page.blocks[0] = replace(page.tables[0], cells=[["Region", "Data"], ["Report", packed]])
    checked = validate_page(pdf[0], page, False)
    assert checked.tables[0].requires_review
    assert checked.processing["table_completeness"]["page:1:table:1"]["status"] == "collapsed_rows"
    assert not ParseResult([checked], 1).pre_ingest().table_facts


def test_no_unverified_replacement_of_prior_cells(regular: Sample) -> None:
    pdf, page, rows = regular
    rows.pop(2)
    t = replace(page.tables[0], number_notes={"2:1": "estimated"})
    page.blocks[0] = t
    checked = validate_page(pdf[0], page, True)
    assert checked.tables[0].requires_review and checked.tables[0].number_notes == t.number_notes
    assert checked.tables[0].cells == rows


def test_sparse_columns_recovered_with_label_outside_box(regular: Sample) -> None:
    pdf, page, rows = regular
    cells = []
    for row in rows[1:]:
        cells.extend([[row[1], "", ""], ["", *row[2:]], ["", "", ""]])
    page.blocks[0] = replace(page.tables[0], cells=cells, bbox=(112, 65, 360, 182))
    checked = validate_page(pdf[0], page, False)
    assert checked.tables[0].cells == rows
    assert not checked.tables[0].preview


def test_table_without_native_or_ruling_evidence_is_inconclusive(regular: Sample) -> None:
    pdf, page, rows = regular
    checked = validate_page(pdf.new_page(), page, False)
    assert checked.processing["table_completeness"]["page:1:table:1"]["status"] == "inconclusive"
    assert checked.tables[0].cells == rows
