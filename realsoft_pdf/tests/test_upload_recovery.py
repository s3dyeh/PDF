from unittest.mock import Mock

import pymupdf
import pytest

from realsoft_pdf.overlay_text import review_overlay
from realsoft_pdf.pdf import Block, Page, Table
from realsoft_pdf.review_resolution import repair_native_label_spans
from realsoft_pdf.statistical_panels import Mark


def test_native_edge_repair_requires_matching_baselines(monkeypatch: pytest.MonkeyPatch) -> None:
    cells = [
        ["Item", "2023", "2024", "2025", "البيان"],
        ["A", "10", "20", "30", "أ"],
        ["B", "11", "21", "31", "ب"],
        ["Total", "21", "41", "المجموع\n61", ""],
    ]
    table = Table(1, "t", (0, 0, 100, 100), "", cells, 1, [], "t.csv", cell_spans=[[3, 3, 1, 2]])
    page = Page(0, "", "extracted", [table])
    spans = [
        Mark(x, y, value, 8, 0, (x - 2, y - 2, x + 2, y + 2))
        for y, values in [(20, ("10", "20", "30")), (40, ("11", "21", "31")), (60, ("21", "41", "61"))]
        for x, value in zip((20, 40, 60), values, strict=True)
    ]
    monkeypatch.setattr("realsoft_pdf.statistical_panels.marks", lambda _: iter(spans))
    assert repair_native_label_spans(Mock(), page).tables[0].cells[-1] == ["Total", "21", "41", "61", "المجموع"]
    spans[-1] = Mark(85, 60, "61", 8, 0, (83, 58, 87, 62))
    assert repair_native_label_spans(Mock(), page) is page


def test_overlay_retries_disputed_text_and_preserves_audit() -> None:
    reader = Mock(model="mock")
    reader.request.side_effect = [
        dict(kind="cover", lines=["Annual report", "2025"], uncertain=[]),
        dict(complete=False, discrepancies=["Year reads 2026"]),
        dict(kind="cover", lines=["Annual report", "2026"], uncertain=[]),
        dict(complete=True, discrepancies=[]),
    ]
    with pymupdf.open() as doc:
        native = doc.new_page(width=100, height=200)
        page = Page(0, "OCR text", "ocr_extracted", [Block(1, "local", tuple(native.rect), "OCR text")])
        recovered, review = review_overlay(native, page, reader)
    assert review["status"] == "verified"
    assert review["previous_attempts"][0]["reading"]["lines"][-1] == "2025"
    assert recovered.text == "Annual report\n2026"
    assert len(reader.request.call_args_list) == 4
    assert len({call.args[3] for call in reader.request.call_args_list}) == 1


def test_single_collapsed_numeric_band_is_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    from realsoft_pdf.positioned_tables import packed_body

    cells = [
        ["Item", "2023", "2024", "2025", "البيان"],
        ["A", "10", "20", "30", "أ"],
        ["B", "11", "21", "31", "ب"],
        ["C", "ة\n21 41 61", "", "", "مجموعة التجهيزات المنزلي"],
    ]
    table = Table(1, "t", (0, 0, 100, 100), "", cells, 1, [], "t.csv", cell_spans=[[3, 1, 1, 3]])
    assert packed_body(cells[1:])
    page = Page(0, "", "extracted", [table])
    spans = [
        Mark(x, y, value, 8, 0, (x - 2, y - 2, x + 2, y + 2))
        for y, values in [(20, ("10", "20", "30")), (40, ("11", "21", "31")), (60, ("21", "41", "61"))]
        for x, value in zip((20, 40, 60), values, strict=True)
    ]
    monkeypatch.setattr("realsoft_pdf.statistical_panels.marks", lambda _: iter(spans))
    native = Mock()
    native.get_text.return_value = "مجموعة التجهيزات المنزلية"
    result = repair_native_label_spans(native, page)
    assert result.tables[0].cells[-1] == ["C", "21", "41", "61", "مجموعة التجهيزات المنزلية"]
    assert not result.tables[0].cell_spans
