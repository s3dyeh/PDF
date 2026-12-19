"""Regression cases for page review with native text and a two-colour legend."""

from unittest.mock import Mock

import pymupdf
import pytest

from realsoft_pdf import Page, ParseResult, Table
from realsoft_pdf.evidence_search import _matching_cells, _query
from realsoft_pdf.infographics import printed_comparisons
from realsoft_pdf.visual_pages import _panel_valid, apply_visual_page, confirm_visual_panels


def _legend(page: pymupdf.Page) -> tuple:
    colors = ((0, 0.6, 0.5), (0.2, 0.3, 0.7))
    for i, color in enumerate(colors):
        x = 210 + 80 * i
        page.insert_text((x, 45), str(2026 - i), color=color)
        page.draw_rect((x - 12, 37, x - 4, 45), color=None, fill=color)
    return colors


def test_departure_and_arrival_terms_stay_distinct() -> None:
    assert _query("المغادرون عبر الرحلات الدولية") == _query("غادرت عبر الرحلات الدولية")
    assert _query("المغادرون عبر الرحلات الدولية") != _query("القادمون عبر الرحلات الدولية")


def test_monthly_search_does_not_return_cumulative_total() -> None:
    row = {"section_path": [], "row_context": ["حتى نهاية شهر سبتمبر"]}
    facts = [{"embedding_text": "الزوار 2026", "year": 2026}]
    question = "الزوار خلال شهر سبتمبر 2026"
    assert not list(_matching_cells(row, facts, question, _query(question)))
    row["row_context"] = ["خلال شهر سبتمبر"]
    assert list(_matching_cells(row, facts, question, _query(question)))


def _card(page: pymupdf.Page) -> dict:
    later, earlier = _legend(page)
    page.insert_text((135, 100), "Inbound visitors")
    page.insert_text((100, 140), "1.80", color=later)
    page.insert_text((320, 140), "2.00", color=earlier)
    page.insert_text((180, 140), "10.0%")
    page.insert_text((165, 170), "Million Visitors")
    return {"task": "visual_page", "status": "candidate", "page": 1, "locator": "review",
            "result": {"panels": [{"title": "Inbound visitors", "bbox": [50, 180, 920, 640], "kind": "cards",
                                   "headers": ["Indicator", "Value", "Unit", "Period", "Comparison"],
                                   "rows": [["Inbound visitors", "1.80", "Million Visitors", "2026",
                                             "2025: 2.00 Million Visitors; ↓ 10.0%"]]}]}}


def _native() -> Table:
    return Table(1, "original", (25, 70, 470, 195), "Local", [["Year", "Visitors"], ["2026", "1.80"],
                 ["2025", "2.00"]], 1, [["Year"], ["Visitors"]], "original.csv")


def test_card_values_keep_scale_sign_year_and_raw_evidence_without_second_request() -> None:
    with pymupdf.open() as pdf:
        native = pdf.new_page(width=500, height=330)
        page = Page(0, "Local", "extracted", [_native()])
        reader = Mock()
        review = confirm_visual_panels(native, page, _card(native), reader)
        reader.review_visual_page.assert_not_called()
        result, records = apply_visual_page(native, page, review)
    assert len(result.tables) == 1
    assert records[0]["original_blocks"][0]["cells"] == _native().cells
    assert "↓" in records[0]["result"]["panels"][0]["rows"][0][-1]
    doc = ParseResult([result], 1, vision_reviews=tuple(records))
    facts = doc.render("pre_ingestion_clean")["table_facts"]
    assert [(f.get("year"), f["numeric_value"], f["scale"]) for f in facts] == [
        (2026, "1.80", 1000000), (2025, "2.00", 1000000), (None, "-10.0", 1)
    ]


@pytest.mark.parametrize("wrong", ["↑ 10.0%", "↓ 99.0%"])
def test_bad_change_does_not_quarantine_verified_years(wrong: str) -> None:
    with pymupdf.open() as pdf:
        native = pdf.new_page(width=500, height=330)
        record = _card(native)
        record["result"]["panels"][0]["rows"][0][-1] = "2025: 2.00; " + wrong
        result, reviews = apply_visual_page(native, Page(0, "", "extracted", []), record)
    assert result.tables[0].cells[1][1:] == ["1.80", "2.00", ""]
    assert reviews[0]["pending_cells"] == [{"panel": 0, "row": 1, "column": 3, "value": wrong}]
    assert result.processing["visual_page_review"]["required"]


def test_conflicting_legend_cannot_overwrite_native_table_even_with_confirmation() -> None:
    with pymupdf.open() as pdf:
        native = pdf.new_page(width=500, height=330)
        record = _card(native)
        row = record["result"]["panels"][0]["rows"][0]
        row[1], row[-1] = "2.00", "2025: 1.80; ↑ 11.1%"
        record["confirmed_panels"] = [0]
        result, audit = apply_visual_page(native, Page(0, "Local", "extracted", [_native()]), record)
    assert audit[0]["approved_panels"] == []
    assert [t for t in result.tables if not t.requires_review] == [_native()]


def test_retain_only_uncovered_local_value_when_comparison_is_wrong() -> None:
    with pymupdf.open() as pdf:
        native = pdf.new_page(width=500, height=330)
        record = _card(native)
        record["result"]["panels"][0]["rows"][0][-1] = "2025: 9.00; ↓ 10.0%"
        result, audit = apply_visual_page(native, Page(0, "Local", "extracted", [_native()]), record)
    assert audit[0]["retained_local_tables"] == ["original"]
    assert result.tables[1].cells[1:] == [["2026", ""], ["2025", "2.00"]]
    assert result.tables[0].cells[1][1:] == ["1.80", "", ""]


def test_missing_footnote_keeps_native_row_and_warning() -> None:
    with pymupdf.open() as pdf:
        native = pdf.new_page(width=500, height=330)
        native.draw_rect((20, 80, 350, 122), color=None, fill=(0.9, 0.9, 0.9))
        native.insert_text((55, 100), "North*")
        native.insert_text((200, 100), "6.0%")
        panel = {"kind": "chart", "title": "Occupancy 2026", "bbox": [20, 200, 800, 400],
                 "headers": ["Region", "Occupancy"], "rows": [["North*", "6.0%"]]}
        warning = ["Footnote for * not visible"]
        record = {"status": "partial", "result": {"panels": [panel], "uncertain": warning}}
        result, audit = apply_visual_page(native, Page(0, "", "extracted", []), record)
    assert not result.tables[0].requires_review
    assert result.processing["visual_page_review"]["warnings"] == warning
    assert audit[0]["requires_review"]


def test_two_flag_labels_before_bars_share_neither_label_nor_value() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=620, height=310)
        colors = _legend(page)
        for x, label, values in [(120, "First", ["120", "100"]), (395, "Second", ["240", "200"])]:
            page.insert_text((x - 95, 153), label)
            for i, color in enumerate(colors):
                y = 128 + 21 * i
                page.draw_rect((x, y, x + 100, y + 20), color=None, fill=color)
                page.insert_text((x + 22, y + 15), values[i], color=(1, 1, 1))
            page.insert_text((x + 102, 153), "20.0%")
        assert [(c.label, c.values[0]) for c in printed_comparisons(page)] == [("First", "120"), ("Second", "240")]


def test_untitled_row_labels_need_positioned_series_in_the_correct_order() -> None:
    with pymupdf.open() as pdf:
        native = pdf.new_page(width=420, height=300)
        native.draw_rect((15, 20, 400, 240), color=None, fill=(0.9, 0.9, 0.9))
        rows = [["Fish", "16.4%", "5.7%"], ["Vegetables", "-0.7%", "19.9%"]]
        headers = ["", "Previous", "Corresponding"]
        for i, row in enumerate([headers, *rows]):
            for x, text in zip((85, 190, 325), row, strict=True):
                if text:
                    native.insert_text((x - pymupdf.get_text_length(text) / 2, 50 + i * 65), text)
        panel = {"kind": "table", "title": "Food", "bbox": [20, 50, 980, 840], "headers": headers, "rows": rows}
        assert _panel_valid(panel)
        assert not _panel_valid({**panel, "headers": ["Food", "", "Corresponding"]})
        review = {"status": "candidate", "result": {"panels": [panel]}}
        page = Page(0, "", "extracted", [])
        result, _ = apply_visual_page(native, page, review)
        assert result.tables[0].cells[0][0] == "Category" and headers[0] == ""
        assert not result.tables[0].requires_review
        rows[1][1:] = ["19.9%", "-0.7%"]
        swapped, _ = apply_visual_page(native, page, review)
        assert swapped.tables[0].requires_review
