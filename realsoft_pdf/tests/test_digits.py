"""Retrieval uses ASCII numerals while citations still address the original text."""

import re
from importlib.resources import files
from pathlib import Path

import pymupdf
import pytest

from realsoft_pdf import Block, Page, ParseResult, Table, normalize_digits, parse
from realsoft_pdf.analytics import _period
from realsoft_pdf.digits import number_text
from realsoft_pdf.ligatures import _positioned_numbers, numeric_words
from realsoft_pdf.rag_markdown import _separate
from realsoft_pdf.statistical_checks import literal_number, year

EASTERN = re.compile("[٠-٩۰-۹]")


def test_visible_replacement_excludes_a_covered_percentage(tmp_path: Path) -> None:
    path = tmp_path / "overprinted-percentages.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((100, 100), "13.1%", fontsize=21, color=(0, 0.7, 0.62))
        page.insert_text((100, 160), "25.2%", fontsize=21, color=(0, 0.7, 0.62))
        page.insert_text((24, 245), "Printed figures")
        page.draw_rect((90, 70, 175, 110), width=0, fill=(1, 1, 1))
        page.draw_rect((90, 132, 112, 170), width=0, fill=(1, 1, 1))
        page.insert_text((94, 101), "40.3%", fontsize=25, color=(0.9, 0.3, 0.2))
        page.insert_text((94, 161), "29.8%", fontsize=25, color=(0.9, 0.3, 0.2))
        pdf.save(path)
    page = parse(path, ocr_mode="txt", image_analysis=False).pages[0]
    assert "13.1%" not in page.text
    assert all(value in page.text for value in ("25.2%", "40.3%", "29.8%"))
    assert page.processing["covered_percentages"] == 1


def test_digit_conversion_is_only_decimal_and_offset_preserving() -> None:
    raw = "٠١٢٣٤٥٦٧٨٩، ۰۱۲۳۴۵۶۷۸۹ | ٠٠7 | −١٬٢٣٤٫٥٠٪ | ٢٠٢٣⁽¹⁾ | Ⅳ²"
    expected = "0123456789، 0123456789 | 007 | −1٬234٫50٪ | 2023⁽¹⁾ | Ⅳ²"
    assert normalize_digits(raw) == expected
    assert normalize_digits(expected) == expected
    assert len(raw) == len(expected)
    assert number_text(raw) == expected.replace("−1٬234٫50٪", "-1,234.50%")
    assert number_text("شرق، غرب؟ % ٪ − ٫ ٬") == "شرق، غرب؟ % ٪ − ٫ ٬"
    assert literal_number("−١٬٢٣٤٫٥٠٪") == literal_number("-1,234.50%")
    assert literal_number("١٢٬٣٤") is None
    assert year("۲0٢٣⁽¹⁾") == 2023
    assert _period("Q٢ ٢٠٢٣") == ("quarter", "2023-Q2")
    assert _period("۲۰۲۳-٠٩") == ("month", "2023-09")


def test_digits_do_not_overwrite_raw_json_or_cross_a_custom_boundary() -> None:
    data = [["المدينة", "٢٠٢٢", "۲0٢٣"], ["حي ٠٧", "١٬٢٣٤٫٥٠", "١٬٣٣٤٫٥٠"], ["حي ١١", "۲۵", "٣٦"]]
    intro = "النمو ١٢٫٥٪ عام ٢٠٢٣."
    table = Table(1, "t", None, "", data, 1, [], "grid.csv")
    doc = ParseResult([Page(0, "", "extracted", [Block(1, "p", None, intro), table])])
    ev = doc.pre_ingest()
    fact = next(f for f in ev.table_facts if f["value"] == "١٬٢٣٤٫٥٠")
    assert fact["ascii_value"] == "1,234.50" and fact["numeric_value"] == "1234.50"
    assert ev.tables[0]["cells"] == data and table.cells[1][0] == "حي ٠٧"
    assert ev.sentences[0]["text"] == intro
    assert ev.search("٢٠٢٣") == ev.search("2023") == ev.search("۲۰۲۳")
    assert ev.search_facts("حي ٠٧ ٢٠٢٢") == ev.search_facts("حي 07 2022") == [fact]
    assert doc.search("١٬٢٣٤٫٥٠") == doc.search("1,234.50")
    for records in (ev.table_facts, ev.chunks, ev.passages):
        assert all(not EASTERN.search(r.get("embedding_text", "")) for r in records)
    measure = ev.analytics["measures"][0]["id"]
    result = ev.compare(measure, by="year", baseline="٢٠٢٢", filters={"المدينة": "حي ۰۷"})
    assert result == ev.compare(measure, by="year", baseline=2022, filters={"المدينة": "حي 07"})
    assert result[0]["rows"][1]["difference"] == "100.00"
    for md in (doc.markdown(), doc.render("markdown"), ev.rag_markdown(), doc.render("rag_md", detailed=False)):
        assert "1,234.50" in md and "2023" in md and not EASTERN.search(md)
    assert _separate(["١٢٣", "٤٥٦"], "123").count("\n123\n") == 1
    assert _separate(["١٢٣", "٤٥٦"], "٠٠٠") == "123\n\n٠٠٠\n\n456\n"


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_real_pdf_digits_follow_printed_positions(angle: int) -> None:
    samples = ["٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹", "٢٠٢٣", "−١٬٢٣٤٫٥٠٪", "٠٠٧", "٣١/١٢/٢٠٢٣"]
    font = files("realsoft_pdf").joinpath("Amiri-Regular.ttf").read_bytes()
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_font(fontname="F1Amiri", fontbuffer=font)
        for i, value in enumerate(samples):
            page.insert_text((70, 70 + i * 60), value, fontname="F1Amiri", fontsize=20)
        page.set_rotation(angle)
        words = [w[4] for w in numeric_words(page)]
        assert "٢٠٢٣" in words and "١٬٢٣٤٫٥٠٪" in "".join(words)
        source = pdf.tobytes()
    doc = parse(source, file_suffix="pdf", ocr_mode="txt")
    md = doc.markdown()
    assert not EASTERN.search(md)
    for s in samples:
        assert number_text(s) in md
    assert "3202" not in md
    assert doc.search("٢٠٢٣") == doc.search("2023") != []


def test_do_not_guess_at_ambiguous_glyph_positions() -> None:
    def positioned(text: str, xs: list[int]) -> str:
        glyphs = [{"origin": (x, 0), "c": c, "synthetic": False} for x, c in zip(xs, text, strict=True)]
        return _positioned_numbers(text, glyphs, (1, 0))

    assert positioned("٢٠٢٣", [0, 1, 2, 3]) == "٢٠٢٣"
    assert positioned("٣٢٠٢", [3, 2, 1, 0]) == "٢٠٢٣"
    assert positioned("٣٢٠٢", [3, 2, 2, 0]) == "٣٢٠٢"
    assert positioned("٣٢ ٤١", [4, 3, 2, 1, 0]) == "٢٣ ١٤"
