from __future__ import annotations

import pytest

from realsoft_pdf import Block
from realsoft_pdf.engine import _reading_flow
from realsoft_pdf.extract import _flow_text, _ordered
from realsoft_pdf.rtl import bidi_html, visual_line
from realsoft_pdf.tables import PdfGrid, _detached_values, _PositionedWord


@pytest.mark.parametrize(
    ("visual", "logical"),
    [
        ("م2025 ماع يف", "في عام 2025م"),
        ("تادراولل )C.I.F( فيس", "سيف (C.I.F) للواردات"),
        ("تارداصلل (F.O.B) بوف", "فوب (F.O.B) للصادرات"),
        ("تادراولا ةميق %24.7", "24.7% قيمة الواردات"),
        ("نط ١٢٣٬٤٥٦٫٧٨ ةميق", "قيمة ١٢٣٬٤٥٦٫٧٨ طن"),
        ("ةدحولا -1,234.50 ةميق", "قيمة -1,234.50 الوحدة"),
        ("ISO 9001:2015 رايعم", "معيار ISO 9001:2015"),
        ("Contd. 3 - 10 عبات", "تابع Contd. 3 - 10"),
        ("نط ABC-128 مقر", "رقم ABC-128 طن"),
        ("ةميقلا ١٢٫٥٪", "١٢٫٥٪ القيمة"),
        ("ضارتقالا )-( ضارقإلا )+( يفاص", "صافي (+) الإقراض (-) الاقتراض"),
    ],
)
def test_physical_order_preserves_ltr_groups(visual: str, logical: str) -> None:
    glyphs = [(i * 4, i * 4 + 4, c) for i, c in enumerate(visual)]
    assert visual_line(glyphs[::2] + glyphs[1::2], 10) == logical


def test_html_bidi_does_not_change_plain_content() -> None:
    from lxml import html

    text = "في 2025م بلغت 24.7% (C.I.F) <b> "
    markup = bidi_html(text)
    assert html.fragment_fromstring(markup, create_parent=True).text_content() == text
    assert '<bdi dir="ltr">24.7%</bdi>' in markup and "<b>" not in markup and "&lt;" in markup


def test_arabic_before_longer_english_with_narrow_gutter() -> None:
    items = [
        ((x, y, x + 48, y + 8), "عربي" if x > 50 else "Long English translation", (x, y))
        for y in (20, 5)
        for x in (1, 51)
    ]
    assert _ordered(items, 100, keep_model_order=True) == [(51, 5), (51, 20), (1, 5), (1, 20)]
    assert _flow_text(".%13.0") == "13.0%."
    a = Block(1, "first", (303, 125, 539, 186), "• نسبة الصادرات حوالي")
    b = Block(1, "second", (489, 183, 520, 201), "13.0%.")
    assert _reading_flow([a, b])[0].text == "• نسبة الصادرات حوالي 13.0%."


def test_split_header_percent_and_reject_ambiguous_band() -> None:
    header = [(0, 0, 40, 10), (40, 0, 60, 10), (60, 0, 80, 10), (80, 0, 100, 10), (100, 0, 140, 10)]
    h = PdfGrid((0, 0, 140, 10), (0,), [["Country %", "2025", "%", "2024", "الدولة"]], tuple(header), (tuple(header),))
    rows = tuple(((0, y, 30, y + 10), (30, y, 100, y + 10), (100, y, 140, y + 10)) for y in [20, 30, 40])
    b = PdfGrid((0, 20, 140, 50), (20, 30, 40), [["Asia", "30.4 123 25.1 100", "آسيا"] for _ in rows], rows[0], rows)
    words = [_PositionedWord(12, 5, "Country"), _PositionedWord(35, 5, "%")]
    words.extend(
        _PositionedWord(x, y, t)
        for x, t in [(35, "30.4"), (50, "123"), (70, "25.1"), (90, "100")]
        for y in (25, 35, 45)
    )
    result = _detached_values(0, [h, b], words)
    assert result and result.cells[0] == ["Country", "%", "2025", "%", "2024", "الدولة"]
    assert result.cells[1] == ["Asia", "30.4", "123", "25.1", "100", "آسيا"]
    assert _detached_values(0, [h, b], words[:-1]) is None
    assert _detached_values(0, [h, b], words + [words[-1]]) is None


@pytest.mark.parametrize("raw", ["2025(1)", "(1)2025", "2025¹", "⁽¹⁾2025", "2025 (١)", "2025⁽¹⁾"])
def test_year_footnote(raw: str) -> None:
    from realsoft_pdf.extract import _table_text

    assert _table_text(raw) == "2025⁽¹⁾"
    for label in ["2025", "2025.1", "ISO 2025(1)", "2025(1234)", "-1,234.5", "(1)"]:
        assert _table_text(label) == label


def test_parallel_markdown_preserves_gaps_and_escaping() -> None:
    from realsoft_pdf import Page, ParseResult
    from realsoft_pdf.book import ParallelText, layout_items

    blocks = [
        Block(4, str(i), (x, y, x + 48, y + 9), text)
        for i, (x, y, text) in enumerate(
            [
                (51, 5, "مقدمة الكتاب"),
                (51, 25, "في عام 2025م"),
                (51, 45, "بيانات إضافية"),
                (51, 65, "مثال | آخر"),
                (1, 5, "Introduction"),
                (1, 25, "In 2025"),
                (1, 65, "Example <tag>"),
            ]
        )
    ]
    page = Page(3, "", "extracted", blocks, 100, 100, printed_page=198)
    doc = ParseResult([page, Page(5, "", "blank")], 6)
    md = doc.markdown()
    assert "| Introduction | مقدمة الكتاب |" in md and "|  | بيانات إضافية |" in md
    assert "| Example &lt;tag&gt; | مثال \\| آخر |" in md
    assert (
        md.index("بداية الصفحة 4")
        < md.index("الرقم المطبوع 198")
        < md.index("نهاية الصفحة 4")
        < md.index("بداية الصفحة 6")
        < md.index("نهاية الصفحة 6")
    )
    assert "بداية الصفحة 5" not in md
    paired = list(layout_items(page))[0]
    assert isinstance(paired, ParallelText) and 'lang="ar" dir="rtl"' in paired.html()
    blocks[0:4] = [Block(4, "a", (51, 5, 99, 14), "Another line"), Block(4, "b", (51, 25, 99, 34), "Another item")]
    assert list(layout_items(page)) == blocks


@pytest.mark.parametrize("period", ["الفترة", "Period"])
def test_unused_card_fields_are_hidden_only_in_reading_views(period: str) -> None:
    from realsoft_pdf import Table

    headers = ["المؤشر", "القيمة", "الوحدة", period, "المقارنة"]
    rows = [headers, ["التضخم", "3.2", "%", "  ", "العام السابق"]]
    table = Table(2, "page:2:visual-panel:1", None, "", rows, 1, [[h] for h in headers], "rates.csv")
    assert table.markdown().splitlines() == [
        "| المؤشر | القيمة | الوحدة | المقارنة |",
        "| --- | --- | --- | --- |",
        "| التضخم | 3.2 | % | العام السابق |",
    ]
    assert period not in table.html() and table.html().count("<td") == 8
    assert table.to_dict()["cells"][0][3] == period and table.cells[1][4] == "العام السابق"
    rows.append(["النقل", "0", "%", "يوليو 2026", ""])
    assert period in table.markdown() and period in table.html()
    assert "| النقل | 0 | % | يوليو 2026 |  |" in table.markdown()


def test_chart_markdown_with_and_without_assets() -> None:
    from realsoft_pdf import Image, Page, ParseResult

    chart = Image(
        1,
        "test",
        None,
        "الصادرات\nExports\n2025",
        "example.png",
        100,
        60,
        b"abc",
        role="chart",
        visual_rows=[["العام", "القيمة"], ["2025", "30.4%"]],
    )
    doc = ParseResult([Page(0, "", "extracted", [chart])], 1)
    md = doc.render("md")
    assert "### الصادرات · 2025" in md and "| 2025 | 30.4% |" in md
    assert md == doc.markdown() == doc.render("markdown")
    assert "![" not in md and "data:image" not in md and "images/example.png" not in md
    embedded = doc.render("md", embed_images=True)
    assert "![رسم بياني · صفحة 1][figure-1]" in embedded and "[figure-1]: data:image/png;base64,YWJj" in embedded
    assert "(assets/images/example.png)" in doc.render("markdown", asset_base_url="assets")
    assert "نهاية الصفحة 1" in md


def test_image_free_markdown_keeps_extracted_content_and_separate_zip_assets() -> None:
    from io import BytesIO
    from zipfile import ZipFile

    from realsoft_pdf import Formula, Image, Page, ParseResult

    blocks = [
        Image(1, "preview", None, "", "preview.jpg", 50, 50, b"abc", role="page_preview"),
        Image(1, "scan", None, "مسقط ٣٫٤٪", "scan.png", 40, 40, b"xyz"),
        Image(1, "cards", None, "", "cards.png", 40, 40, b"xyz", role="infographic",
              visual_rows=[["Region", "Rate"], ["Dhofar", "2.1%"]]),
        Formula(1, "missing", None, "", "missing.png", b"image"),
        Formula(1, "formula", None, "x + y"),
    ]
    doc = ParseResult([Page(0, "", "extracted", blocks)], 1)
    md = doc.render("markdown")
    assert "مسقط 3.4%" in md and "| Dhofar | 2.1% |" in md and "$$\nx + y\n$$" in md
    assert all(token not in md for token in ("![", "images/", "data:image", "<img", "base64,"))
    with ZipFile(BytesIO(doc.render("zip"))) as archive:
        assert archive.read("markdown.md").decode() == md
        assert archive.read("images/preview.jpg") == b"abc"
        assert archive.read("images/missing.png") == b"image"
        assert "images/scan.png" in archive.read("book.html").decode()


def test_split_note_text() -> None:
    assert _flow_text("(¹ Provisional) figures") == "⁽¹⁾ Provisional figures"
    assert (
        _flow_text("ملاحظة\nNote:- Values.\n-:\nالقيم تشير إلى\n(دائن)\nوالأخرى إلى\n(مدين)")
        == "ملاحظة: القيم تشير إلى (دائن) والأخرى إلى (مدين)\nNote:- Values."
    )


def test_shared_joining_forms_require_arabic_subset() -> None:
    from realsoft_pdf.arabic_copy import _repair_cmap

    subset = b"6 beginbfchar\n<01><0627>\n<02><0644>\n<03><FE94>\n<04><FBFE>\n<05><FBFF>\n<06><FBAD>\nendbfchar"
    normalized, count = _repair_cmap(subset)
    assert count == 3 and b"<04><FEF3>" in normalized and b"<05><FEF4>" in normalized and b"<06><FEEC>" in normalized
    assert _repair_cmap(normalized) == (normalized, 0)
    assert _repair_cmap(subset, for_reader=True) == (subset, 0)
    for replacement in (b"06CC", b"06A9", b"FBFC", b"06BE", b"FE92"):
        other = subset.replace(b"FE94", replacement)
        assert _repair_cmap(other) == (other, 0)
    mixed = subset + b"\n1 beginbfchar\n<07><06CC>\nendbfchar"
    assert _repair_cmap(mixed) == (mixed, 0)


def test_overlapping_arabic_marks_follow_the_base() -> None:
    glyphs = [(0, 4, "ف"), (4, 6, "ل"), (6.1, 6.1, "ُ"), (6, 10, "س"), (10, 12, "ل"), (12, 15, "ا")]
    assert visual_line(glyphs, 10) == "السُلف"
    assert visual_line([(0, 4, "د"), (5, 9, "ع"), (7, 7, "َ")], 10) == "عَد"


def test_positioned_noon_preserves_other_hamzas() -> None:
    from realsoft_pdf.ligatures import _positioned_line, _restore_span

    chars = [
        dict(c=c, origin=(x, 0), bbox=(x, 0, x + w, 10), synthetic=False)
        for c, x, w in [("م", 12, 4), ("ا", 8, 4), ("ئ", 4, 4), (" ", 6, 0), ("ي", 5, 0)]
    ]
    mapping = {("ئ", (4, 0)): "ن"}
    assert _positioned_line("مائ ي", chars, (1, 0), mapping) == "ماني"
    assert _restore_span(chars, {}) == "مائ ي"
    assert _restore_span(chars, {("ئ", (9, 0)): "ن"}) == "مائ ي"


def test_units_and_bilingual_row_numbers() -> None:
    from realsoft_pdf.rtl import _logical_line, align_row_number

    glyphs = [
        dict(x0=i * 4, x1=i * 4 + 4, top=10, bottom=18, doctop=10, text=c, upright=True, size=8)
        for i, c in enumerate(")MWH(")
    ]
    assert _logical_line(glyphs) == "(MWH)"
    row = ["1 - Goods and services", "-145.7", "-1 السلع والخدمات"]
    align_row_number(row)
    assert row == ["1 - Goods and services", "-145.7", "1 - السلع والخدمات"]
    negative = ["Temperature", "-1 درجة"]
    align_row_number(negative)
    assert negative[-1] == "-1 درجة"
