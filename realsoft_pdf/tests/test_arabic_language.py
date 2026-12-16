"""Arabic search must leave evidence, numeric tokens and source anchors intact."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pymupdf
import pytest

from realsoft_pdf import Block, Library, Page, ParseResult, Table, normalize_for_search
from realsoft_pdf.arabic import decode_arabic_ctc
from realsoft_pdf.book import ParallelText, layout_items, search_key
from realsoft_pdf.extract import _flow_text, _ordered, _outside_table_lines
from realsoft_pdf.ligatures import _positioned_line
from realsoft_pdf.notes import attach_table_note_locators
from realsoft_pdf.rtl import visual_line


def test_normalize_for_lookup_only() -> None:
    raw = "إجمالـي الصَّادرات السِّلعية"
    assert _flow_text(raw) == "إجمالي الصَّادرات السِّلعية"
    assert normalize_for_search(raw) == "اجمالي الصادرات السلعية"
    value = "\u200fإجماليGDP٢٠٢٥\u200b−١٬٢٣٤٫٥٠٪، اﻷسعار"
    expected = "اجمالي gdp2025 -1,234.50%, الاسعار"
    assert normalize_for_search(value) == normalize_for_search(expected) == expected
    assert normalize_for_search("آثار ٱلإنتاج ۱۲۳ کميّة") == "اثار الانتاج 123 كمية"
    assert normalize_for_search("فتاة على") != normalize_for_search("فتاه علي")
    assert search_key("أ") != search_key("ا")


def test_search_keeps_original_spans_and_omits_withheld_evidence(tmp_path: Path) -> None:
    text = "إجمالي٢٠٢٥ بلغ ١٢٫٥ ر. ع. في مسقط. هل زاد؟"
    block = Block(1, "body", (10, 10, 100, 30), text, original_text="سطر خام")
    doc = ParseResult([Page(0, text, "extracted", [block], 120, 120)], 1)
    query = "اجمالي 2025 بلغ 12.5"
    assert doc.search(query) == [block]
    assert doc.window(query=query)["blocks"][0]["text"] == text
    export = tmp_path / "book"
    doc.save(export)
    (saved,) = json.loads((export / "blocks.json").read_text("utf8"))
    assert saved["original_text"] == "سطر خام"
    assert saved["normalized_text"] == normalize_for_search(text)
    assert ParseResult.load(export).search(query) == [block]
    evidence = doc.pre_ingest()
    (hit,) = evidence.search(query)
    assert hit["text"] == text[hit["start"] : hit["end"]]
    assert hit["normalized_text"] == normalize_for_search(text)
    assert "سطر خام" not in evidence.to_json()
    assert [s["text"] for s in evidence.sentences] == ["إجمالي٢٠٢٥ بلغ ١٢٫٥ ر. ع. في مسقط.", "هل زاد؟"]
    assert not evidence.search("ـَ") and not doc.search("ـَ")
    hit["requires_review"] = True
    assert not evidence.search(query)


def test_old_library_rekeys_without_source(tmp_path: Path) -> None:
    src = tmp_path / "book.txt"
    src.write_text("إجمالـي الصادرات −١٢٫٥٪", "utf8")
    path = tmp_path / "books.db"
    library = Library(path)
    library.index(src)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TABLE index_metadata")
        db.execute("UPDATE blocks SET normalized=?", (search_key(src.read_text("utf8")),))
        bundle = db.execute("SELECT bundle FROM documents").fetchone()
    src.rename(tmp_path / "moved.txt")
    upgraded = Library(path)
    (hit,) = upgraded.search("اجمالي الصادرات -12.5%")
    assert hit["text"] == "إجمالـي الصادرات −١٢٫٥٪"
    assert upgraded.get(hit["citation"]).search("اجمالي")
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT bundle FROM documents").fetchone() == bundle


def _physical(text: str, positions: list[int]) -> str:
    chars = [
        {"c": c, "origin": (x, 10), "bbox": (x, 0, x + 4, 10), "synthetic": False}
        for c, x in zip(text, positions, strict=True)
    ]
    return _positioned_line(text, chars, (1.0, 0.0), {})


def test_position_proof_for_dates_overprint_and_word_gaps() -> None:
    assert _physical(".202م4", [0, 16, 12, 8, 4, 20]) == "2024م."
    assert _physical("٢٠٢م٥", [12, 8, 4, 0, 16]) == "٢٠٢٥م"
    assert _physical("202م4", [12, 8, 4, 4, 16]) == "202م4"
    assert _physical("عمّان", [18, 12, 12, 6, 0]) == "عمّان"
    assert _physical("تمتحديث", [28, 24, 16, 12, 8, 4, 0]) == "تم تحديث"
    assert _physical("تمتم", [4, 0, 4, 0]) == "تم"
    assert _physical("تمتم", [12, 8, 4, 0]) == "تمتم"
    assert visual_line([(0, 5, "ب"), (2, 7, " "), (4, 9, "أ")], 10) == "أ ب"


@pytest.mark.parametrize("number", ["−١٢٫٥٪", "+12.50%", "-1,234.00%"])
def test_signed_percent_in_table_and_ocr(number: str) -> None:
    for visual in (number + " ةبسن", number + "ةبسن"):
        assert decode_arabic_ctc(visual) == "نسبة " + number
        assert visual_line([(i * 4, i * 4 + 4, c) for i, c in enumerate(visual)], 10) == "نسبة " + number


def test_mixed_label_keeps_english_phrase_intact() -> None:
    visual = "Oil, Gas & Mining نداعملا"
    expected = "المعادن Oil, Gas & Mining"
    assert decode_arabic_ctc(visual) == expected
    assert visual_line([(i * 4, i * 4 + 4, c) for i, c in enumerate(visual)], 10) == expected


def test_keep_source_for_joined_punctuation_but_exclude_table_lines() -> None:
    lines = [{"bbox": [0, 25, 80, 32]}, {"bbox": [2, 25, 4, 32]}]
    grid = (0, 0, 100, 20)
    tables = [{"textContent": "١٢٣", "locatorJson": {"bbox": grid}}]
    repaired = ["المصدر.\nSource.", ""]
    rotation = pymupdf.Matrix(1, 1)
    assert _outside_table_lines("", lines, tables, rotation, [grid], repaired) == (repaired[0], None)
    lines.insert(0, {"bbox": [5, 1, 12, 8]})
    text, reduced = _outside_table_lines("", lines, tables, rotation, [grid], ["١٢٣", *repaired])
    assert text == repaired[0] and reduced == [0, 25, 80, 32]


@pytest.mark.parametrize("rotated", [True, False])
def test_numbered_bilingual_heading_keeps_its_own_year(rotated: bool) -> None:
    rows = [["Age Group", "Total"], ["15 -19", "571"]]
    blocks = [
        Block(1, "ar", None, "3 - 4\nالمشتغلون", role="caption"),
        Block(1, "en", None, "Government workers\n2024", role="caption" if rotated else ""),
    ]
    if rotated:
        blocks += [
            Block(1, "margin", (2, 80, 18, 185), "الكتاب الإحصائي\n2025", role="header"),
            Block(1, "unit", (40, 90, 90, 105), "عدد\nNo."),
        ]
    blocks.append(Table(1, "grid", (25, 60, 180, 160), "", rows, 1, [], "t.csv"))
    result = ParseResult([Page(0, "", "extracted", blocks)]).pre_ingest()
    table = result.tables[0]
    assert table["caption_text"] == ["3 - 4\nالمشتغلون", "Government workers\n2024"]
    assert "margin" not in table["context_locators"]
    assert next(f for f in result.table_facts if f["value"] == "571")["year"] == 2024
    if rotated:
        assert table["unit_locator"] == "unit"


def test_off_center_columns_keep_headers_and_english_pairs() -> None:
    heading = Block(1, "title", (5, 0, 95, 8), "العنوان")
    blocks = [heading]
    for i, top in enumerate((15, 40)):
        blocks.append(Block(1, f"left{i}", (5, top, 58, top + 8), "English text."))
        blocks.append(Block(1, f"right{i}", (62, top, 95, top + 8), "النص العربي."))
    ordered = _ordered([(b.bbox, b.text, b) for b in blocks], 100)
    assert [b.locator for b in ordered] == ["title", "right0", "right1", "left0", "left1"]
    title, body = layout_items(Page(0, "", "extracted", ordered, 100, 100))
    assert title == heading and isinstance(body, ParallelText)
    assert body.rows == [("English text.", "النص العربي.", False)] * 2
    assert _ordered([(b.bbox, b.text, b) for b in blocks[:3]], 100) == blocks[:3]


@pytest.mark.parametrize("note", ["(١) مُلاحَظـة: البيانات أولية", "(*) المَصْدَر： الوزارة", "البيانات غير مُتاحة"])
def test_arabic_footnote_locator_stays_separate(note: str) -> None:
    table = {"locatorJson": {"bbox": [0, 10, 100, 80]}}
    block = {"locator": "source", "textContent": note, "locatorJson": {"bbox": [5, 84, 93, 90]}}
    attach_table_note_locators([table], [block], pymupdf.Matrix(1, 1))
    assert table["locatorJson"]["noteBlockLocators"] == ["source"]
    assert block["textContent"] == note
