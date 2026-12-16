from __future__ import annotations

import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pymupdf
import pytest

from realsoft_pdf import Block, Page, ParseResult, Table, VisionReader, parse
from realsoft_pdf.__main__ import main
from realsoft_pdf.engine import _page_result
from realsoft_pdf.layout import Region
from realsoft_pdf.rtl import _rtl_word
from realsoft_pdf.vision import _cells, _unpack


def _part(n: int) -> Page:
    caption = Block(n, f"page:{n}:block:1", (10, 10, 230, 40), "المُحافـظات ٢٠٢٥")
    cells = [["Year", "الولاية"], [str(n), "مسقط" if n == 1 else "نزوى"]]
    table = Table(n, f"page:{n}:table:0", (20, 55, 260, 370), "sample", cells, 1, [], f"p{n}.csv")
    return Page(n - 1, "sample", "extracted", [caption, table], 280, 400, n + 5, ("الفصل الأول",))


def test_continuation_exports_without_moving_original_rows(tmp_path: Path) -> None:
    result = ParseResult([_part(1), _part(2), _part(3)], 3)
    (group,) = result.table_groups
    assert group.row_sources == [(1, 1), (1, 2), (2, 2), (3, 2)]
    assert result.markdown(join_tables=True).count("| Year |") == 1
    assert result.markdown().count("| Year |") == 3
    assert len(result.tables) == 3
    assert result.search("المحافظات 2025") == [p.blocks[0] for p in result.pages]
    assert result.read("page:2:table:0") is result.tables[1]
    with pytest.raises(KeyError):
        result.read("page:4:table:0")
    tmp_path = tmp_path / "book"
    result.save(tmp_path, join_tables=True)
    info = json.loads((tmp_path / "structured_content.json").read_text("utf8"))["extensions"]["realsoft_pdf"]
    assert info["coverage"][0]["printed_page"] == 6
    with (tmp_path / info["table_groups"][0]["csv_source"]).open(encoding="utf-8-sig", newline="") as f:
        assert list(csv.reader(f)) == group.combined().cells
    assert 'href="#p2"' in result.html()


def test_do_not_join_unrelated_or_damaged_tables() -> None:
    a, b = _part(1), _part(2)
    assert not ParseResult([a, _part(3)]).table_groups
    assert not ParseResult([a, replace(b, outline=("آخر",))]).table_groups
    b.blocks[-1] = replace(b.tables[0], requires_review=True)
    assert not ParseResult([a, b]).table_groups
    b = _part(2)
    b.blocks[0] = replace(b.blocks[0], text="Other title")
    assert not ParseResult([a, b]).table_groups


def test_html_and_cli_preserve_safe_display_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    page = _part(1)
    page.blocks.append(Block(1, "note", None, "<script>alert(1)</script>"))
    result = ParseResult([page], 1)
    assert "<script>" not in result.html()
    tmp_path = tmp_path / "book"
    result.save(tmp_path)
    monkeypatch.setattr(sys, "argv", ["realsoft-pdf", "read", str(tmp_path), "--search", "المحافظات 2025"])
    main()
    assert json.loads(capsys.readouterr().out)["blocks"][0]["locator"] == "page:1:block:1"


def test_equation_native_and_ranges_across_batches(tmp_path: Path) -> None:
    path = tmp_path / "math.pdf"
    with pymupdf.open() as doc:
        for n in range(4):
            doc.new_page().insert_text((70, 70), "E = mc²")
        doc.save(path)
    result = parse(path, batch_size=1, page_range="r1,1-3,2", ocr_mode="txt")
    assert [p.page_idx for p in result.pages] == list(range(4))
    assert len(result.formulas) == 4
    assert "mc^{2}" in result.markdown()
    assert not parse(path, formula_enable=False).formulas
    with pytest.raises(ValueError, match="batch_size"):
        parse(path, batch_size=0)


def test_visual_region_recognition_and_incomplete_output(tmp_path: Path) -> None:
    assert _unpack("<formula><loc_0>x^{2}</formula>", "formula") == "x^{2}"
    assert not _unpack("<formula>bad{</formula>", "formula")
    assert not _unpack("<formula>truncated", "formula")
    assert not _cells("<fcel>A<nl><fcel>B<fcel>C")
    with pytest.raises(ValueError, match="model.safetensors"):
        VisionReader(tmp_path)
    vision = Mock()
    vision.recognize.side_effect = [
        "<fcel>Year<fcel>Value<nl><fcel>2025<fcel>8<nl>",
        "a+b",
        "<fcel>Year<fcel>Value<nl><fcel>2022<fcel>3<nl>",
    ]
    with pymupdf.open() as doc:
        page = doc.new_page()
        regions = [
            Region("table", pymupdf.Rect(20, 20, 180, 100), 0.93),
            Region("display_formula", pymupdf.Rect(20, 140, 200, 170), 0.96),
            Region("chart", pymupdf.Rect(20, 220, 180, 340), 0.98),
        ]
        parsed = _page_result(page, [], "needs_ocr", True, regions, vision)
    res = ParseResult([parsed], 1)
    assert res.formulas[0].text == "a+b"
    assert res.tables[0].requires_review and res.tables[0].cells[-1] == ["2025", "8"]
    assert res.images[0].role == "chart"
    assert _cells(_unpack("<otsl><fcel>Year<fcel>Value<nl><fcel>2022<fcel>3<nl></otsl>", "chart"))[-1] == ["2022", "3"]
    tmp_path = tmp_path / "book"
    res.save(tmp_path)
    assert (tmp_path / "images" / res.formulas[0].filename).is_file()
    assert res.pages[0].status == "needs_ocr"


def test_native_image_input_and_no_network(tmp_path: Path) -> None:
    path = tmp_path / "scan.png"
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 48, 24), False)
    pix.clear_with(110)
    pix.save(path)
    res = parse(path, ocr_mode="txt")
    assert len(res.images) == 1 and len(res.pages) == 1
    assert _rtl_word([{"text": c} for c in "400-ىتح"]) == "حتى-400"


def test_vector_chart_uses_only_matching_printed_values() -> None:
    from realsoft_pdf.book import _chart_series

    with pymupdf.open() as doc:
        p = doc.new_page(width=420, height=300)
        for value in range(0, 101, 20):
            p.insert_text((14, 225 - value * 2), str(value), fontsize=10)
        years = ["2019", "2020", "2021", "2022"]
        values = [20, 38, 54, 92]
        for index, (year, v) in enumerate(zip(years, values, strict=True)):
            x = 95 + index * 80
            p.insert_text((x - 11, 246), year, fontsize=10)
            p.draw_rect((x - 12, 221 - v * 2, x + 12, 221), fill=(0, 0.2, 0.5))
        rows = [["Item", *years], ["Production", *map(str, values)]]
        table = Table(1, "page:1:table:0", None, "", rows, 1, [], "table.csv")
        recovered, refs = _chart_series(p, p.rect, [table])
        assert refs == [table.locator]
        assert recovered[-1] == ["2022", "92"]
        table.cells[-1][-1] = "61"
        assert _chart_series(p, p.rect, [table]) == ([], [])


def test_packed_numbers_follow_positions_instead_of_content_stream() -> None:
    from realsoft_pdf.tables import PdfGrid, _PositionedWord, align_statistical_bands

    edges = [0, 50, 100, 150, 200, 250]
    cells = [["Name", "2024", "2023", "2022", "البند"], ["A", "10 20", "", "", "أ"], ["B", "30 40 50 60", "", "", "ب"]]
    headers = tuple((x, 0, x + 50, 20) for x in edges[:-1])
    grid = PdfGrid((0, 0, 250, 60), (0, 20, 40), cells, headers, (headers, headers, headers))
    words = [_PositionedWord(75, 10, "2024")]
    for y, values in [(30, ["10", "20", "30"]), (50, ["40", "50", "60"])]:
        words.extend(_PositionedWord(75 + i * 50, y, v) for i, v in enumerate(values))
    unit = {"locator": "page:1:table:0", "locatorJson": {"cells": cells, "headerRowCount": 1}}
    result = align_statistical_bands([unit], [grid], words)
    assert result[0]["locatorJson"]["cells"][1:] == [["A", "10", "20", "30", "أ"], ["B", "40", "50", "60", "ب"]]


def test_repeated_margin_is_retained_once_as_metadata() -> None:
    from realsoft_pdf.book import mark_running_text

    pages = [_part(n) for n in range(1, 4)]
    for p in pages:
        p.blocks.insert(
            0, Block(p.page_idx + 1, f"page:{p.page_idx + 1}:top", (20, 1, 210, 9), f"Annual Report {p.page_idx + 1}")
        )
    result = ParseResult(mark_running_text(pages), 3)
    assert "Annual Report" not in result.markdown()
    assert "Annual Report" in result.markdown(add_markers=True)
    assert result.pages[-1].blocks[0].role == "header"
