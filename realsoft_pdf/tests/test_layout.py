from __future__ import annotations

import asyncio
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pymupdf
import pytest

from realsoft_pdf import Block, Table, parse, parse_async
from realsoft_pdf.__main__ import main
from realsoft_pdf.engine import _page_result, _recover_grids
from realsoft_pdf.extract import _ordered, _unit
from realsoft_pdf.layout import Region
from realsoft_pdf.ocr import ArabicOCR


@pytest.fixture
def sample(tmp_path: Path) -> Path:
    path = tmp_path / "sample.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=500)
        page.insert_text((50, 45), "Annual measurements")
        for y in (70, 95, 120, 145):
            page.draw_line((50, y), (350, y))
        for x in (50, 200, 350):
            page.draw_line((x, 70), (x, 145))
        for i, (name, value) in enumerate([("City", "2024"), ("Ibra", "32.6"), ("Salalah", "0")]):
            page.insert_text((55, 87 + i * 25), name)
            page.insert_text((205, 87 + i * 25), value)
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 50), False)
        pix.clear_with(80)
        xref = page.insert_image((60, 170, 160, 220), pixmap=pix)
        page.insert_image((60, 240, 160, 290), xref=xref)
        page.insert_text((50, 380), "Closing paragraph")
        page = doc.new_page(width=400, height=500)
        page.insert_image((60, 170, 160, 220), xref=xref)
        page.set_rotation(90)
        doc.new_page()
        doc.save(path)
    return path


def test_order_and_portable_assets(sample: Path, tmp_path: Path) -> None:
    result = parse(sample, page_range="r3-r1,2", ocr_mode="txt")
    assert [p.page_idx for p in result.pages] == [0, 1, 2]
    assert [b.kind for b in result.pages[0].blocks] == ["text", "table", "image", "image", "text"]
    assert result.pages[2].blocks == []
    assert len(result.images) == 3
    assert result.images[0].data == result.images[1].data
    assert result.images[2].bbox == (280, 60, 330, 160)
    assert result.images[2].height == 2 * result.images[2].width
    assert "<!-- page 3 -->" in result.markdown(add_markers=True)
    (table,) = result.tables
    assert table.cells[-1] == ["Salalah", "0"]
    assert table.preview.startswith(b"\x89PNG")
    assert result.markdown().count("Salalah") == 1
    root = tmp_path / "export"
    result.save(root)
    with pytest.raises(FileExistsError):
        result.save(root)
    with (root / "tables" / table.filename).open(encoding="utf-8-sig", newline="") as f:
        assert list(csv.reader(f)) == table.cells
    middle = json.loads((root / "middle_json.json").read_text("utf8"))
    assert middle == result.middle_json and middle["is_full_document"]
    assert middle["pages"][0]["blocks"][1]["content"][0]["type"] == "table_body"
    structured = result.structured_content()
    assert "schema" not in structured
    for page in structured["pages"]:
        for block in page["blocks"]:
            assert all(0 <= x <= 1 for x in block["bbox"])
            if block["type"] in {"image", "table"}:
                assert (root / block["image_source"]).is_file()
    writer = Mock()
    result.save(writer)
    assert dict(call.args for call in writer.write.call_args_list) == {
        f.relative_to(root).as_posix(): f.read_bytes() for f in root.rglob("*") if f.is_file()
    }


def test_export_text_only(sample: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dest = tmp_path / "text"
    monkeypatch.setattr(
        sys,
        "argv",
        ["realsoft-pdf", "export", str(sample), str(dest), "--pages", "1", "--no-images", "--ocr-mode", "txt"],
    )
    main()
    result = asyncio.run(parse_async(sample, page_range="1", image_analysis=False, ocr_mode="txt"))
    assert not (dest / "images").exists()
    assert (dest / "middle_json.json").read_text("utf8") == result.to_json()
    assert not result.middle_json["is_full_document"]
    assert result.tier == "auto"
    plan = result.pages[0].processing
    assert plan["tier_path"] == ["flash"] and plan["layout_unavailable"] and not plan["layout"]
    quick = parse(sample, tier="flash")
    assert quick.tier == "flash" and not any(p.processing["layout"] for p in quick.pages)
    with pytest.raises(ValueError, match="layout.onnx"):
        parse(sample, tier="flash", layout_pages="all")
    with pytest.raises(ValueError, match="layout.onnx"):
        parse(sample, tier="basic", layout_pages="all")


def test_table_annotations_keep_their_own_boxes(sample: Path) -> None:
    result = parse(sample, page_range="1", image_analysis=False, ocr_mode="txt")
    heading, table, note = result.pages[0].blocks
    result.pages[0].blocks[:] = [replace(heading, role="caption"), table, replace(note, role="footnote")]
    (visual,) = result.to_dict()["pages"][0]["blocks"]
    assert [child["type"] for child in visual["content"]] == ["table_caption", "table_body", "table_footnote"]
    (rendered,) = result.structured_content()["pages"][0]["blocks"]
    assert rendered["captions"][0]["content"] == heading.text
    assert rendered["footnotes"][0]["content"] == note.text
    assert rendered["captions"][0]["bbox"] != rendered["bbox"]


def test_visual_group_and_model_order(sample: Path) -> None:
    with pymupdf.open(sample) as doc:
        box = pymupdf.Rect(50, 165, 170, 300)
        regions = [Region("image", box, 0.97), Region("text", pymupdf.Rect(50, 30, 170, 48), 0.96)]
        units = [
            _unit("a", "a", "Heading", extraction_method="pymupdf", page=1, bounds=[50, 30, 170, 48]),
            _unit("b", "b", "Label", extraction_method="pymupdf", page=1, bounds=[65, 175, 120, 192]),
        ]
        page = _page_result(doc[0], units, "extracted", True, regions)
        assert [b.kind for b in page.blocks] == ["image", "text"]
        assert page.images[0].text == "Label" and "Label" in page.markdown()
        assert "![" not in page.markdown()
        assert page.images[0].bbox == tuple(box)


def test_grid_requires_consistent_columns(sample: Path) -> None:
    with pymupdf.open(sample) as doc:
        blocks = [
            Block(1, str(i), (x, y, x + 40, y + 10), str(i))
            for i, (x, y) in enumerate((x, y) for y in (74, 99, 124) for x in (60, 210))
        ]
        regions = [Region("table", pymupdf.Rect(50, 70, 350, 145), 0.99)]
        (table,) = _recover_grids(doc[0], blocks, regions, True)
        assert isinstance(table, Table) and table.cells == [["0", "1"], ["2", "3"], ["4", "5"]]
        assert _recover_grids(doc[0], blocks[:-1], regions, False) == blocks[:-1]


def test_rtl_columns_do_not_cross_a_full_width_table() -> None:
    items = [((x, y, x + 30, y + 8), "عربي", (x, y)) for y in (10, 30, 80, 100) for x in (5, 65)]
    items.append(((5, 50, 95, 65), "", "table"))
    assert _ordered(items[:4], 100, keep_model_order=True) == [(65, 10), (65, 30), (5, 10), (5, 30)]
    assert _ordered(items, 100) == [
        (65, 10),
        (65, 30),
        (5, 10),
        (5, 30),
        "table",
        (65, 80),
        (65, 100),
        (5, 80),
        (5, 100),
    ]


def test_sideways_table_and_uncertain_digits(tmp_path: Path) -> None:
    path = tmp_path / "turned.pdf"
    rows = [["Item", "Count", "Year"], ["One", "15", "2020"], ["Two", "16", "2021"], ["Three", "17", "2022"]]
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=500)
        for i, row in enumerate(rows):
            for j, cell in enumerate(row):
                page.insert_text((320 - 25 * i, 60 + 120 * j), cell, rotate=270)
        reader = object.__new__(ArabicOCR)
        reader._recognize = Mock(side_effect=[("10", 0.99), ("11", 0.99)])
        assert reader.read_cell(page, pymupdf.Rect(300, 60, 320, 90), 270) == ""
        doc.save(path)
    result = parse(path, ocr_mode="txt")
    (table,) = result.tables
    assert table.cells == rows
    assert len(result.pages[0].blocks) == 1
