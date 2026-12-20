from dataclasses import replace

import pymupdf
import pytest

from s3dyeh.pdf import Page, ParseResult, Table
from s3dyeh.table_color import inspect_colors, page_fills
from s3dyeh.table_sections import expand_table_cells, table_segments
from s3dyeh.table_structure import NativePage, repair_color_header


@pytest.mark.parametrize(
    "header,body,alternate,stub",
    [
        ((0.95, 0.86, 0.12), (0.90, 0.80, 0.67), (0.78, 0.67, 0.53), (0.40, 0.72, 0.70)),
        ((0.12, 0.52, 0.25), (0.70, 0.89, 0.72), (0.61, 0.82, 0.64), (0.94, 0.64, 0.29)),
        ((0.40, 0.25, 0.80), (0.20, 0.70, 0.86), (0.30, 0.76, 0.89), (0.90, 0.90, 0.90)),
    ],
)
def test_palette_independent_header_boundary(header, body, alternate, stub):
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=300, height=250)
        page.draw_rect((20, 20, 280, 60), color=None, fill=header)
        for x, y, text in ((25, 35, "Item"), (125, 35, "Years"), (125, 53, "2024"), (210, 53, "2025")):
            page.insert_text((x, y), text, fontsize=10)
        cells = [["Item", "Years", ""], ["", "2024", "2025"]]
        for i in range(5):
            top = 60 + 30 * i
            page.draw_rect((20, top, 110, top + 30), color=None, fill=stub)
            page.draw_rect((110, top, 280, top + 30), color=None, fill=body if i % 2 == 0 else alternate)
            row = [f"Item {chr(65 + i)}", str(10 + i), str(20 + i)]
            cells.append(row)
            for x, value in zip((25, 125, 210), row, strict=True):
                page.insert_text((x, top + 19), value, fontsize=10)
        native = NativePage(page)
        evidence = inspect_colors(page_fills(page), native.words, (20, 20, 280, 210))
        assert evidence is not None
        assert evidence.body.y0 == pytest.approx(60)
        assert evidence.body.x0 == pytest.approx(110)
        assert evidence.left_stub and not evidence.right_stub
        assert evidence.header_top == pytest.approx(20)
        table = Table(
            1, "page:1:table:0", (20, 20, 280, 210), "", cells, 1, [["Item"], ["Years"], ["Years"]], "table.csv"
        )
        repaired = repair_color_header(table, native)
        assert repaired is not None and repaired.header_row_count == 2
        assert repaired.cells == cells
        assert repaired.column_header_paths[1] == ["Years", "2024"]
        assert repair_color_header(replace(table, header_row_count=3), native).header_row_count == 2


def test_table_sections_repeat_header_without_duplicating_source_data():
    cells = [
        ["Item", "Years", ""],
        ["", "2024", "2025"],
        ["Government schools", "", ""],
        ["Students", "10", "20"],
        ["Teachers", "2", "3"],
        ["Private schools", "", ""],
        ["Students", "90", "80"],
        ["Teachers", "9", "8"],
        ["Other schools", "", ""],
        ["Students", "1", "7"],
    ]
    spans = [[0, 1, 1, 2]]
    paths = [["Item"], ["Years", "2024"], ["Years", "2025"]]
    sections = table_segments(cells, 2, spans, paths)
    assert [s["sectionRows"] for s in sections] == [[2], [5], [8]]
    assert all(s["cells"][:2] == [["Item","Years","Years"],cells[1]] and s["cellSpans"] == spans for s in sections)
    assert [r for s in sections for r in s["sourceRows"][2:]] == list(range(2, len(cells)))
    assert all(s["sourceCells"] == [cells[r] for r in s["sourceRows"]] for s in sections)
    blocked = table_segments(cells, 2, spans + [[4, 0, 2, 1]], paths)
    assert [s["sourceRowStart"] for s in blocked] == [2, 8]
    table = Table(1, "t", None, "", cells, 2, paths, "t.csv", cell_spans=spans)
    evidence = ParseResult([Page(0, "", "extracted", [table])]).pre_ingest()
    assert evidence.tables[0]["tableSegments"] == sections
    passages = {p["id"]: p for p in evidence.passages}
    linked = [c for c in evidence.chunks if c.get("table_segment")]
    assert linked and {c["table_segment"]["index"] for c in linked} == {0, 1, 2}
    for chunk in linked:
        section = sections[chunk["table_segment"]["index"]]
        assert passages[chunk["passage_ids"][0]]["row"] in section["sourceRows"][2:]


def test_repeat_section_number_and_merged_description_for_each_year(tmp_path):
    cells = [
        ["H.S SECTIONS", "Amount", "Years", "القسم"],
        ["Section 8", "10", "2023", "القسم 8"],
        ["Raw hides & skins", "20", "2024", "الجلود والفراء ومصنوعاتها"],
        ["", "30", "2025⁽¹⁾", ""],
        ["Section 9", "40", "2023", "القسم 9"],
        ["Wood & articles", "50", "2024", "خشب ومصنوعات خشبية"],
        ["", "60", "2025⁽¹⁾", ""],
    ]
    spans = [[2,0,2,1],[2,3,2,1],[5,0,2,1],[5,3,2,1]]
    expanded,origins=expand_table_cells(cells,spans)
    for row in expanded[1:4]:
        assert row[3]=="القسم 8 : الجلود والفراء ومصنوعاتها"
        assert row[0]=="Section 8 : Raw hides & skins"
    for row in expanded[4:]:
        assert row[3]=="القسم 9 : خشب ومصنوعات خشبية"
    assert origins["1:3"]==[[1,3],[2,3]]
    assert cells[3][3]==""
    table=Table(1,"t",None,"",cells,1,[],"t.csv",cell_spans=spans)
    assert table.markdown().count("القسم 8 : الجلود والفراء ومصنوعاتها")==3
    assert table.to_dict()["expandedCells"]==expanded
    result=ParseResult([Page(0,"","extracted",[table])])
    export=tmp_path / "export"
    result.save(export)
    import csv
    with (export / "tables/t.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream))==expanded
    evidence=result.pre_ingest()
    rows={p["row"]:p for p in evidence.passages if "row" in p}
    assert all("القسم 8 : الجلود والفراء ومصنوعاتها" in rows[i]["text"] for i in range(1,4))


def test_expand_merges_repeats_codes_and_text_without_fabricating_values():
    cells=[["Code","Commodity","2023","2024"],["15","Metals","10","20"],["","","30","40"]]
    spans=[[1,0,2,1],[1,1,2,1]]
    expanded,origins=expand_table_cells(cells,spans)
    assert expanded[2]==["15","Metals","30","40"]
    assert origins=={"2:0":[[1,0]],"2:1":[[1,1]]}
    assert expand_table_cells(cells,[[1,0,2,2]])[0]==cells
