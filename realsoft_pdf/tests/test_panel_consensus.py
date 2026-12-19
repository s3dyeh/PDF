"""End-to-end checks for ruled panels, abstention and source provenance."""

from collections.abc import Iterator
from dataclasses import replace

import pymupdf
import pytest

from realsoft_pdf import Image, Page, ParseResult, PreIngestionDocument, Table
from realsoft_pdf import panel_recovery as recovery
from realsoft_pdf.positioned_tables import packed_body
from realsoft_pdf.table_completeness import validate_page

Fragment = tuple[pymupdf.Page, Page, list[list[str]]]


@pytest.fixture
def fragment() -> Iterator[Fragment]:
    with pymupdf.open() as doc:
        page = doc.new_page(width=380, height=215)
        rows = [
            ["Region", "%", "2024", "%", "2023", "Area"],
            ["East", "40", "120", "35", "105", "E"],
            ["West", "35", "105", "40", "120", "W"],
            ["North", "25", "75", "25", "75", "N"],
        ]
        for r, row in enumerate(rows):
            y = 20 + r * 30
            for start, end in [(20, 75), (75, 295), (295, 350)]:
                page.draw_rect((start, y, end, y + 30), fill=(0.85, 0.9, 0.95), color=None)
            for c, s in enumerate(row):
                page.insert_text((27 + 55 * c, y + 18), s, fontsize=10)
        for x in (130, 185, 240):
            page.draw_line((x, 20), (x, 50))
        packed = [["Region %", "2024", "%", "2023", "Area"], *[[a + " " + b, *tail] for a, b, *tail in rows[1:]]]
        table = Table(1, "t", (20, 20, 350, 140), "raw", packed, 1, [[s] for s in packed[0]], "t.csv")
        yield page, Page(0, "raw", "extracted", [table]), rows


def test_consensus_recovers_shares_without_shifting_years(fragment: Fragment) -> None:
    native, original, rows = fragment
    result = validate_page(native, original, True)
    (table,) = result.tables
    assert table.cells == rows
    assert table.original_text == "raw" and table.preview.startswith(b"\x89PNG")
    assert len(table.value_boxes) == 12
    assert table.value_boxes["1:1"][0] < table.value_boxes["1:2"][0]
    assert recovery.recover_panels(native, result, False) is result
    ev = ParseResult([result], 1).pre_ingest()
    assert ev.tables[0]["percentage_pairs"] == [[1, 2], [3, 4]]
    assert len([f for f in ev.table_facts if "numeric_value" in f]) == 12


@pytest.mark.parametrize("mode", ["duplicate", "disagree", "missing", "cited", "ocr", "covered", "prior_conflict"])
def test_insufficient_evidence_leaves_the_matrix_intact(
    fragment: Fragment, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    native, original, _ = fragment
    if mode in {"duplicate", "disagree", "missing"}:
        words = recovery._cross_read(native, pymupdf.Matrix(1, 1))
        if mode == "duplicate":
            words.append(words[-1])
        elif mode == "disagree":
            words[-1] = replace(words[-1], text="777")
        else:
            words.pop()
        monkeypatch.setattr(recovery, "_cross_read", lambda *args: words)
    if mode == "ocr":
        original = replace(original, status="ocr_extracted")
    if mode == "covered":
        native.draw_rect((75, 51, 128, 79), fill=(1, 1, 1), color=None)
    if mode == "prior_conflict":
        original.tables[0].cells[-1][1] = "888"
    assert (
        recovery.recover_panels(native, original, False, cited=frozenset({"t"} if mode == "cited" else ())) is original
    )


def test_ranges_at_edges_do_not_hide_packed_measurements() -> None:
    assert not packed_body([["15 - 19", "1", "2", "19 - 15"], ["20 - 24", "3", "4", "24 - 20"]])
    assert packed_body([["15 - 19", "1 2 3", "19 - 15"], ["20 - 24", "4 5 6", "24 - 20"]])


def test_mirrored_year_under_two_merged_titles() -> None:
    rows = [
        ["Product", "", "North", "South", "Category", ""],
        ["Rice", "2023", "1", "2", "2023", "R"],
        ["", "2024", "3", "4", "2024", ""],
        ["Beans", "2023", "5", "6", "2023", "B"],
        ["", "2024", "7", "8", "2024", ""],
    ]
    paths = [[v] for v in ("Product", "Product", "North", "South", "Category", "Category")]
    table = Table(
        1,
        "t",
        None,
        "raw",
        rows,
        1,
        paths,
        "t.csv",
        cell_spans=[[0, 0, 1, 2], [0, 4, 1, 2], [1, 0, 2, 1], [1, 5, 2, 1], [3, 0, 2, 1], [3, 5, 2, 1]],
    )

    def ingest() -> PreIngestionDocument:
        return ParseResult([Page(0, "raw", "extracted", [table])], 1).pre_ingest()

    ev = ingest()
    assert ev.tables[0]["label_columns"] == [0, 1, 4, 5]
    assert {f.get("year") for f in ev.table_facts if "numeric_value" in f} == {2023, 2024}
    rows[2][4] = "2025"
    assert "ambiguous_headers" in ingest().tables[0]["review_reasons"]


@pytest.mark.parametrize("mode", ["match", "duplicate", "conflict", "missing_side", "real_blank"])
def test_partial_repair_needs_one_confirmed_printed_row(mode: str) -> None:
    with pymupdf.open() as doc:
        native = doc.new_page(width=380, height=215)
        rows = [
            ["Item", "2024", "2023", "Type"],
            ["Alpha", "11", "", "First"],
            ["Beta", "12", "22", "Second"],
            ["Gamma", "13", "23", "Third"],
        ]
        for r, source in enumerate(rows):
            row = source.copy()
            if r == 1:
                row[2] = "21" if mode != "real_blank" else ""
                if mode == "conflict":
                    row[1] = "77"
                if mode == "missing_side":
                    row[-1] = "Different"
            if mode == "duplicate" and r == 2:
                row = ["Alpha", "11", "21", "First"]
            for a, b in [(20, 100), (100, 260), (260, 340)]:
                native.draw_rect((a, 20 + 30 * r, b, 50 + 30 * r), fill=(0.8, 0.9, 0.95), color=None)
            for c, v in enumerate(row):
                native.insert_text((35 + 80 * c, 38 + 30 * r), v, fontsize=10)
        for x in (100, 180, 260):
            native.draw_line((x, 20), (x, 50))
        t = Table(1, "t", (20, 20, 340, 140), "raw", rows, 1, [], "t.csv")
        pg = Page(0, "raw", "extracted", [t])
        out = recovery.recover_panels(native, pg, False)
        if mode != "match":
            assert out is pg
        else:
            assert out.tables[0].cells[1][2] == "21"
            assert pg.tables[0].cells[1][2] == ""
            assert out.processing["table_completeness"]["t"]["verified_repairs"]["1:2"]["bbox"][0] > 180


def test_map_callouts_are_not_numeric_column_titles() -> None:
    image = Image(1, "fig", None, "", "map.png", 300, 300, b"")
    tables = [Table(1, f"t{i}", None, "raw", [[str(i), "اسم"], ["5", "Place"]], 1, [], f"{i}.csv") for i in range(6)]
    pg = Page(0, "raw", "extracted", [image, *tables])
    result = ParseResult([pg], 1).pre_ingest()
    assert all("possible_figure_labels" in t["review_reasons"] for t in result.tables)
    assert not any("numeric_value" in f for f in result.table_facts)
    single = replace(pg, blocks=[image, tables[0]])
    assert "possible_figure_labels" not in ParseResult([single], 1).pre_ingest().tables[0]["review_reasons"]
