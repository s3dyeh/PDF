"""Regressions for detached numerical bodies and multi-level statistical evidence."""

from __future__ import annotations

import pytest

from s3dyeh import Block, Image, Page, ParseResult, Table
from s3dyeh.tables import PdfGrid, _PositionedWord, repair_statistical_grids


@pytest.mark.parametrize("conflict", [None, "heading", "value", "row"])
def test_rejoins_rotated_header_and_parallel_label_axes(conflict: str | None) -> None:
    header_boxes = tuple((x, 0, x + 40, 20) for x in (40, 80, 120))
    header = PdfGrid(
        (40, 0, 160, 20), (0,), [["latoT الجملة", "rebmeceD ديسمبر", "yraunaJ يناير"]],
        header_boxes, (header_boxes,),
    )
    ys = (30, 50, 70, 90)
    body_boxes = tuple(((40, y, 160, y + 20),) for y in ys)
    panel = PdfGrid((40, 30, 160, 110), ys, [[""], ["7 3 4"], ["9 5 4"], ["6 2 4"]], body_boxes[0], body_boxes)
    left = PdfGrid((0, 30, 36, 110), ys, [["Group"], ["First"], ["Second"], ["Third"]])
    right = PdfGrid((164, 30, 200, 110), (30, 50, 72, 90) if conflict == "row" else ys,
                    [["الفئة"], ["أ"], ["ب"], ["ج"]])
    word = _PositionedWord
    words = [
        word(18, 10, "Item"), word(182, 10, "البيان"),
        word(53, 10, "Count" if conflict == "heading" else "Total"), word(68, 10, "الجملة"),
        word(93, 10, "December"), word(108, 10, "ديسمبر"),
        word(133, 10, "January"), word(148, 10, "يناير"),
    ]
    for y, values in zip(ys[1:], ("7 3 4", "9 5 4", "6 2 4"), strict=True):
        words.extend(word(x, y + 10, v) for x, v in zip((60, 100, 140), values.split(), strict=True))
    if conflict == "value":
        words.pop()

    repairs = repair_statistical_grids(None, (0, 0), [header, left, panel, right], positioned_words=words)
    if conflict:
        assert not repairs
        return
    (fixed,) = repairs
    assert fixed.grid_indices == (0, 1, 2, 3)
    assert fixed.cells == [
        ["Item", "Total الجملة", "December ديسمبر", "January يناير", "البيان"],
        ["Group", "", "", "", "الفئة"],
        ["First", "7", "3", "4", "أ"],
        ["Second", "9", "5", "4", "ب"],
        ["Third", "6", "2", "4", "ج"],
    ]
    assert fixed.coverage_bounds == ((0, 0, 200, 20), (0, 30, 200, 110))


def _split(*, left_label: bool, mismatch: bool = False) -> list:
    x = 50 if left_label else 0
    bounds = tuple((j, 0, j + 50, 20) for j in range(0, x + 200, 50))
    labels = (["Age"] if left_label else []) + ["Total", "Female", "Male", "العمر"]
    top = PdfGrid((0, 0, x + 200, 20), (0,), [labels], bounds, (bounds,))
    body = []
    boxes = []
    words = []
    for i in range(3):
        y = 30 + 20 * i
        body.append((["A"] if left_label else []) + ["7 3 4", "أ"])
        boxes.append(
            tuple(
                ([(0, y, x, y + 20)] if left_label else []) + [(x, y, x + 150, y + 20), (x + 150, y, x + 200, y + 20)]
            )
        )
        # PDF stream order need not match the order of the printed columns.
        for col, value in [(2, "4"), (0, "7"), (1, "9" if mismatch and i == 1 else "3")]:
            words.append(_PositionedWord(x + 25 + 50 * col, y + 10, value))
    grid = PdfGrid((0, 30, x + 200, 90), (30, 50, 70), body, boxes[0], tuple(boxes))
    return repair_statistical_grids(None, (0, 0), [top, grid], positioned_words=words)


@pytest.mark.parametrize("left_label", [True, False])
def test_detached_header_without_year_requires_agreeing_native_numbers(left_label: bool) -> None:
    repairs = _split(left_label=left_label)
    assert len(repairs) == 1
    assert repairs[0].grid_indices == (0, 1)
    assert repairs[0].cells[1][-4:] == ["7", "3", "4", "أ"]
    assert not _split(left_label=left_label, mismatch=True)


def _evidence(rows: list[list[str]], spans: list[list[int]]) -> dict:
    table = Table(1, "table", None, "", rows, 1, [], "table.csv", cell_spans=spans)
    return ParseResult([Page(0, "", "extracted", [table])]).pre_ingest().to_dict()


def test_full_width_titles_and_notes_are_not_column_names_or_values() -> None:
    data = _evidence(
        [
            ["Number of licences", "", ""],
            ["District", "Total", "Muscat"],
            ["No.", "", ""],
            ["Fishing", "18", "7"],
            ["Boats", "12", "5"],
            ["Source: fisheries", "", ""],
        ],
        [[0, 0, 1, 3], [2, 0, 1, 3], [5, 0, 1, 3]],
    )
    table = data["tables"][0]
    assert not table["requires_review"]
    assert table["column_paths"] == [["District"], ["Total"], ["Muscat"]]
    assert {f["row"] for f in data["table_facts"]} == {3, 4}
    assert "Number of licences" in data["passages"][0]["text"]
    assert "Source: fisheries" in table["cells"][-1]


def test_empty_spacer_does_not_hide_merged_row_label_or_change_coordinates() -> None:
    data = _evidence(
        [["Governorate", "", "Year", "Value"], ["Muscat", "", "2023", "10"], ["", "", "2024", "11"]], [[1, 0, 2, 1]]
    )
    assert data["tables"][0]["cells"][2][0] == ""
    assert "Muscat" in data["passages"][-1]["text"]
    fact = data["table_facts"][-1]
    assert (fact["row"], fact["column"], fact["value"], fact["entity"], fact["entity_row"]) == (2, 3, "11", "Muscat", 1)
    assert data["tables"][0]["spacer_columns"] == [1]


def test_populated_unlabelled_column_stays_quarantined() -> None:
    data = _evidence([["Place", "", "Value"], ["Muscat", "X", "11"]], [])
    assert data["tables"][0]["requires_review"]
    assert not data["table_facts"]
    assert data["quality_report"]["review_table_ids"]
    assert data["passages"][0]["requires_review"]


def test_paired_numbers_cannot_be_indexed_as_a_scalar() -> None:
    table = Table(1, "t", None, "", [["Place", "Sales"], ["A", "12.3 4.5"], ["B", "10.1 5.6"]], 1, [], "table.csv")
    result = ParseResult([Page(0, "", "extracted", [table])]).pre_ingest()
    assert not result.table_facts
    assert not list(result.retrieval_passages())
    assert result.quality_report["table_review_reasons"] == {"packed_numbers": 1}


def test_caption_and_reference_year_follow_their_own_table() -> None:
    rows = [["Age Group", "Total"], ["15 -19", "571"]]
    blocks = [
        Block(1, "title", None, "3 - 4\nGovernment workers"),
        Block(1, "year", None, "2024"),
        Table(1, "t", None, "", rows, 1, [], "table.csv"),
        Table(1, "other", None, "", rows, 1, [], "next.csv"),
    ]
    result = ParseResult([Page(0, "", "extracted", blocks)]).pre_ingest()
    first, second = [p for p in result.passages if p["kind"] == "table"]
    assert first["context_locators"] == ["title", "year"]
    assert "Government workers" in first["text"] and "2024" in first["text"]
    assert "Government workers" not in second["text"]
    assert len(result.table_facts) == 4


def test_two_years_with_detached_columns() -> None:
    boxes = tuple((x, 0, x + 50, 20) for x in range(0, 200, 50))
    header = PdfGrid((0, 0, 200, 20), (0,), [["Type", "2024", "2023", "النوع"]], boxes, (boxes,))
    body_boxes = tuple(((0, y, 50, y + 20), (50, y, 150, y + 20), (150, y, 200, y + 20)) for y in (30, 50, 70))
    body = PdfGrid((0, 30, 200, 90), (30, 50, 70), [["A", "15 12", "أ"]] * 3, body_boxes[0], body_boxes)
    words = [_PositionedWord(x, y, v) for x, v in ((75, "15"), (125, "12")) for y in (40, 60, 80)]
    (fixed,) = repair_statistical_grids(None, (0, 0), [header, body], positioned_words=words)
    assert fixed.cells[1] == ["A", "15", "12", "أ"]
    assert not repair_statistical_grids(None, (0, 0), [header, body], positioned_words=words[:-1])


def test_merged_units_and_year_panels_keep_their_row_context() -> None:
    evidence = _evidence(
        [
            ["Type", "A", "B", "النوع"],
            ["", "Ton", "", ""],
            ["2023", "9", "8", "2023"],
            ["X", "4", "5", "س"],
            ["2024", "8", "7", "2024"],
            ["X", "3", "6", "س"],
        ],
        [[1, 1, 1, 2]],
    )
    assert {f["row"] for f in evidence["table_facts"]} == {2, 3, 4, 5}
    assert "Ton" in evidence["passages"][-1]["text"]
    assert [(f["year"], f["value"]) for f in evidence["table_facts"] if f["column"] == 2] == [
        (2023, "8"),
        (2023, "5"),
        (2024, "7"),
        (2024, "6"),
    ]


def test_repeated_figure_labels_do_not_become_relations() -> None:
    labels = [
        Table(1, f"label{i}", None, "", [[str(i), "مسقط"], ["21", "Muscat"]], 1, [], f"t{i}.csv") for i in range(4)
    ]
    images = [Image(1, f"picture{i}", None, "", f"p{i}.png", 10, 10, b"") for i in range(3)]
    legend = Table(1, "legend", None, "", [["Government"], ["Private"]], 1, [], "legend.csv")
    evidence = ParseResult([Page(0, "", "extracted", [*labels, *images, legend])]).pre_ingest()
    assert len(evidence.tables) == 5
    assert not evidence.table_facts and not list(evidence.retrieval_passages())
    assert evidence.quality_report["table_review_reasons"]["possible_figure_labels"] == 4
