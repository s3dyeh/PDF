"""Independent generated PDFs with no horizontal body rules or background bands."""

from collections.abc import Iterator
from dataclasses import replace

import pymupdf
import pytest

from realsoft_pdf import Page, ParseResult, Table
from realsoft_pdf import segmented_tables as seg
from realsoft_pdf.table_completeness import validate_page

Fixture = tuple[pymupdf.Page, Page]


def _sample(p: pymupdf.Page, *, broken: bool = False, invalid: bool = False) -> Page:
    rows = [
        ["Area", "Output", "", "Sales", ""],
        ["", "East", "West", "East", "West"],
        ["North", "", "", "", ""],
        ["Fruit", "10", "5", "12", "13"],
        ["Other", "2", "1", "-", "3"],
        ["South", "", "", "", ""],
        ["Fruit", "12", "5", "4", "6"],
        ["Other", "7", "2", "3", "1.2.3" if invalid else "9"],
    ]
    for i, row in enumerate(rows):
        y = 30 + i * 25
        dividers = [30, 128, 248, 368] if i == 0 else [30, 128, 188, 248, 308, 368] if i == 1 else [30, 128, 368]
        for x in dividers:
            if not (broken and i == 4 and x == 368):
                p.draw_line((x, y), (x, y + 25), width=0.45)
        for j, value in enumerate(row):
            if value:
                p.insert_text(([38, 141, 201, 261, 321][j], y + 16), value, fontsize=9)
    old = [
        rows[0],
        rows[1],
        ["North\nFruit\nOther\nSouth\nFruit\nOther", "10 5 12 13\n2 1 - 3\n12 5 4 6\n7 2 3", "", "", ""],
    ]
    t = Table(1, "table", (30, 30, 368, 230), "packed", old, 2, [], "sample.csv", requires_review=True)
    return Page(
        0, "packed", "extracted", [t], processing={"table_completeness": {"table": {"status": "collapsed_rows"}}}
    )


@pytest.fixture
def sample() -> Iterator[Fixture]:
    with pymupdf.open() as doc:
        p = doc.new_page(width=410, height=340)
        yield p, _sample(p)


def test_paired_segments_keep_nested_columns_and_distinct_parents(sample: Fixture) -> None:
    native, original = sample
    checked = validate_page(native, original, False)
    (t,) = checked.tables
    assert t.cells[3] == ["Fruit", "10", "5", "12", "13"]
    assert t.cells[4][3] == "-"
    assert t.column_header_paths[2] == ["Output", "West"]
    assert t.column_header_paths[4] == ["Sales", "West"]
    assert len(t.value_boxes) == 15 and t.original_text == "packed"
    assert original.tables[0].requires_review and len(original.tables[0].cells) == 3
    assert validate_page(native, checked, False).tables == checked.tables
    archive = ParseResult([checked], 1).render("zip")
    ev = ParseResult.from_zip(archive).pre_ingest()
    data = [f for f in ev.table_facts if "numeric_value" in f]
    assert len(data) == 15
    assert [
        (f["section_labels"][0]["value"], f["entity"], f["numeric_value"])
        for f in data
        if f["column"] == 2 and f["row"] in (3, 6)
    ] == [("North", "Fruit", "5"), ("South", "Fruit", "5")]


@pytest.mark.parametrize(
    "issue", ["citation", "damaged", "overlay", "conflict", "missing", "duplicate", "occluded", "notes"]
)
def test_reject_unsafe_grid(sample: Fixture, issue: str, monkeypatch: pytest.MonkeyPatch) -> None:
    native, page = sample
    if issue in ("damaged", "overlay"):
        page.processing["route"] = "damaged_text" if issue == "damaged" else "overlay"
    if issue == "notes":
        page = replace(page, blocks=[replace(page.tables[0], number_notes={"2:1": "footnote"})])
    if issue in ("conflict", "missing", "duplicate"):
        words = seg._words(native)
        if issue == "missing":
            words.pop()
        if issue == "duplicate":
            words.append(words[-1])
        if issue == "conflict":
            words[-1] = replace(words[-1], text="42")
        monkeypatch.setattr(seg, "_words", lambda _: words)
    if issue == "occluded":
        native.draw_rect((130, 106, 170, 129), color=None, fill=(1, 1, 1))
    assert seg.recover_segmented(native, page, frozenset({"table"} if issue == "citation" else ())) is page


def test_gaps_in_one_border_do_not_move_numbers() -> None:
    with pymupdf.open() as doc:
        p = doc.new_page(width=410, height=340)
        original = _sample(p, broken=True)
        assert seg.recover_segmented(p, original, frozenset()) is original


def test_ambiguous_decimal_remains_in_grid_only() -> None:
    with pymupdf.open() as doc:
        p = doc.new_page(width=410, height=340)
        pg = seg.recover_segmented(p, _sample(p, invalid=True), frozenset())
        assert pg.tables[0].cells[-1][-1] == "1.2.3"
        ev = ParseResult([pg], 1).pre_ingest()
        assert "invalid_numeric_cell" in ev.tables[0]["review_reasons"]
        assert sum("numeric_value" in f for f in ev.table_facts) == 14
        assert not any(f["row"] == 7 and f["column"] == 4 for f in ev.table_facts)


def test_explicit_group_codes_require_printed_sequence() -> None:
    cells = [["Code", "Category", "Output"], ["", "Components (1+2)", "3"], ["1", "Left", "1"], ["2", "Right", "2"]]
    styles = {1: (32, True), 2: (32, False), 3: (32, False)}
    assert seg._sections(cells, 1, 1, 2, styles, 9) == {"2": [1], "3": [1]}
    cells[3][0] = "4"
    assert not seg._sections(cells, 1, 1, 2, styles, 9)
