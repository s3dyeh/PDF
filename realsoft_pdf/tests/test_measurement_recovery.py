"""Verify printed measurements and reject ambiguous repairs."""

from dataclasses import replace

import pytest

from realsoft_pdf import Block, Page, ParseResult, Table
from realsoft_pdf.positioned_tables import detached_percent, recover_positioned_grids, repeated_year_columns
from realsoft_pdf.semantic_facts import Unit, _measurement, _month_strip, _unit
from realsoft_pdf.tables import PdfGrid, _PositionedWord


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("°C", "celsius"),
        ("درجة مئوية", "celsius"),
        ("hours", "hour"),
        ("ساعات", "hour"),
        ("hPa", "hPa"),
        ("هكتوباسكال", "hPa"),
        ("عقدة", "knot"),
        ("knots", "knot"),
    ],
)
def test_weather_and_time_units(text: str, code: str) -> None:
    assert _unit(text) == Unit(code, 1)


def test_month_strip_requires_agreeing_edges_and_unambiguous_months() -> None:
    paths = [["Item"], ["Mar", "(C )"], ["Feb"], ["Jan", "( ْم )"]]
    assert _month_strip(paths, "Temperature") == ({1, 2, 3}, Unit("celsius", 1))
    assert _month_strip(paths, "Grade") is None
    for middle in (["Apr"], ["Jan"], ["Feb", "(mm)"], []):
        assert _month_strip([*paths[:2], middle, paths[-1]], "Temperature") is None
    assert _month_strip([*paths[:-1], ["Jan"]], "Temperature") is None


def test_paired_percentage_strip_must_precede_values_and_match_edges() -> None:
    paths = [["City"], ["Jan"], ["Feb"], ["Mar"]]
    table = Table(1, "t", (0, 0, 100, 80), "", [], 1, paths, "t.csv")
    words = [_PositionedWord(x, 10, s) for x, s in [(30, "Jan"), (55, "Feb"), (80, "Mar")]]
    words += [_PositionedWord(30, 40, "58"), _PositionedWord(30, 23, "(%)"), _PositionedWord(80, 23, "(%)")]
    fixed = detached_percent(table, words)
    assert _month_strip(fixed.column_header_paths, "") == ({1, 2, 3}, Unit("percent", 1))
    assert detached_percent(fixed, words) is fixed
    assert detached_percent(table, words[:-1]) is table
    assert detached_percent(table, words[:-1] + [replace(words[-1], y=44)]) is table
    assert detached_percent(table, words[:-1] + [replace(words[-1], text="(mm)")]) is table


def test_measurements_require_local_context() -> None:
    def measure(caption: str, path: str, value: str = "5", strip_unit: Unit | None = None) -> str | None:
        f = dict(value=value, numeric_value=value, column_path=[path])
        _measurement(f, ["District"], {}, caption, strip_unit)
        return f.get("unit_kind")

    assert measure("number of visitors", "2020") == "count"
    assert measure("number and value of orders", "2020") is None
    assert measure("number of visitors", "2020", "4.1") is None
    assert measure("broadcast hours", "Length / Hours") == "hour"
    assert measure("broadcast hours", "Length") is None
    assert measure("", "Jan (mm)", strip_unit=Unit("percent", 1)) == "mm"


def test_repeated_period_recovery_validates_totals_labels_and_native_coordinates() -> None:
    cells = [
        ["City", "Adults", "Children", "المدينة"],
        ["", "2022 2021", "2022 2021", ""],
        ["No.", "", "", ""],
        ["North", "2 4", "3 6", "شمال"],
        ["South", "1 1", "4 2", "جنوب"],
        ["Total", "3 5", "7 8", "المجموع"],
    ]
    table = Table(1, "t", (0, 0, 150, 120), "raw", cells, 2, [], "t.csv")
    words = [_PositionedWord(50, 10, "Adults"), _PositionedWord(90, 10, "Children")]
    for y, row in zip((25, 60, 80, 100), [cells[1], *cells[3:]], strict=True):
        if row[0]:
            words.append(_PositionedWord(10, y, row[0]))
        words.extend(_PositionedWord(40 + i * 20, y, v) for i, v in enumerate(" ".join(row[1:3]).split()))
    fixed = repeated_year_columns(table, words)
    assert fixed.original_text == "raw"
    assert fixed.column_header_paths[3] == ["Children", "2022"]
    assert fixed.cells[3] == ["North", "2", "4", "3", "6", "شمال"]
    assert repeated_year_columns(table, words[:-1]) is None
    assert repeated_year_columns(table, words[1:]) is None
    assert repeated_year_columns(table, words[:-1] + [replace(words[-1], x=68)]) is None
    cells[-1][2] = "7 9"
    assert repeated_year_columns(table, words[:-1] + [replace(words[-1], text="9")]) is None


def test_inconsistent_grid_boundaries_are_not_zipped_with_raw_rows() -> None:
    cells = [["Name", "2024", "2023"], ["Alpha", "8 9", ""], ["Beta", "1 3", ""], ["Gamma", "7 2", ""]]
    grid = PdfGrid((0, 0, 80, 100), (0, 25, 50, 75), cells, row_cells=((None, None),) * 4)
    assert not recover_positioned_grids([grid], {0: {"locatorJson": {"cells": cells}}}, [], [])


def test_section_unit_is_not_part_of_the_leaf_subject() -> None:
    rows = [
        ["Item", "2022", "2021", "البيان"],
        ["Energy (GWh)", "", "", "الطاقة (جيجاوات ساعة)"],
        ["Energy (GWh) · Sales", "20", "15", "الطاقة (جيجاوات ساعة) · المبيعات"],
        ["Other · Sales", "3", "2", "أخرى · المبيعات"],
    ]
    table = Table(1, "t", None, "", rows, 1, [[v] for v in rows[0]], "t.csv")
    facts = ParseResult([Page(0, "", "extracted", [table])]).pre_ingest().table_facts
    by_row = {f["row"]: f for f in facts if f.get("year") == 2022 and "numeric_value" in f}
    assert by_row[2]["subject_en"] == "Sales" and by_row[2]["subject_ar"] == "المبيعات"
    assert by_row[2]["unit_kind"] == "GWh" and by_row[2]["unit_source"] == "section"
    assert by_row[3]["subject_en"] == "Other · Sales"


def test_unmarked_bilingual_heading_requires_alignment() -> None:
    cells = [["Item", "2022", "2021"], ["North", "5", "6"]]
    table = Table(2, "t", (0, 30, 200, 90), "", cells, 1, [[v] for v in cells[0]], "t.csv")
    caption = Block(1, "c", (50, 5, 150, 28), "عدد الزيارات\nNumber of visits")

    def headings(block: Block) -> list[str] | None:
        result = ParseResult([Page(0, "", "extracted", [block, table])]).pre_ingest()
        return result.tables[0].get("caption_text")

    assert headings(caption) == [caption.text]
    assert not headings(replace(caption, bbox=(0, 5, 50, 28)))
    assert not headings(replace(caption, text="An unrelated paragraph"))
    assert headings(replace(caption, text="٣\nـ٢\nعنوان")) == ["٣\nـ٢\nعنوان"]
