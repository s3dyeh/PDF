from __future__ import annotations

from collections.abc import Callable

import pytest

from realsoft_pdf import tables as pdf_tables

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@pytest.mark.parametrize("reverse", [True, False])
def test_repairs_collapsed_months_from_positions(monkeypatch: pytest.MonkeyPatch, reverse: bool) -> None:
    months = list(MONTHS)
    if reverse:
        months.reverse()
    centers = dict(zip(months, range(100, 340, 20), strict=True))
    header = [pdf_tables._PositionedWord(x, 5, month) for month, x in centers.items()]
    values = dict(zip(months, [str(i) for i in range(12)], strict=True))
    values.update(May="32.6", Jun="ـــ", Jul="35.9")
    sequence = months[6:] + months[:6]
    unit = pdf_tables._PositionedWord(100, 15, "(C)")
    data = [
        [
            pdf_tables._PositionedWord(25, y, station),
            *(pdf_tables._PositionedWord(centers[month], y, values[month]) for month in sequence),
        ]
        for station, y in [("Ibra", 25), ("Sohar", 35), ("Sur", 45)]
    ]
    positioned = [*header, unit, *(word for row in data for word in row)]
    monkeypatch.setattr(pdf_tables, "_display_words", lambda *_: positioned)
    grid = pdf_tables.PdfGrid(
        (0, 0, 350, 50),
        (0, 10, 20, 30, 40),
        [["", *months], ["(C)"], *[[name, "1 2 3"] for name in ["Ibra", "Sohar", "Sur"]]],
    )

    (repaired,) = pdf_tables.repair_statistical_grids(None, (0, 0), [grid])

    assert repaired.header_rows == 2
    assert repaired.cells[0] == ["", *months, ""]
    assert repaired.cells[1][1] == "(C)"
    ibra = dict(zip(months, repaired.cells[2][1:-1], strict=True))
    assert repaired.cells[2][0] == "Ibra"
    assert {month: ibra[month] for month in ["May", "Jun", "Jul"]} == {
        "May": "32.6",
        "Jun": "ـــ",
        "Jul": "35.9",
    }


def test_does_not_repair_months_without_all_twelve_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    months = MONTHS[:-1]
    words = [pdf_tables._PositionedWord(x, 5, month) for month, x in zip(months, range(100, 320, 20), strict=True)]
    monkeypatch.setattr(pdf_tables, "_display_words", lambda *_: words)
    grid = pdf_tables.PdfGrid(
        (0, 0, 350, 50),
        (0, 10, 20, 30),
        [["", *months], *[["row", "1 2 3"] for _ in range(3)]],
    )

    assert pdf_tables.repair_statistical_grids(None, (0, 0), [grid]) == []


@pytest.fixture
def detached_monthly_year_grids(monkeypatch: pytest.MonkeyPatch) -> Callable[..., list[pdf_tables.PdfGrid]]:
    def build(
        *, next_year: str = "2023", last_field: str = "Delegates", february: str = "February", body_top: int = 30
    ) -> list[pdf_tables.PdfGrid]:
        fields = ["Total", "Students", "Visitors", "Delegates"]
        categories = [*fields, *fields[:-1], last_field]
        parents = ((0, 0, 20, 20), (20, 0, 100, 10), (100, 0, 180, 10), (180, 0, 200, 20))
        children = tuple((left, 10, left + 20, 20) for left in range(20, 180, 20))
        header = pdf_tables.PdfGrid(
            (0, 0, 200, 20),
            (0, 10),
            [["Months", "2024", next_year, "الأشهر"], ["", *categories, ""]],
            parents,
            (parents, (None, *children, None)),
        )
        word = pdf_tables._PositionedWord
        positioned = [
            word(10, 15, "Months"),
            word(60, 5, "2024"),
            word(140, 5, next_year),
            word(190, 15, "الأشهر"),
            *(word(x, 15, field) for x, field in zip(range(30, 190, 20), categories, strict=True)),
        ]
        month_labels = ["January", february, *MONTHS[2:], "Total"]
        row_tops = tuple(body_top + 10 * i for i, _ in enumerate(month_labels))
        numeric_columns = ["125,514", "1,212", "124,236", "66", "74,005", "4,659", "69,145", "201"]
        values = list(zip(range(30, 190, 20), numeric_columns, strict=True))
        rows = []
        for month, top in zip(month_labels, row_tops, strict=True):
            label = "يناير" if month == "January" else "الشهر"
            positioned.extend([word(10, top + 5, month), word(190, top + 5, label)])
            positioned.extend(word(x, top + 5, value) for x, value in reversed(values))
            rows.append([month, " ".join(numeric_columns), label])
        body = pdf_tables.PdfGrid((0, body_top, 200, row_tops[-1] + 10), row_tops, rows)
        monkeypatch.setattr(pdf_tables, "_display_words", lambda *_: positioned)
        return [header, body]

    return build


def test_merges_detached_monthly_year_groups(
    detached_monthly_year_grids: Callable[..., list[pdf_tables.PdfGrid]],
) -> None:
    grids = detached_monthly_year_grids()

    (repaired,) = pdf_tables.repair_statistical_grids(None, (0, 0), grids)

    assert repaired.grid_indices == (0, 1)
    assert repaired.header_rows == 2
    assert len(repaired.cells) == 15
    assert repaired.cells[0] == ["Months", *(["2024"] * 4), *(["2023"] * 4), "الأشهر"]
    assert repaired.cells[1] == ["", *(["Total", "Students", "Visitors", "Delegates"] * 2), ""]
    assert repaired.cells[2] == [
        "January",
        "125,514",
        "1,212",
        "124,236",
        "66",
        "74,005",
        "4,659",
        "69,145",
        "201",
        "يناير",
    ]


@pytest.mark.parametrize(
    "change",
    [{"next_year": "2021"}, {"last_field": "Staff"}, {"february": "March"}, {"body_top": 50}],
)
def test_requires_proven_monthly_year_group_alignment(
    detached_monthly_year_grids: Callable[..., list[pdf_tables.PdfGrid]], change: dict[str, object]
) -> None:
    grids = detached_monthly_year_grids(**change)

    assert pdf_tables.repair_statistical_grids(None, (0, 0), grids) == []
