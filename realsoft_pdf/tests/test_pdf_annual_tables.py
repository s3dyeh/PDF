from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import pytest

from realsoft_pdf import tables as tables


@pytest.fixture
def annual_table_with_full_width_tail(monkeypatch: pytest.MonkeyPatch) -> Callable[..., list[tables.PdfGrid]]:
    def build(*, panel_right: float = 250.0, first_value: str = "33,859.4") -> list[tables.PdfGrid]:
        edges = (0.0, 60.0, 100.0, 140.0, 180.0, 250.0)
        heading = ["Item", "2019", "2018", "2017", "البيان"]
        header_cells = tuple((left, 0.0, right, 10.0) for left, right in pairwise(edges))
        header = tables.PdfGrid((0, 0, 250, 10), (0,), [heading], header_cells, (header_cells,))
        raw_body = [
            ["Current Prices", "", "الأسعار الجارية"],
            [
                "GDP at Market Prices",
                f"{first_value} 35,184.0 31,089.4",
                "الناتج المحلي بسعر السوق",
            ],
            ["Exports", "16,757.9 17,810.6 14,168.7", "الصادرات"],
            ["Constant Prices (Base 2018)", "", "الأسعار الثابتة"],
            ["GDP at Market Prices", "34,786.9 35,184.0 34,736.9", "الناتج المحلي بسعر السوق"],
            ["2. Include Re-export", "", ""],
            ["Independent chart 2019 2018 2017", "", ""],
        ]
        row_tops = (20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0)
        panel = (0.0, 80.0, panel_right, 120.0)
        body_cells = [
            ((0.0, y, 60.0, y + 10), (60.0, y, 180.0, y + 10), (180.0, y, 250.0, y + 10)) for y in row_tops[:-1]
        ]
        row_cells = (*body_cells, (panel, None, None))
        body = tables.PdfGrid((0, 20, 250, 120), row_tops, raw_body, row_cells[0], row_cells)
        words = [tables._PositionedWord(x, 5, label) for x, label in zip((30, 80, 120, 160, 220), heading, strict=True)]
        words.append(tables._PositionedWord(80, 15, "Mn. R.O"))
        for top, (left, packed, right) in zip(row_tops[:-1], raw_body[:-1], strict=True):
            native = "33,859.4 35,184.0 31,089.4" if top == row_tops[1] else packed
            values = [left, *(native.split() if native else ("", "", "")), right]
            words.extend(
                tables._PositionedWord(x, top + 5, value)
                for x, value in zip((30, 80, 120, 160, 220), values, strict=True)
                if value
            )
        words.append(tables._PositionedWord(80, 90, "Independent chart"))
        monkeypatch.setattr(tables, "_display_words", lambda *_: words)
        return [header, body]

    return build


def test_annual_year_columns_exclude_a_trailing_full_width_chart(
    annual_table_with_full_width_tail: Callable[..., list[tables.PdfGrid]],
) -> None:
    (grid,) = tables.repair_statistical_grids(None, (0.0, 0.0), annual_table_with_full_width_tail())

    assert grid.grid_indices == (0, 1)
    assert grid.bounds == (0.0, 0.0, 250.0, 80.0)
    assert grid.cover_contiguous_bounds
    assert grid.header_rows == 2
    assert grid.cells == [
        ["Item", "2019", "2018", "2017", "البيان"],
        ["", "Mn. R.O", "", "", ""],
        ["Current Prices", "", "", "", "الأسعار الجارية"],
        ["GDP at Market Prices", "33,859.4", "35,184.0", "31,089.4", "الناتج المحلي بسعر السوق"],
        ["Exports", "16,757.9", "17,810.6", "14,168.7", "الصادرات"],
        ["Constant Prices (Base 2018)", "", "", "", "الأسعار الثابتة"],
        ["GDP at Market Prices", "34,786.9", "35,184.0", "34,736.9", "الناتج المحلي بسعر السوق"],
        ["2. Include Re-export", "", "", "", ""],
    ]


@pytest.mark.parametrize("change", [{"panel_right": 180.0}, {"first_value": "33,859.5"}])
def test_annual_chart_repair_requires_reliable_geometry_and_values(
    annual_table_with_full_width_tail: Callable[..., list[tables.PdfGrid]], change: dict[str, object]
) -> None:
    grids = annual_table_with_full_width_tail(**change)
    assert tables.repair_statistical_grids(None, (0.0, 0.0), grids) == []
