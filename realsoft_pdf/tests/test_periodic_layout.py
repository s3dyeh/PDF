"""Synthetic period panels. Use independent PDF positions and intentionally broken grids."""

from __future__ import annotations

from dataclasses import replace

import pymupdf
import pytest

from realsoft_pdf import Page, ParseResult, Table
from realsoft_pdf.periodic_layout import recover_periodic, split_change_period


def sample(native: pymupdf.Page, *, repeat: bool = False) -> Page:
    data = [["Item", "Change %", "2025 Jun", "2025 Jul", "البيان"]]
    for i in range(4):
        if repeat and i == 2:
            data.append(data[0].copy())
        row = ["Region " + chr(65 + i), str(i + 1), str(100 + i), str(200 + i), "مدينة"]
        for j, x in enumerate([22, 160, 230, 300, 385]):
            native.insert_text((x, 80 + i * 30), row[j] if j != 4 else "City", fontsize=9)
        if i == 1:
            row[1:4] = [" ".join(row[1:4]), "", ""]
        data.append(row)
    grid = Table(
        1,
        "grid",
        (10, 30, 430, 205),
        "\n".join(" | ".join(row) for row in data),
        data,
        1,
        [[label] for label in data[0]],
        "sample.csv",
    )
    return Page(0, grid.text, "extracted", [grid], 440, 235, processing={"route": "table"})


@pytest.mark.parametrize("repeat", [True, False])
def test_position_checked_packed_row(repeat: bool) -> None:
    with pymupdf.open() as pdf:
        native = pdf.new_page(width=440, height=235)
        page = sample(native, repeat=repeat)
        recovered = recover_periodic(native, page)
        assert len(recovered.tables) == (2 if repeat else 1)
        assert recovered.tables[0].cells[2][1:-1] == ["2", "101", "201"]
        assert page.tables[0].cells[2][1] == "2 101 201"
        assert recover_periodic(native, recovered) is recovered
        assert len({t.locator for t in recovered.tables}) == len(recovered.tables)
        doc = ParseResult([recovered], 1, "basic", "auto")
        replay = ParseResult.from_zip(doc.render("zip"))
        assert replay.pages[0].processing["periodic_layout"] == recovered.processing["periodic_layout"]
        assert replay.pre_ingest().quality_report["numeric_cells"] == 12


def test_contradictory_or_cited_grid_stays_intact() -> None:
    with pymupdf.open() as pdf:
        native = pdf.new_page(width=440, height=235)
        page = sample(native)
        assert recover_periodic(native, page, frozenset({"grid"})) is page
        held = replace(page, blocks=[replace(page.tables[0], requires_review=True)])
        assert recover_periodic(native, held) is held
        page.tables[0].cells[2][1] = "2 201 101"
        assert recover_periodic(native, page) is page


def test_printed_comparison_does_not_invent_a_period() -> None:
    original = [["Changes %"], ["نسبة التغير\nChange %\nJan May\n(26/25)"]]
    assert split_change_period(original) == [["Changes %"], ["نسبة التغير\nChange %", "Jan May\n(26/25)"]]
    assert len(original[1]) == 1
    assert split_change_period([["التغير\nChanges\nJan Jun\n%\n(26/25)"]]) == [
        ["التغير\nChanges %", "Jan Jun\n(26/25)"]
    ]
