from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from realsoft_pdf.extract import extract_pdf


def _insert_grid(page: pymupdf.Page, top: float) -> None:
    def point(x: float, y: float) -> pymupdf.Point:
        return pymupdf.Point(x, y) * page.derotation_matrix

    for y in (top, top + 25, top + 50, top + 75):
        page.draw_line(point(50, y), point(350, y))
    for x in (50, 200, 350):
        page.draw_line(point(x, top), point(x, top + 75))
    for i, (left, right) in enumerate((("Station", "2024"), ("Ibra", "32.6"), ("Salalah", "0"))):
        page.insert_text(point(55, top + 17 + i * 25), left, rotate=page.rotation)
        page.insert_text(point(205, top + 17 + i * 25), right, rotate=page.rotation)


@pytest.mark.parametrize("rotation", [0, 270])
def test_pdf_nearest_table_retains_original_footnote_locator(tmp_path: Path, rotation: int) -> None:
    path = tmp_path / "footnotes.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=400, height=400)
        page.set_rotation(rotation)
        _insert_grid(page, 55)
        _insert_grid(page, 175)
        for y, line in (
            (260, "(-) No reading was recorded at ground station"),
            (287, "Note: This paragraph is too far below either table."),
        ):
            point = pymupdf.Point(52, y) * page.derotation_matrix
            page.insert_text(point, line, rotate=rotation, fontsize=8)
        document.save(path)

    result = extract_pdf(path, profile="layout")
    units = result["units"]
    earlier, nearest = sorted(
        (unit for unit in units if "cells" in unit["locatorJson"]),
        key=lambda unit: unit["locatorJson"]["bbox"][1],
    )
    note = next(unit for unit in units if unit["textContent"].startswith("(-) No reading"))
    assert "noteBlockLocators" not in earlier["locatorJson"]
    assert nearest["locatorJson"]["noteBlockLocators"] == [note["locator"]]
    assert "No reading" not in nearest["textContent"]
    assert note["textContent"] == "(-) No reading was recorded at ground station"
