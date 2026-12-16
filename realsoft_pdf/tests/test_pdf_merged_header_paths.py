from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from realsoft_pdf import parse
from realsoft_pdf.extract import extract_pdf


@pytest.mark.parametrize("ambiguous", [False, True])
def test_native_merged_axes_link_only_proven_numbers_to_three_header_tiers(tmp_path: Path, ambiguous: bool) -> None:
    source = tmp_path / "merged-axes.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        for bounds, label in (
            ((40, 95, 150, 166), "Site"),
            ((150, 95, 330, 117), "Water usage"),
            ((330, 95, 510, 117), "Energy usage"),
            ((150, 117, 240, 166), "Total"),
            ((240, 117, 330, 141), "Supplies"),
            ((240, 141, 285, 166), "Indoor"),
            ((285, 141, 330, 166), "Outdoor"),
            ((330, 117, 420, 166), "Total"),
            ((420, 117, 510, 141), "Carbon"),
            ((420, 141, 465, 166), "Direct"),
            ((465, 141, 510, 166), "Indirect"),
        ):
            left, top, _, _ = bounds
            page.draw_rect(bounds)
            page.insert_text((left + 5, top + 13), label, fontsize=9)
        for index, label in enumerate(("Greenhouse", "Park", "School")):
            top = 166 + index * 24
            page.draw_rect((40, top, 150, top + 24))
            page.draw_rect((150, top, 510, top + 24))
            page.insert_text((45, top + 13), label, fontsize=9)
            second_x = 213 if ambiguous else 250
            for column, x in enumerate((180, second_x, 295, 365, 430, 475), 1):
                page.insert_text((x, top + 13), str(column + index * 10), fontsize=9)
        document.save(source)

    tables = [unit for unit in extract_pdf(source)["units"] if unit["locator"] == "page:1:table:0"]
    (table,) = tables
    metadata = table["locatorJson"]

    assert metadata["headerRowCount"] == 3
    assert [0, 0, 3, 1] in metadata["cellSpans"]
    assert [0, 1, 1, 3] in metadata["cellSpans"]
    if ambiguous:
        assert "columnHeaderPaths" not in metadata
        assert metadata["cells"][3][1] == "1 2 3 4 5 6"
        return
    assert metadata["columnHeaderPaths"] == [
        ["Site"],
        ["Water usage", "Total"],
        ["Water usage", "Supplies", "Indoor"],
        ["Water usage", "Supplies", "Outdoor"],
        ["Energy usage", "Total"],
        ["Energy usage", "Carbon", "Direct"],
        ["Energy usage", "Carbon", "Indirect"],
    ]
    assert metadata["cells"][2] == ["", "", "Indoor", "Outdoor", "", "Direct", "Indirect"]
    assert metadata["cells"][3] == ["Greenhouse", "1", "2", "3", "4", "5", "6"]
    html = parse(source, ocr_mode="txt").tables[0].html()
    assert '<td rowspan="3">Site</td>' in html
    assert '<td colspan="3">Water usage</td>' in html
    assert "<td>Greenhouse</td><td>1</td><td>2</td>" in html
    assert table["textContent"].splitlines()[3] == "Greenhouse | 1 | 2 | 3 | 4 | 5 | 6"
