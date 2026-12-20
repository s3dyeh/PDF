from dataclasses import replace
from types import SimpleNamespace

import pymupdf
import pytest
import numpy as np

from s3dyeh.pdf import Page, Table
from s3dyeh.table_geometry import refined_detections
from s3dyeh.table_structure import NativePage, recover_page


def test_recovery_rejoins_wrapped_labels_without_moving_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=320, height=200)
        bounds = pymupdf.Rect(30, 30, 270, 130)
        for point, text in [
            ((40, 45), "Item"), ((120, 45), "2024"), ((200, 45), "2025"),
            ((40, 65), "Long"), ((40, 75), "label"), ((120, 70), "10"), ((200, 70), "20"),
            ((40, 110), "Other"), ((120, 110), "30"), ((200, 110), "40"),
        ]:
            page.insert_text(point, text, fontsize=8)
        grid = NativePage(page).read_grid(
            [30, 110, 190, 270], [30, 52, 90, 130], 1, [], cell_numeric_evidence=True
        )
        assert grid is not None and grid.cells[1] == ["Long\nlabel", "10", "20"]
        old = Table(
            1, "page:1:table:0", tuple(bounds), "Original",
            [["Item", "2024", "2025"], ["Long", "", ""], ["", "10", "20"], ["label", "", ""],
             ["Other", "30", "40"]],
            1, [["Item"], ["2024"], ["2025"]], "table.csv",
        )
        source = Page(0, "Original", "extracted", [old], page.rect.width, page.rect.height)
        monkeypatch.setattr("s3dyeh.table_structure._proposals", lambda *_: [bounds])
        model = SimpleNamespace(recover=lambda *_: grid)
        result = recover_page(model, page, source, [], False)
        assert result.tables[0].cells == grid.cells
        section = replace(old, cells=[old.cells[0], ["Unrelated section", "", ""], *old.cells[2:]])
        result = recover_page(model, page, replace(source, blocks=[section]), [], False)
        assert result.tables == [section]
        swapped = replace(grid, cells=[grid.cells[0], ["Long\nlabel", "20", "10"], grid.cells[2]])
        result = recover_page(SimpleNamespace(recover=lambda *_: swapped), page, source, [], False)
        assert result.tables == [old]


def test_printed_numeric_header_divider_takes_precedence_over_estimated_gap() -> None:
    x, y = [0.02, 0.30, 0.52, 0.74, 0.98], [0.02, 0.14, 0.34, 0.54, 0.74, 0.98]
    labels = np.array([0, *([1] * 4), *([2] * 5), 3])
    boxes = np.array([
        [x[0], y[0], x[-1], y[-1]],
        *[[a, y[0], b, y[-1]] for a, b in zip(x[:-1], x[1:])],
        *[[x[0], a, x[-1], b] for a, b in zip(y[:-1], y[1:])],
        [x[0], y[0], x[-1], y[1]],
    ])
    words = [dict(x=c, y=r, numeric=True, text="123", box=[c - .015, r - .01, c + .015, r + .01])
             for r in (.24, .44, .64, .85) for c in (.48, .70)]
    horizontal = [(v, x[0], x[-1]) for v in (y[0], y[1], y[-1])]
    vertical = [(x[1], y[0], y[-1]), (x[2], y[0], y[1]), (x[3], y[0], y[-1])]
    features = dict(region=[x[0], y[0], x[-1], y[-1]], words=words,
                    horizontal=horizontal, vertical=vertical, dark_horizontal=horizontal, dark_vertical=vertical)
    result = refined_detections((labels, boxes, np.ones(len(labels))), features, allow_header_grid=True,
                                prefer_dark_rules=True, refine_source_columns=True)
    columns = result[1][result[0] == 1]
    assert len(columns) == 4
    assert np.allclose(sorted(columns[:, 2]), x[1:])
    assert sum(result[0] == 5) == 0
