from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pymupdf
import pytest
from s3dyeh import parse
from s3dyeh.pdf import Page, Table
from s3dyeh.pipeline import extract_pdf_document
from s3dyeh.runtime import load_pdf_runtime, use_pdf_runtime
from s3dyeh.statistical_checks import literal_number
from s3dyeh.table_geometry import (
    conflicting_header_span,
    disjoint_spans,
    refined_detections,
    source_column_edges,
    suppress_duplicates,
)
from s3dyeh.table_structure import (
    NativePage,
    RecoveredGrid,
    compact_grid,
    join_grouped_numbers,
    lexical_numeric_tokens,
    printed_number,
    preserves_printed_year_headers,
    recover_page,
    repair_same_grid,
)


def test_header_span_cannot_connect_independent_years_through_unit_band():
    x=[0,.2,.4,.6,.8,1.0]
    y=[0,.12,.14,.4]
    words=[dict(text=text,x=center,y=.05,box=[center-.025,.03,center+.025,.07])
           for text,center in zip(("Item","2020","2019","2018","البيان"),(.1,.3,.5,.7,.9),strict=True)]
    assert conflicting_header_span((0,0,2,5),x,y,words,[])
    assert not conflicting_header_span((0,1,1,3),x,y,[dict(text="2020/2019",x=.5,y=.05,box=[.45,.03,.55,.07])],[])


def test_candidate_must_keep_the_year_under_its_own_column():
    bounds=pymupdf.Rect(0,0,500,200)
    cells=[["Item","2020","2019","2018","البيان"],["Imports","10","20","30","الواردات"]]
    paths=[[v] for v in cells[0]]
    native=Table(1,"t",tuple(bounds),"",cells,1,paths,"t.csv")
    correct=RecoveredGrid(bounds,cells,1,[],paths,{})
    merged="البيان\n2018\n2019\n2020\nItem"
    broken=replace(correct,cells=[[merged,"","","",""],cells[1]],spans=[[0,0,1,5]],paths=[[merged]]*5)
    shifted=replace(correct,cells=[["Item","2019","2020","2018","البيان"],cells[1]],paths=[[v] for v in ["Item","2019","2020","2018","البيان"]])
    assert preserves_printed_year_headers([native],correct)
    assert not preserves_printed_year_headers([native],broken)
    assert not preserves_printed_year_headers([native],shifted)


def _draw_table(pdf: pymupdf.Document) -> pymupdf.Page:
    page = pdf.new_page(width=320, height=200)
    for y in (30, 55, 80, 105, 130):
        page.draw_line((30, y), (270, y))
    for x in (110, 190):
        page.draw_line((x, 30), (x, 130))
    for point, text in [
        ((40, 50), "Item"),
        ((140, 50), "Years"),
        ((125, 75), "2024"),
        ((205, 75), "2025"),
        ((40, 100), "A"),
        ((125, 100), "10"),
        ((205, 100), "20"),
        ((40, 125), "B"),
        ((125, 125), "30"),
        ((205, 125), "40"),
    ]:
        page.insert_text(point, text, fontsize=10)
    return page


def test_join_printed_thousands_without_crossing_dividers() -> None:
    words = [(pymupdf.Rect(a, 10, b, 20), text, (a + b) / 2, 15)
             for a, b, text in [(10, 25, "760"), (27, 42, "380"), (70, 75, "1"), (77, 92, "580")]]
    joined = join_grouped_numbers(words, [(76, 0, 30)])
    assert [w[1] for w in joined] == ["760,380", "1", "580"]
    assert joined[0][0] == pymupdf.Rect(10, 10, 42, 20)


def test_native_grid_uses_printed_values_and_header_paths() -> None:
    with pymupdf.open() as pdf:
        page = _draw_table(pdf)
        native = NativePage(page)
        assert tuple(native.expand_stubs(pymupdf.Rect(70, 30, 230, 130))) == (
            30,
            30,
            270,
            130,
        )
        spans = [[0, 0, 2, 1], [0, 1, 1, 2]]
        grid = native.read_grid([30, 110, 190, 270], [30, 55, 80, 105, 130], 2, spans)
        assert grid is not None
        assert grid.cells == [
            ["Item", "Years", ""],
            ["", "2024", "2025"],
            ["A", "10", "20"],
            ["B", "30", "40"],
        ]
        assert grid.paths == [["Item"], ["Years", "2024"], ["Years", "2025"]]
        assert grid.spans == spans
        assert len(grid.value_boxes) == 4


def test_header_dividers_extend_into_unruled_body_only_with_numeric_evidence() -> None:
    # Header is two levels, with a vertical stub and a merged year group.
    x, y = [0.02, 0.34, 0.66, 0.98], [0.02, 0.12, 0.24, 0.44, 0.64, 0.84, 0.98]
    labels = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3])
    boxes = np.array(
        [
            [x[0], y[0], x[-1], y[-1]],
            *[[a, y[0], b, y[-1]] for a, b in zip(x[:-1], x[1:])],
            *[[x[0], a, x[-1], b] for a, b in zip(y[:-1], y[1:])],
            [x[0], y[0], x[-1], y[2]],
        ]
    )
    detection = labels, boxes, np.ones(len(labels))
    words = [
        dict(x=c, y=r, numeric=True, box=[c - 0.02, r - 0.02, c + 0.02, r + 0.02])
        for r in (0.34, 0.54, 0.74, 0.91)
        for c in (0.5, 0.82)
    ]
    features = dict(
        region=[x[0], y[0], x[-1], y[-1]],
        words=words,
        horizontal=[(y[0], x[0], x[-1]), (y[1], x[1], x[-1]), (y[2], x[0], x[-1])],
        vertical=[(x[1], y[0], y[2]), (x[2], y[1], y[2])],
    )
    assert refined_detections(detection, features) is detection
    verified: set[tuple[int, int, int, int]] = set()
    result = refined_detections(
        detection, features, allow_header_grid=True, verified_spans=verified
    )
    assert sum(result[0] == 1) == 3
    assert sum(result[0] == 2) == 6
    assert verified == {(0, 0, 2, 1), (0, 1, 1, 2)}
    decorative = dict(
        features,
        horizontal=[*features["horizontal"], (0.07, x[0], x[-1])],
        dark_horizontal=features["horizontal"],
        dark_vertical=features["vertical"],
    )
    verified.clear()
    result = refined_detections(
        detection,
        decorative,
        allow_header_grid=True,
        prefer_dark_rules=True,
        verified_spans=verified,
    )
    assert verified == {(0, 0, 2, 1), (0, 1, 1, 2)}
    unruled = dict(features, vertical=[])
    result = refined_detections(detection, unruled, allow_model_grid=True)
    assert sum(result[0] == 1) == 3
    assert sum(result[0] == 2) == 6
    crossing = dict(x=0.65, y=0.54, numeric=True, box=[0.62, 0.52, 0.69, 0.56])
    assert (
        refined_detections(
            detection, dict(features, words=[*words, crossing]), allow_header_grid=True
        )
        is detection
    )


def test_duplicate_suppression_preserves_adjacent_grid_strips() -> None:
    labels = np.array([2, 2, 2, 5, 5])
    boxes = np.array(
        [
            [0, 0.1, 1, 0.2],
            [0, 0.11, 1, 0.19],
            [0, 0.2, 1, 0.3],
            [0, 0, 0.5, 0.3],
            [0, 0, 0.5, 0.29],
        ]
    )
    result = suppress_duplicates((labels, boxes, np.array([0.95, 0.7, 0.8, 0.9, 0.6])))
    assert result[0].tolist() == [2, 2, 5]
    assert result[2].tolist() == [0.95, 0.8, 0.9]


def test_span_consistency_rejects_overlapping_physical_cells() -> None:
    labels = np.array([1, 1, 2, 2, 5, 5, 5])
    boxes = np.array(
        [
            [0, 0, 0.5, 1],
            [0.5, 0, 1, 1],
            [0, 0, 1, 0.5],
            [0, 0.5, 1, 1],
            [0, 0, 1, 0.5],
            [0, 0, 0.5, 1],
            [0, 0.5, 1, 1],
        ]
    )
    scores = np.array([0.99, 0.99, 0.99, 0.99, 0.9, 0.8, 0.8])
    result = disjoint_spans((labels, boxes, scores))
    assert result[2].tolist() == [0.99, 0.99, 0.99, 0.99, 0.9, 0.8]
    assert result[1][-1].tolist() == [0, 0.5, 1, 1]


def test_source_numeric_positions_and_compaction() -> None:
    from decimal import Decimal

    words = [
        (pymupdf.Rect(10, 10, 12, 20), "-", 11, 15),
        (pymupdf.Rect(14, 10, 34, 20), "27.3", 24, 15),
    ]
    assert literal_number("- 27.3") == Decimal("-27.3")
    assert printed_number(words) == "-27.3"
    assert literal_number("10 - 20") is None
    assert (
        printed_number([*words, (pymupdf.Rect(40, 10, 50, 20), "20", 45, 15)]) is None
    )
    grid = RecoveredGrid(
        pymupdf.Rect(0, 0, 100, 100),
        [["", ""], ["Name", "Value"], ["A", "1"], ["", ""], ["B", "2"]],
        2,
        [[0, 0, 1, 2], [2, 0, 2, 1], [2, 1, 2, 1]],
        [["Name"], ["Value"]],
        {"2:1": [10, 20, 30, 40], "4:1": [10, 60, 30, 80]},
        verified_numeric_positions=frozenset({(2, 1), (4, 1)}),
    )
    reduced = compact_grid(grid)
    assert reduced.cells == [["Name", "Value"], ["A", "1"], ["B", "2"]]
    assert reduced.header_rows == 1
    assert reduced.verified_numeric_positions == {(1, 1), (2, 1)}
    assert set(reduced.value_boxes) == {"1:1", "2:1"}


def test_source_numeric_columns_split_packed_grid() -> None:
    words = []
    for y in (0.2, 0.35, 0.5, 0.65, 0.8):
        for x in (0.35, 0.55, 0.75):
            words.append(
                dict(
                    x=x,
                    y=y,
                    box=[x - 0.03, y - 0.015, x + 0.03, y + 0.015],
                    numeric=True,
                    text="123",
                )
            )
        words.append(
            dict(
                x=0.1,
                y=y,
                box=[0.04, y - 0.015, 0.17, y + 0.015],
                numeric=False,
                text="Label",
            )
        )
    edges = source_column_edges([0, 1], words, 0.1, 0.9)
    assert len(edges) == 5
    assert 0.17 < edges[1] < 0.32
    assert 0.38 < edges[2] < 0.52
    assert 0.58 < edges[3] < 0.72


def test_source_numeric_columns_preserve_split_year_range_labels() -> None:
    words = []
    for i, y in enumerate((0.2, 0.35, 0.5, 0.65, 0.8)):
        for text, x0, x1, numeric in (
            (str(2015 + i), 0.04, 0.09, True),
            ("/", 0.09, 0.10, False),
            (str(2016 + i), 0.10, 0.15, True),
            ("123", 0.32, 0.38, True),
            ("456", 0.52, 0.58, True),
            ("789", 0.72, 0.78, True),
        ):
            words.append(dict(x=(x0 + x1) / 2, y=y,
                              box=[x0, y - 0.015, x1, y + 0.015],
                              numeric=numeric, text=text))
    edges = [0, 0.25, 0.45, 0.65, 1]
    assert source_column_edges(edges, words, 0.1, 0.9) == edges


def test_repair_same_grid_only_changes_source_verified_numbers() -> None:
    bounds = pymupdf.Rect(0, 0, 100, 100)
    old = Table(
        1,
        "table",
        tuple(bounds),
        "old",
        [["A", "B"], ["10", "20"], ["30", "-."], ["40", "50"]],
        1,
        [["A"], ["B"]],
        "x.csv",
    )
    grid = RecoveredGrid(
        bounds,
        [["A", "B"], ["10", "20"], ["30", "-3.3"], ["40", "50"]],
        1,
        [],
        [["A"], ["B"]],
        {"2:1": [10, 20, 30, 40]},
        verified_numeric_positions=frozenset(
            (r, c) for r in range(1, 4) for c in range(2)
        ),
    )
    fixed = repair_same_grid(old, grid)
    assert (
        fixed is not None
        and fixed.cells[2][1] == "-3.3"
        and fixed.cells[0] == old.cells[0]
    )
    assert fixed.value_boxes["2:1"] == [10, 20, 30, 40]


def test_numeric_evidence_rejoins_touching_decimal_and_year_fragments() -> None:
    from decimal import Decimal

    fragments = [
        ("0", 10, 15),
        (".4", 15, 23),
        ("2018", 40, 60),
        ("/", 60, 62),
        ("2019", 62, 82),
        ("10", 100, 110),
        ("-", 125, 127),
        ("20", 145, 155),
    ]
    words = [
        (pymupdf.Rect(a, 10, b, 20), text, (a + b) / 2, 15) for text, a, b in fragments
    ]
    assert lexical_numeric_tokens(words) == {
        Decimal("0.4"): 1,
        Decimal(10): 1,
        Decimal(20): 1,
    }


def test_recovery_keeps_locator_and_rejects_missing_numeric_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pymupdf.open() as pdf:
        native = _draw_table(pdf)
        region = pymupdf.Rect(30, 30, 270, 130)
        grid = NativePage(native).read_grid(
            [30, 110, 190, 270], [30, 55, 80, 105, 130], 2, [[0, 0, 2, 1], [0, 1, 1, 2]]
        )
        assert grid is not None
        old = Table(
            1,
            "page:1:table:0",
            tuple(region),
            "Original",
            [["Item", "Years"], ["", "2024 2025"], ["A", "10 20"], ["B", "30 40"]],
            2,
            [["Item"], ["Years"]],
            "table.csv",
        )
        source = Page(
            0, "Original", "extracted", [old], native.rect.width, native.rect.height
        )
        monkeypatch.setattr(
            "s3dyeh.table_structure._proposals", lambda *_: [region]
        )
        model = SimpleNamespace(recover=lambda *_: grid)
        result = recover_page(model, native, source, [], False)
        assert result.tables[0].locator == old.locator
        assert result.tables[0].cell_spans == grid.spans
        assert result.tables[0].cells == grid.cells
        assert result.processing["table_structure_v2"]["accepted"] == 1
        incomplete = replace(grid, cells=[*grid.cells[:3], ["B", "30", ""]])
        result = recover_page(
            SimpleNamespace(recover=lambda *_: incomplete), native, source, [], False
        )
        assert result.tables == [old]
        assert result.processing["table_structure_v2"]["accepted"] == 0
        correct = replace(
            old, cells=grid.cells, header_row_count=2, cell_spans=grid.spans
        )
        bad = replace(
            grid,
            cells=[
                ["Item", "Years"],
                ["", "2024 2025"],
                ["A", "10 20"],
                ["B", "30 40"],
            ],
            spans=[],
        )
        result = recover_page(
            SimpleNamespace(recover=lambda *_: bad),
            native,
            replace(source, blocks=[correct]),
            [],
            False,
        )
        assert result.tables == [correct]
        assert (
            result.processing["table_structure_v2"]["rejected"][
                "collapsed_numeric_cells"
            ]
            == 1
        )


def test_detached_header_recovery_preserves_styled_cell_coordinates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pymupdf.open() as pdf:
        native = pdf.new_page(width=300, height=400)
        header = Table(
            1, "page:1:table:0", (30, 10, 270, 30), "2022 | 2023 | 2024",
            [["2022", "2023", "2024"]], 1, [["2022"], ["2023"], ["2024"]], "header.csv",
            cell_styles={"0,0": "bold"},
        )
        rows = [[str(100 + r), str(200 + r), str(300 + r)] for r in range(14)]
        for r, row in enumerate(rows):
            for x, value in zip((40, 120, 200), row, strict=True):
                native.insert_text((x, 50 + r * 20), value)
        body = Table(
            1, "page:1:table:1", (30, 35, 270, 330), "Body",
            rows, 1, [[], [], []], "body.csv",
            cell_styles={"13,0": "italic"},
            value_boxes={"13:1": [120, 290, 140, 310]},
            number_notes={"13:2": "Source note"},
        )
        page = Page(0, "Source", "extracted", [header, body], 300, 400)
        monkeypatch.setattr("s3dyeh.table_structure._proposals", lambda *args, **kwargs: [])
        result = recover_page(SimpleNamespace(source_reconstruction=True), native, page, [], False)
        (joined,) = result.tables
        assert joined.cells == header.cells + body.cells
        assert joined.cell_styles == {"0,0": "bold", "14,0": "italic"}
        assert joined.value_boxes == {"14:1": [120, 290, 140, 310]}
        assert joined.number_notes == {"14:2": "Source note"}


def test_configured_backend_is_called_by_both_public_entry_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = tmp_path / "text.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((30, 60), "Native source evidence")
        pdf.save(file)
    config = tmp_path / "pdf.json"
    config.write_text(
        json.dumps({"version": 1, "local": {"tableStructureDirectory": "table-model"}})
    )
    calls = []
    monkeypatch.setattr(
        "s3dyeh.table_structure.TableStructureModel", lambda directory: directory
    )

    def page_hook(
        model: Path,
        native: pymupdf.Page,
        page: Page,
        regions: list,
        images: bool,
        **kwargs: Any,
    ) -> Page:
        calls.append(("page", model, native.number))
        return page

    def unit_hook(
        model: Path, native: pymupdf.Page, units: list[dict], plan: dict
    ) -> list[dict]:
        calls.append(("units", model, native.number))
        return units

    monkeypatch.setattr("s3dyeh.table_structure.recover_page", page_hook)
    monkeypatch.setattr("s3dyeh.table_structure.recover_units", unit_hook)
    parse(file, tier="auto", ocr_mode="txt", image_analysis=False, config=config)
    with use_pdf_runtime(config):
        assert load_pdf_runtime().table_structure_dir == str(tmp_path / "table-model")
        result = extract_pdf_document(file)
    assert result["ok"]
    assert (
        result["parserVersions"]["pdf-table-structure"]
        == "table-transformer-v2-native-geometry"
    )
    assert calls == [
        ("page", tmp_path / "table-model", 0),
        ("units", tmp_path / "table-model", 0),
    ]
