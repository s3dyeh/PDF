from __future__ import annotations

import pymupdf
import pytest

from s3dyeh import Image, Page, ParseResult, Table
from s3dyeh.chart_review import point_audit
from s3dyeh.charts import Plot
from s3dyeh.evidence_review import screen_suggestion


def _plot(labels: list[str], name: str = "Revenue", million: bool = True) -> Plot:
    lines = []
    for title, values in [(name, [10, 8, 12, 11]), ("Expenses", [9, 7, 9, 10])]:
        lines.append(
            dict(
                kind="bar",
                label=title,
                legend={"label": title},
                axes=[{"side": "left", "slope": -10, "origin": 200, "min": 0, "max": 20}],
                points=[[i * 15, 200 - 10 * v] for i, v in enumerate(values)],
            )
        )
    return Plot(
        pymupdf.Rect(0, 120, 260, 240), "bar", labels, lines, printed_unit="Mn. R.O" if million else "", page_number=1
    )


def _table(labels: list[str]) -> Table:
    rows = [
        ["Item", *labels],
        ["Revenue", "10,000", "8,000", "12,000", "11,000"],
        ["Expenses", "9,000", "7,000", "9,000", "10,000"],
    ]
    return Table(1, "table", (0, 0, 250, 105), "", rows, 1, [], "a.csv")


@pytest.mark.parametrize("problem", ["none", "wrong_label", "no_unit", "wrong_page", "one_bad_point", "wrong_printed"])
def test_unit_change_needs_independent_confirmation(problem: str) -> None:
    labels = ["2019", "2020", "2021", "2022"]
    t = _table(labels)
    p = _plot(labels, name="Unknown" if problem == "wrong_label" else "Revenue", million=problem != "no_unit")
    if problem == "wrong_page":
        p.page_number = 2
    if problem == "one_bad_point":
        p.series[0]["points"][2][1] += 5
    if problem == "wrong_printed":
        p.series[0]["printed"] = ["10.0", "8.0", "12.1", "11.0"]
    p.reconcile([t])
    if problem == "none":
        assert p.exact[-1] == ["2022", "11,000", "10,000"]
        assert all(s["source_divisor"] == 1000 and s["source_unit"] == "Mn. R.O" for s in p.series)
    else:
        assert all("source_divisor" not in s for s in p.series)


def test_academic_period_preserves_pair_and_requires_same_period_on_replay() -> None:
    labels = ["20/19", "21/20", "22/21", "23/22"]
    t = _table([*labels[:3], "⁽¹⁾23/22"])
    for row in t.cells[1:]:
        row[1:] = [s.split(",")[0] for s in row[1:]]
    plot = _plot(labels, million=False)
    plot.reconcile([t])
    assert plot.exact[-1] == ["23/22", "11", "10"]
    chart = Image(
        1,
        "fig",
        None,
        "",
        "chart.png",
        20,
        20,
        b"",
        role="chart",
        visual_rows=plot.exact,
        source_tables=plot.sources,
        chart_data=plot.metadata(),
    )
    doc = ParseResult([Page(0, "", "extracted", [t, chart])])
    assert doc.pre_ingest().figures[0]["verification"]["source_values_checked"] == 8
    t.cells[0][-1] = "22/23"
    assert doc.pre_ingest().figures[0]["requires_review"]


@pytest.mark.parametrize(
    ("cells", "reason"),
    [
        ([["Year", "A", "B"], ["2022", "0", "0"], ["2023", "0", "0"]], "geometry_mismatch"),
        ([["Year", "A", "B"], ["2022", "8", "4"], ["2022", "12", "7"]], "category_mismatch"),
        ([["Year", "A", "C"], ["2022", "8", "4"], ["2023", "12", "7"]], "legend_mismatch"),
        ([["Year", "A"], ["2022", "8"], ["2023", "12"]], "series_count_mismatch"),
        ([["Year", "B", "A"], ["2023", "7", "12"], ["2022", "4", "8"]], None),
    ],
)
def test_grid_checks_bind_labels_periods_and_geometry(cells: list, reason: str | None) -> None:
    chart = {
        "categories": ["2022", "2023"],
        "series": [
            {"label": "A", "estimates": [8, 12], "resolution": 0.3},
            {"label": "B", "estimates": [4, 7], "resolution": 0.5},
        ],
    }
    result = screen_suggestion(
        {"role": "chart", "chart_data": chart}, {"status": "candidate", "cells": cells, "requires_review": True}
    )
    assert result.get("reason") == reason and result["requires_review"]


def test_no_cross_check_for_ambiguous_or_quarantined_sources() -> None:
    chart = {
        "categories": ["2021", "2022", "2023", "2024"],
        "series": [{"label": "Exports", "estimates": [12, 13, 14, 16], "resolution": 0.5}],
    }
    fig = {"page": 1, "text": "Trade", "chart_data": chart}
    table = {
        "page": 1,
        "requires_review": False,
        "locator": "a",
        "id": "a",
        "cells": [["Exports", "12", "13", "14", "18"]],
        "column_paths": [["Item"], ["2021"], ["2022"], ["2023"], ["2024"]],
    }
    audit = point_audit(fig, [table])
    assert audit["counts"] == {"consistent": 3, "conflict": 1} and audit["review_only"]
    assert point_audit(fig, [table, table])["counts"] == {"unsupported": 4}
    table["requires_review"] = True
    assert point_audit(fig, [table])["counts"] == {"unsupported": 4}
    assert "visual_rows" not in fig


def test_pie_shares_are_derived_from_named_categories_and_a_printed_total() -> None:
    figure = {"page": 1, "text": "Library loans by category 2024", "chart_data": {
        "categories": ["Fiction", "Nonfiction", "Other"],
        "series": [{"kind": "pie", "values": ["50", "30", "20"]}],
    }}
    table = {"page": 1, "requires_review": False, "locator": "loans", "id": "loans",
             "caption_text": ["Library loans"], "column_paths": [["Item"], ["2024"]],
             "cells": [["Fiction", "50"], ["Nonfiction", "30"], ["Periodicals", "20"], ["Total", "100"]]}
    audit = point_audit(figure, [table])
    assert audit["counts"] == {"consistent": 3}
    assert [point["derived_share"] for point in audit["series"][0]["points"]] == ["50.0", "30.0", "20.0"]
    table["cells"][-1][-1] = "110"
    assert point_audit(figure, [table])["counts"] == {"printed": 3}
