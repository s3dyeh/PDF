"""Regression cases for Markdown-only retrieval, with no question templates."""

import pytest

from realsoft_pdf import Block, Image, Page, ParseResult, Table, rag_markdown


def report(*tables: Table) -> ParseResult:
    pages = [
        Page(i, "", "extracted", [Block(i + 1, "units", None, "million OMR", role="unit"), table])
        for i, table in enumerate(tables)
    ]
    return ParseResult(pages)


def test_repeated_code_and_name_stay_with_all_periods() -> None:
    grid = Table(
        1,
        "t",
        None,
        "",
        [
            ["Class", "Weight", "Years", "الفئة"],
            ["Class 91", "50", "2017", "فئة 91"],
            ["Copper", "52", "2018", "نحاس"],
            ["", "58", "2019", ""],
            ["Class 93", "70", "2017", "فئة 93"],
            ["Cotton", "76", "2018", "قطن"],
            ["", "77", "2019", ""],
        ],
        1,
        [],
        "sample.csv",
        cell_spans=[[r, c, 2, 1] for r in (2, 5) for c in (0, 3)],
    )
    evidence = report(grid).pre_ingest()
    for detailed in (False, True):
        pieces = evidence.rag_markdown(detailed=detailed, separator="///").split("///")
        part = next(c for c in pieces if "### Class = Copper" in c and "Years = 2018" in c)
        assert "Class 91" in part and "فئة 91" in part and "Weight = 52" in part
        heading = next(line for line in part.splitlines() if line.startswith("###"))
        assert "Cotton" not in heading and "Class 93" not in heading
        assert "2017 (50)" in part
    next(p for p in evidence.passages if p.get("row") == 1)["requires_review"] = True
    row = next(c for c in evidence.rag_markdown(separator="///").split("///") if "### Class = Copper" in c)
    assert "Class 91" not in next(line for line in row.splitlines() if line.startswith("###"))


def test_ranking_separates_amounts_and_changes() -> None:
    grid = Table(
        1,
        "t",
        None,
        "",
        [
            ["Item", "2022", "2023"],
            ["Blue", "2", "9"],
            ["Red", "12", "13"],
            ["Gold", "5", "4"],
            ["Total", "19", "26"],
        ],
        1,
        [],
        "sample.csv",
    )
    pieces = report(grid).render("rag_md", detailed=False, separator="@@@").split("@@@")
    top = next(c for c in pieces if "Largest listed values" in c and "2023" in c)
    assert top.index("Red = 13") < top.index("Blue = 9") < top.index("Gold = 4")
    assert "50.00%" in top and "Total = 26" not in top
    delta = next(c for c in pieces if "Change ranked" in c)
    assert delta.index("Blue") < delta.index("Red") < delta.index("Gold")
    assert "2 → 9 · +7" in delta


def test_same_label_shows_independent_scopes_and_avoids_aggregate_joins() -> None:
    def table(page: int, name: str, value: str) -> Table:
        rows = [
            [name, "%", "2024", "%", "2023", "الدولة"],
            ["1 . Amber", "60", value, "65", "15", "١. أصفر"],
            ["2 . Other", "40", "9", "35", "10", "٢. أخرى"],
        ]
        return Table(page, name, None, "", rows, 1, [], f"{name}.csv")

    doc = report(table(1, "Supplier", "18"), table(2, "Destination", "32"))
    pieces = doc.render("rag_md", detailed=False, separator="@@@").split("@@@")
    joined = [c for c in pieces if "لا تجمع" in c and "2024" in c]
    assert len(joined) == 1
    assert all(s in joined[0] for s in ("Amber", "2024 = 18", "2024 = 32", "T1.1", "T2.1"))
    assert "Other" not in joined[0]


def test_only_supported_numbered_formulas_get_breakdowns() -> None:
    rows = [["Item", "2024"], ["A. Result (1+2)", "30.0"], ["1 - North", "22.0"], ["2 - South", "8.0"]]
    grid = Table(1, "t", None, "", rows, 1, [], "sample.csv")
    data = report(grid).pre_ingest().to_dict()
    part = next(c for c in rag_markdown(data, separator="@@@").split("@@@") if "Component breakdown" in c)
    assert "North = 22.0" in part and "South = 8.0" in part and "30.0" in part
    next(p for p in data["passages"] if p.get("row") == 2)["requires_review"] = True
    assert "Component breakdown" not in rag_markdown(data)
    rows[1][1] = "100.0"
    assert "Component breakdown" not in report(grid).render("rag_md")


@pytest.mark.parametrize("date,expected", [("2021", "2021"), ("2020\n2021", "")])
def test_chart_dates_require_one_period(date: str, expected: str) -> None:
    chart = Image(
        1,
        "f",
        None,
        f"الحصص\nShares\n{date}\nFirst\n23%",
        "x.png",
        1,
        1,
        b"",
        role="chart",
        visual_rows=[["Name", "Share"], ["First", "23%"]],
        chart_data={"series": [{"method": "printed"}]},
    )
    text = ParseResult([Page(0, "", "extracted", [chart])]).render("rag_md", detailed=False)
    assert ("2021" in text) == bool(expected)
    assert "23%" in text
