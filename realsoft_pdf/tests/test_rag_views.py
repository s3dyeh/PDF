"""Regression cases for Markdown-only retrieval, with no question templates."""

import pytest

from realsoft_pdf import Block, Image, Page, ParseResult, Table, rag_markdown
from realsoft_pdf.evidence_chunks import _count


def report(*tables: Table) -> ParseResult:
    pages = [
        Page(i, "", "extracted", [Block(i + 1, "units", None, "million OMR", role="unit"), table])
        for i, table in enumerate(tables)
    ]
    return ParseResult(pages)


def test_plain_text_search_finds_year_panel_without_heading_weights() -> None:
    rows = [
        ["Class", "Soil", "Water", "Years", "المجموعة"],
        ["A", "212", "123", "2014", "أ"],
        ["A", "222", "125", "2015", "أ"],
        ["B", "213", "134", "2014", "ب"],
        ["B", "215", "128", "2015", "ب"],
        ["Total", "425", "257", "2014", "الجملة"],
        ["Total", "437", "253", "2015", "الجملة"],
    ]
    data = report(Table(1, "t", None, "", rows, 1, [], "sample.csv")).pre_ingest().to_dict()
    md = rag_markdown(data, detailed=False, separator="---split---")
    parts = md.replace("### ", "").split("---split---")
    # All row keywords have the same weight. Exact ties retain file order.
    words = {"Class", "Soil", "Water", "2014", "2015", "Total"}
    top = sorted(parts, key=lambda c: len(words.intersection(c.split())), reverse=True)[:3]
    summary = next(p for p in top if "Column totals" in p)
    assert "Soil | 425 | 437" in summary and "Water | 257 | 253" in summary
    assert "2014 (صف 6)" in summary and "2015 (صف 7)" in summary
    assert "PDF 1" in summary and "million OMR" in summary
    assert any("Class = B" in p and "Water | 134 | 128" in p for p in parts)
    assert all("### " not in part and _count(part) <= 256 for part in parts)
    next(p for p in data["passages"] if p.get("row") == 6)["requires_review"] = True
    redacted = rag_markdown(data, detailed=False)
    assert "Column totals" not in redacted and "437" not in redacted and "425" in redacted


def test_year_panel_rejects_mixed_measurements_or_conflicting_dates() -> None:
    rows = [
        ["Class", "Wells", "Fields", "Years", "المجموعة"],
        ["North", "205", "320", "2016", "شمال"],
        ["North", "210", "331", "2017", "شمال"],
        ["South", "110", "220", "2016", "جنوب"],
        ["South", "121", "225", "2017", "جنوب"],
    ]
    data = report(Table(1, "t", None, "", rows, 1, [], "sample.csv")).pre_ingest().to_dict()

    def render() -> str:
        return rag_markdown(data, detailed=False)

    assert "Wells | 205 | 210" in render()
    fact = next(f for f in data["table_facts"] if f["value"] == "210")
    old = fact.copy()
    fact["year"] = 2016
    assert "Wells | 205 | 210" not in render()
    fact.update(old)
    fact.update(unit_en="kg", unit_ar="كغ")
    assert "Wells | 205 | 210" not in render()
    assert "Fields | 220 | 225" in render()


def test_series_preserves_mixed_status_per_cell_and_currency_from_text() -> None:
    grid = Table(
        1,
        "t",
        None,
        "",
        [
            ["Item", "2007", "2008"],
            ["Travel:", "34", "42"],
            ["Local", "10", "21"],
            ["Rail", "24", "21"],
            ["Food:", "16", "18"],
            ["Lunch", "12", "14"],
            ["Snacks", "4", "4"],
            ["Total", "50", "60"],
            ["Margin", "80", "70"],
        ],
        1,
        [],
        "sample.csv",
    )
    blocks = [
        Block(1, "p", None, "Figures use US dollars.", role="text"),
        Block(1, "u", None, "million USD", role="unit"),
        grid,
    ]
    data = ParseResult([Page(0, "", "extracted", blocks)]).pre_ingest().to_dict()
    next(f for f in data["table_facts"] if f["value"] == "42")["data_status"] = "revised"

    def overview() -> str:
        return next(
            p for p in rag_markdown(data, detailed=False, separator="@@").split("@@") if "Annual comparison" in p
        )

    panel = overview()
    assert "million USD (US dollars)" in panel
    assert "Travel | 34 | 42 (revised)" in panel and "2008 (revised)" not in panel
    next(p for p in data["passages"] if p["role"] == "text")["requires_review"] = True
    assert "US dollars" not in overview()


def test_classification_grid_pairs_only_complete_same_unit_years() -> None:
    rows = [
        ["Label", "Current", "Prior", "Years", "البيان"],
        ["1. Group", "510", "250", "2015", "1. مجموعة"],
        ["1. Group", "511", "260", "2016", "1. مجموعة"],
        ["2. Band", "130", "120", "2015", "2. نطاق"],
        ["2. Band", "131", "121", "2016", "2. نطاق"],
    ]
    data = report(Table(1, "t", None, "", rows, 1, [], "sample.csv")).pre_ingest().to_dict()
    parts = rag_markdown(data, detailed=False, separator="***CUT***").split("***CUT***")
    grid = next(p for p in parts if "Compare group values" in p)
    assert "2015 → 2016" in grid and "PDF 1" in grid and "million OMR" in grid
    assert "510 → 511 | 250 → 260" in grid and "130 → 131 | 120 → 121" in grid
    fact = next(f for f in data["table_facts"] if f["value"] == "131")
    old = fact.copy()
    fact.update(unit_en="kg", unit_ar="كغ")
    assert "Compare group values" not in rag_markdown(data)
    fact.update(old)
    next(p for p in data["passages"] if p.get("row") == 4)["requires_review"] = True
    text = rag_markdown(data, detailed=False)
    assert "131" not in text and "Compare group values" not in text
    assert "511" in text and "130" in text


def test_published_parent_and_residual_are_not_ranked_as_peers() -> None:
    rows = [
        ["Type", "2011", "2012"],
        ["Category:", "85", "70"],
        ["Bees", "30", "45"],
        ["Ants", "35", "20"],
        ["Other", "20", "5"],
        ["Lamp:", "10", "20"],
        ["Green", "6", "8"],
        ["Gray", "4", "12"],
        ["Total", "95", "90"],
        ["Risk", "100", "99"],
    ]
    doc = report(Table(1, "t", None, "", rows, 1, [], "sample.csv"))
    parts = doc.render("rag_md", detailed=False, separator="===CUT===").split("===CUT===")
    card = next(p for p in parts if "Category · 2011 · Ranked items" in p)
    assert "Published total = 85" in card and "Aggregate excluded from ranking · Other = 20" in card
    assert card.index("Ants = 35") < card.index("Bees = 30") and "Gray" not in card
    series = next(p for p in parts if "Annual values" in p)
    assert "(2011 2012)" in series and "Category = 85 / 70" in series
    assert "Lamp = 10 / 20" in series and "Total = 95 / 90" in series


def test_rank_comparison_preserves_ties_and_year_order() -> None:
    rows = [
        ["Item", "%", "2013", "%", "2012", "النوع"],
        ["Paper", "50", "90", "20", "40", "ورق"],
        ["Tiles", "20", "36", "40", "80", "بلاط"],
        ["Wood", "30", "54", "40", "80", "خشب"],
        ["Total", "100", "180", "100", "200", "الجملة"],
    ]
    data = report(Table(1, "t", None, "", rows, 1, [], "sample.csv")).pre_ingest().to_dict()

    def ranks() -> list[str]:
        return [p for p in rag_markdown(data, detailed=False, separator="@@").split("@@") if "Rank change" in p]

    (card,) = ranks()
    assert "2012 → 2013" in card and "Paper / ورق = 90" in card
    assert "Tiles / بلاط = 80" in card and "Wood / خشب = 80" in card
    data["document"]["max_chunk_tokens"] = _count(card.split("- Wood")[0]) + 1
    assert not ranks()


def test_same_page_lists_keep_independent_titles_and_respect_review() -> None:
    blocks = [
        Block(1, str(i), None, s, role=role)
        for i, (role, s) in enumerate(
            [
                ("paragraph_title", "Instruments"),
                ("text", "- Sensor\n- Gauge"),
                ("paragraph_title", "الأدوات"),
                ("text", "- حساس\n- مقياس"),
            ]
        )
    ]
    data = ParseResult([Page(0, "", "extracted", blocks)]).pre_ingest().to_dict()

    def index() -> list[str]:
        return rag_markdown(data, separator="@@", detailed=False).split("@@")

    assert any("Instruments" in c and "الأدوات" in c and "Gauge" in c and "حساس" in c for c in index())
    next(p for p in data["passages"] if "Gauge" in p["text"])["requires_review"] = True
    assert all("Gauge" not in c for c in index())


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
