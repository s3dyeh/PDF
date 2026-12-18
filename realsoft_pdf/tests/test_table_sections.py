"""Nested row axes and bidirectional header regression tests."""
from realsoft_pdf import Page, ParseResult, Table
from realsoft_pdf.table_sections import repair_headers, section_paths


def ingest(rows, paths=None, spans=None, headers=1):
    table = Table(1, "t", None, "", rows, headers, paths or [], "t.csv", cell_spans=spans or [])
    return ParseResult([Page(0, "", "extracted", [table])]).pre_ingest()


def numeric(doc, row, col=1):
    return next(f for f in doc.table_facts if f["row"] == row and f["column"] == col and "numeric_value" in f)


def parents(fact):
    return [s["value"] for s in fact.get("section_labels", []) if s["column"] == 0]


def test_rollup_ancestors_reach_search_without_parent_numbers():
    rows = [["Item", "2024", "2023", "البيان"]]
    for name in ("North", "South", "East"):
        rows.extend([
            [name, "100", "130", "قطاع"],
            ["Current", "40", "50", "جارية"],
            ["Investment:", "60", "80", "استثمارية:"],
            ["- Development", "23", "26", "- إنمائية"],
            ["- Capital", "37", "54", "- رأسمالية"],
        ])
    doc = ingest(rows)
    fact = numeric(doc, 9)
    assert parents(fact) == ["South", "Investment:"]
    assert fact["parent_section_row"] == 6 and fact["section_row"] == 8
    assert "South" in fact["embedding_text_en"] and "North" not in fact["embedding_text_en"]
    assert "100" not in fact["embedding_text_en"]
    assert parents(numeric(doc, 12)) == ["East"]
    assert not parents(numeric(doc, 11))
    assert doc.quality_report["numeric_cells"] == 30


def test_early_blank_and_terminal_total():
    rows = [
        ["Item", "2024", "2023", "البيان"],
        ["Airport A:-", "", "", "مطار أ:-"],
        ["", "", "", ""],
        ["Arrivals", "3", "4", "قادمة"],
        ["Passengers", "", "", "الركاب"],
        ["Arrivals", "18", "37", "قادمون"],
        ["Airport B:-", "", "", "مطار ب:-"],
        ["Arrivals", "5", "7", "قادمة"],
        ["Grand Total", "8", "11", "الإجمالي العام"],
    ]
    doc = ingest(rows)
    assert parents(numeric(doc, 3)) == ["Airport A:-"]
    assert parents(numeric(doc, 5)) == ["Airport A:-", "Passengers"]
    assert parents(numeric(doc, 7)) == ["Airport B:-"]
    assert not parents(numeric(doc, 8))


def test_no_crossing_held_rows_or_unrelated_pairs():
    rows = [
        ["Class", "2024", "2023", "الفئة"],
        ["North", "9", "17", "الشمال"],
        ["Male", "6", "8", "ذكور"],
        ["Female", "3", "9", "إناث"],
        ["South", "17", "22", "الجنوب"],
        ["Male", "6", "8", "ذكور"],
        ["Female", "11", "14", "إناث"],
    ]
    info = ingest(rows).tables[0]
    assert section_paths(info)[3] == [1]
    next(q for q in info["row_quality"] if q["row"] == 2)["status"] = "withheld"
    assert not section_paths(info).get(3)
    rows[1][1], rows[4][1] = "123", "456"
    assert not parents(numeric(ingest(rows), 3))


def test_reversed_latin_header_band_needs_corroboration():
    paths = [["Item"], ["latoT الإجمالي"], ["tacsuM مسقط"], ["htroN\nشمال\nhanitaB-lA الباطنة"], ["البيان"]]
    assert repair_headers(paths[:3]) == paths[:3]
    rows = [[p[0] for p in paths], ["Cases", "8", "5", "3", "حالات"]]
    doc = ingest(rows, paths)
    assert doc.tables[0]["source_column_paths"] == paths
    assert "Al-Batinah North" in numeric(doc, 1, 3)["column_path"][0]
    assert rows[0][2] == "tacsuM مسقط"


def test_explicit_spans_complete_leaf_paths_only():
    rows = [["Region", "2024", "", "2023", "", "المنطقة"],
            ["", "Men", "Women", "Men", "Women", ""],
            ["East", "2", "3", "4", "5", "الشرق"]]
    paths = [["Region"], ["Men"], ["Women"], ["Men"], ["Women"], ["المنطقة"]]
    doc = ingest(rows, paths, [[0, 1, 1, 2], [0, 3, 1, 2]], 2)
    assert numeric(doc, 2, 2)["column_path"] == ["2024", "Women"]
    assert numeric(doc, 2, 4)["column_path"] == ["2023", "Women"]
    assert ingest(rows, paths, [], 2).tables[0]["column_paths"][2] == ["Women"]


def test_currency_subject_cannot_inherit_buying_measure():
    rows = [["Foreign Currency", "2024", "2023", "العملة"],
            ["Buying Euro", "3", "4", "شراء اليورو"],
            ["Selling", "4", "5", "بيع"],
            ["Buying Pound", "7", "6", "شراء الجنيه"],
            ["Selling", "9", "8", "بيع"]]
    fact = numeric(ingest(rows), 4)
    assert parents(fact) == ["Pound"] and fact["subject_en"] == "Selling"
    assert "Buying" not in fact["embedding_text_en"]
    assert fact["section_labels"][0]["source_value"] == "Buying Pound"


def test_mirrored_band_does_not_become_a_measure():
    rows = [["Capital", "2024", "2023", "رأس المال"],
            ["0-99", "30", "20", "99-0"],
            ["100-199", "15", "16", "199-100"]]
    assert numeric(ingest(rows), 1)["subject_en"] == "0-99"


def test_partial_row_keeps_heading_but_cannot_become_parent():
    rows = [["Item", "2024", "2023", "البيان"],
            ["Port A", "", "", "ميناء أ"], ["January", "20", "21", "يناير"],
            ["Port B", "", "", "ميناء ب"], ["January", "30", "31", "يناير"]]
    info = ingest(rows).tables[0]
    review = next(q for q in info["row_quality"] if q["row"] == 2)
    review.update(status="partial", excluded_columns=[1])
    paths = section_paths(info)
    assert paths[2] == [1] and paths[4] == [3]
    review["excluded_columns"] = [0]
    assert not section_paths(info)[2]


def test_wrapped_label_with_detached_numeric_row():
    rows = [["Item", "2024", "2023", "البيان"],
            ["Aid :-\n- Cases", "", "", "المساعدات:-\n- الحالات"],
            ["", "10", "30", ""], ["- Amount", "40", "70", "- المبلغ"],
            ["Other", "90", "88", "أخرى"]]
    doc = ingest(rows)
    cases = numeric(doc, 2)
    assert cases["subject_en"] == "- Cases"
    assert cases["row_labels"][0]["source_line"] == 1
    assert parents(cases) == parents(numeric(doc, 3)) == ["Aid :-"]
    assert not parents(numeric(doc, 4))


def test_missing_last_year_label_requires_two_complete_cycles():
    from realsoft_pdf.table_sections import complete_year_spans

    rows = [[title if year == "2022" else "", year, "5", "6", year, title if year == "2022" else ""]
            for title in ("A", "B", "Total") for year in ("2022", "2023", "2024")]
    info = {"cells": rows, "row_quality": [{"row": i, "status": "ready", "excluded_columns": []} for i in range(9)]}
    origins = {(i, c): i - i % 3 for i in range(8) if i % 3 for c in (0, 5)}
    rows[-1][1] = "2025"
    complete_year_spans(info, origins)
    assert (8, 0) not in origins
    rows[-1][1] = "2024"
    complete_year_spans(info, origins)
    assert origins[8, 0] == origins[8, 5] == 6
