"""Regression coverage for annual panels, row dimensions and fact provenance."""

from realsoft_pdf import Page, ParseResult, Table
from realsoft_pdf.pre_ingestion import PreIngestionDocument


def _parse(cells: list[list[str]], paths: list[list[str]] | None = None) -> PreIngestionDocument:
    table = Table(1, "t", None, "", cells, 1, paths or [], "t.csv")
    return ParseResult([Page(0, "", "extracted", [table])]).pre_ingest()


def test_mirrored_year_is_not_published_as_a_measurement() -> None:
    rows = [
        ["Item & Year", "East", "West", "البيان والسنة"],
        ["Births", "", "", "المواليد"],
        ["2023", "15", "18", "2023"],
        ["2024", "16", "19", "2024"],
        ["Deaths", "", "", "الوفيات"],
        ["2023", "4", "2", "2023"],
        ["2024", "6", "3", "2024"],
    ]
    ev = _parse(rows)
    facts = [f for f in ev.table_facts if "numeric_value" in f]
    assert len(facts) == 8
    assert {f["column"] for f in facts} == {1, 2}
    assert facts[-1]["year"] == 2024 and facts[-1]["section_labels"][0]["value"] == "Deaths"
    assert "Deaths" in facts[-1]["embedding_text"]


def test_second_measure_panel_keeps_original_header_and_reconciles_every_year() -> None:
    rows = [
        ["Governorate", "Supply", "Production", "Supply", "Production", "المحافظة"],
        ["East", "5", "7", "2", "4", "الشرق"],
        ["West", "8", "11", "12", "14", "الغرب"],
        ["North", "3", "4", "6", "7", "الشمال"],
        ["Total Connections :", "", "65", "", "60", "إجمالي التوصيلات:"],
        ["East", "", "12", "", "14", "الشرق"],
        ["West", "", "40", "", "34", "الغرب"],
        ["North", "", "13", "", "12", "الشمال"],
    ]
    paths = [["Governorate"], ["Supply", "2024"], ["Production", "2024"],
             ["Supply", "2023"], ["Production", "2023"], ["المحافظة"]]
    ev = _parse(rows, paths)
    (fact,) = [f for f in ev.table_facts if f["row"] == 5 and f["column"] == 2]
    assert fact["year"] == 2024 and fact["source_column_path"] == paths[2]
    assert "Connections" in fact["measure"] and "Production" not in fact["measure"]
    assert "Connections" in fact["embedding_text_en"]
    assert fact["measure_row"] == 4
    rows[-1][4] = "11"
    assert "measure_panel" not in _parse(rows, paths).tables[0]


def test_age_bands_stay_attached_to_the_number() -> None:
    ev = _parse([["2024", "Mother's Age Group"], ["10", "19 - 15"], ["14", "24 - 20"], ["7", "29 - 25"]])
    facts = [f for f in ev.table_facts if "numeric_value" in f]
    assert [f["subject_en"] for f in facts] == ["19 - 15", "24 - 20", "29 - 25"]


def test_contents_and_symbols_keep_numeric_identifiers_searchable() -> None:
    for rows in (
        [["Table No.", "Contents", "Page No"], ["1", "Population", "27"], ["2", "Trade", "38"]],
        [["رقم الصفحة", "المحتــويــــــات"], ["27", "السكان"], ["38", "التجارة"]],
        [["Explanation of Symbols", "Symbol"], ["Zero", "0"], ["None", "-"]],
    ):
        ev = _parse(rows)
        assert any(f.get("identifier") for f in ev.table_facts)
        assert not any("numeric_value" in f for f in ev.table_facts)


def test_mirrored_single_ages_are_row_keys() -> None:
    rows = [["Age", "Students", "العمر"], ["8", "143", "8"], ["9", "120", "9"]]
    ev = _parse(rows)
    assert [f["numeric_value"] for f in ev.table_facts if "numeric_value" in f] == ["143", "120"]
    ev = _parse([["Region", "Age"], ["East", "28"], ["West", "39"]])
    assert [f["numeric_value"] for f in ev.table_facts if "numeric_value" in f] == ["28", "39"]


def test_repeated_period_heading_and_product_code_do_not_add_measures() -> None:
    ev = _parse([
        ["Input", "2024", "2023", "المنتج", ""],
        ["Oil", "20", "19", "نفط", ""],
        ["Products", "2024", "2023", "المنتجات", ""],
        ["M-95", "35", "33", "95", ""],
    ])
    assert [f["numeric_value"] for f in ev.table_facts if "numeric_value" in f] == ["20", "19", "35", "33"]
