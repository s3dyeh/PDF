import pytest

from realsoft_pdf import Block, Page, ParseResult, PreIngestionDocument, Table


def trade(units: str = "مليون ر.ع\nMn. R.O", note: str = "مبدئي⁽¹⁾\n⁽¹⁾ Provisional") -> PreIngestionDocument:
    cells = [
        ["Item", "2024⁽¹⁾", "2023", "البيان"],
        ["Merchandise Exports:-", "25,054", "22,896", "الصادرات السلعية:-"],
        ["Imports", "١٢٫٣٤", "14", "الواردات"],
    ]
    blocks = [
        Block(1, "label", None, units, role="unit"),
        Table(1, "trade", None, "", cells, 1, [], "trade.csv"),
        Block(1, "note", None, note),
    ]
    return ParseResult([Page(0, "", "extracted", blocks)], page_sources=((176, 0, 10),)).pre_ingest()


def test_semantic_facts_reference_the_unit_and_matching_footnote_only() -> None:
    evidence = trade()
    exports, earlier, imports, _ = [f for f in evidence.table_facts if "numeric_value" in f]
    assert exports["subject_ar"] == "الصادرات السلعية"
    assert exports["subject_en"] == "Merchandise Exports"
    assert exports["year"] == 2024 and exports["source_page"] == 176
    assert exports["value"] == "25,054" and exports["numeric_value"] == "25054"
    assert exports["unit"] == "مليون ريال عماني" and exports["currency"] == "OMR"
    assert exports["scale"] == 1000000 and exports["normalized_value"] == "25054000000"
    assert exports["unit_source"] == "label"
    assert exports["data_status"] == "provisional"
    assert exports["status_passage_id"] == evidence.passages[-1]["id"]
    assert "data_status" not in earlier
    assert imports["normalized_value"] == "12340000.00" and imports["value"] == "١٢٫٣٤"


@pytest.mark.parametrize("note", ["(2) Revised", "(1) Provisional\n(1) Revised", "Provisional", "2024 is revised"])
def test_unknown_units_and_ambiguous_status_are_not_guessed(note: str) -> None:
    evidence = trade("USD / OMR", note)
    for fact in evidence.table_facts:
        assert not {"scale", "currency", "normalized_value", "data_status"}.intersection(fact)
    assert any("numeric_value" in f for f in evidence.table_facts)


def test_column_unit_beats_caption_and_percent_values_remain_percentage_points() -> None:
    cells = [["Item", "Revenue (thousand USD)", "Growth %", "Count"], ["Trading", "-1.50", "١٢٫٥٪", "7"]]
    blocks = [Block(1, "u", None, "مليار ريال عماني", role="unit"), Table(1, "t", None, "", cells, 1, [], "t.csv")]
    doc = ParseResult([Page(0, "", "extracted", blocks)]).pre_ingest()
    revenue, growth, count = [f for f in doc.table_facts if "numeric_value" in f]
    assert revenue["normalized_value"] == "-1500.00" and revenue["currency"] == "USD"
    assert growth["normalized_value"] == "12.5" and "currency" not in growth
    assert count["unit_kind"] == "count" and count["scale"] == 1
    assert "currency" not in count


def test_explicit_scale_and_revised_marker() -> None:
    evidence = trade("billion USD", "(١) Revised")
    fact = next(f for f in evidence.table_facts if "numeric_value" in f)
    assert fact["data_status"] == "revised"
    assert fact["scale"] == 10**9 and fact["currency"] == "USD"


def test_paired_edge_labels_and_measure_specific_units() -> None:
    cells = [
        ["Points of Entry", "القيمة\nValue", "الوزن\nWeight", "منافذ العبور"],
        ["Sea", "25", "13", "البحر"],
        ["Air", "11", "17", "الجو"],
    ]
    blocks = [
        Block(1, "unit", None, "القيمة: (000) ر. ع.\nValue: (000) R.O.\nWeight: (000) Ton", role="unit"),
        Table(1, "t", None, "", cells, 1, [], "t.csv"),
    ]
    doc = ParseResult([Page(0, "", "extracted", blocks)]).pre_ingest()
    value, weight = [f for f in doc.table_facts if "numeric_value" in f and f["row"] == 1]
    assert value["subject_ar"] == "البحر" and value["subject_en"] == "Sea"
    assert value["currency"] == "OMR" and value["normalized_value"] == "25000"
    assert weight["unit_kind"] == "ton" and weight["normalized_value"] == "13000"
    assert "currency" not in weight and value["unit_source"] == "unit"
    assert doc.search_facts("Sea weight OMR") == []
    assert doc.search("Sea weight OMR") == []


def test_weight_label_inside_merged_row_does_not_scale_unrelated_measure() -> None:
    cells = [
        ["Points of Entry", "Weight", "Value", "منافذ العبور"],
        ["الوزن:(000) طن\n(000)Ton", "", "", ""],
        ["I. Sea:-", "42,248", "7", "I. البحرية:-"],
        ["II. Air", "22", "8", "II. الجوية"],
    ]
    t = Table(1, "ports", None, "", cells, 1, [], "ports.csv", cell_spans=[[1, 0, 1, 4]])
    doc = ParseResult([Page(0, "", "extracted", [t])]).pre_ingest()
    weight, value = [f for f in doc.table_facts if "numeric_value" in f and f["row"] == 2]
    assert weight["subject_ar"] == "البحرية" and weight["subject_en"] == "Sea"
    assert weight["normalized_value"] == "42248000" and weight["unit_source"] == "ports:row:1"
    assert "scale" not in value
