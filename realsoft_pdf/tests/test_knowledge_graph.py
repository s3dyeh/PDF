import json
from pathlib import Path

import pytest

from realsoft_pdf import Page, ParseResult, PreIngestionDocument, Table
from realsoft_pdf.tests.test_hierarchical_tables import _first, _last, _page
from realsoft_pdf.tests.test_semantic_facts import trade
from realsoft_pdf.tests.test_statistical_checks import _book


def _table(rows: list[list[str]]) -> ParseResult:
    table = Table(1, "t", None, "", rows, 1, [], "t.csv")
    return ParseResult([Page(0, "", "extracted", [table])])


def _fact(doc: PreIngestionDocument, row: int, column: int, page: int = 1) -> dict:
    return next(f for f in doc.table_facts if (f.get("source_page"), f["row"], f["column"]) == (page, row, column))


def _check_graph(doc: PreIngestionDocument) -> None:
    nodes, edges = doc.knowledge_graph["nodes"], doc.knowledge_graph["edges"]
    ids = {n["id"] for n in nodes}
    assert len(ids) == len(nodes) == doc.quality_report["graph_nodes"]
    assert len(edges) == doc.quality_report["graph_edges"]
    assert all(e["source"] in ids and e["target"] in ids for e in edges)
    assert {n["id"] for n in nodes if n["type"] == "fact"} == {f["id"] for f in doc.table_facts if "numeric_value" in f}


def test_annual_series_and_note_are_grounded_without_triples() -> None:
    doc = trade()
    _check_graph(doc)
    assert not doc.triples
    (current,) = doc.search_facts("الصادرات السلعية 2024")
    (earlier,) = doc.related_facts(current["id"])
    assert earlier["year"] == 2023 and earlier["value"] == "22,896"
    assert doc.related_facts(current["id"], "previous_year") == [earlier]
    assert doc.related_facts(earlier["id"], "next_year") == [current]
    assert doc.related_facts(current["id"], "same_subject") == [earlier]
    assert doc.related_facts(current["id"], "same_year")[0]["subject_ar"] == "الواردات"
    assert doc.related_facts(current["id"], "same_status")[0]["year"] == 2024
    links = {e["type"]: e for e in doc.knowledge_graph["edges"] if e["source"] == current["id"]}
    assert links["previous_year"]["normalized_change"] == "2158000000"
    assert links["supported_by"]["passage_id"] == current["status_passage_id"]
    assert links["in_row"]["target"] == current["parent_id"]
    assert {"has_subject", "has_unit", "in_year", "has_status", "in_series"} <= links.keys()
    assert not doc.related_facts("invalid")
    with pytest.raises(ValueError):
        doc.related_facts(current["id"], "unknown")
    with pytest.raises(ValueError):
        doc.related_facts(current["id"], limit=0)
    next(p for p in doc.passages if p["id"] == earlier["passage_id"])["requires_review"] = True
    assert not doc.related_facts(current["id"])


def test_different_units_duplicate_headers_and_year_gaps_are_not_neighbors() -> None:
    doc = _table([["Item", "2024", "2023", "2021"], ["East", "12%", "32", "29"]]).pre_ingest()
    assert not doc.related_facts(_fact(doc, 1, 1)["id"])
    current = _fact(doc, 1, 2)
    assert doc.related_facts(current["id"]) == [_fact(doc, 1, 3)]
    assert not doc.related_facts(current["id"], "previous_year")
    duplicate = _table([["Item", "2024", "2024", "2023"], ["East", "12", "13", "15"]]).pre_ingest()
    assert "previous_year" not in duplicate.quality_report["graph_relations"]


def test_vertical_years_are_separate_by_entity_and_measure() -> None:
    doc = _table(
        [
            ["Item", "Year", "Value", "Weight"],
            ["East", "2023", "11", "23"],
            ["West", "2023", "21", "14"],
            ["East", "2024", "12", "26"],
            ["West", "2024", "17", "19"],
        ]
    ).pre_ingest()
    latest = _fact(doc, 3, 2)
    assert doc.related_facts(latest["id"]) == [_fact(doc, 1, 2)]
    assert doc.related_facts(latest["id"], "same_row") == [_fact(doc, 3, 3)]
    assert doc.related_facts(latest["id"], "same_measure", limit=1) == [_fact(doc, 1, 2)]


def test_year_labels_are_not_comparable_observations() -> None:
    repeated = _table([["Item", "2024", "2023"], ["East", "2001", "1777"], ["Products", "2024", "2023"]]).pre_ingest()
    assert not repeated.related_facts(_fact(repeated, 2, 1)["id"])
    assert repeated.related_facts(_fact(repeated, 1, 1)["id"]) == [_fact(repeated, 1, 2)]
    mirrored = _table([["Type", "Amount", "النوع"], ["2023", "123", "2023"], ["2024", "2024", "2024"]]).pre_ingest()
    assert mirrored.related_facts(_fact(mirrored, 2, 1)["id"]) == [_fact(mirrored, 1, 1)]
    assert not mirrored.related_facts(_fact(mirrored, 2, 2)["id"])


def test_verified_components_across_pages_and_child_rows() -> None:
    doc = ParseResult([_first(), _page(2, "تابع Contd. ٧ - ١٠", _last())]).pre_ingest()
    _check_graph(doc)
    total = _fact(doc, 3, 2, 2)
    group = _fact(doc, 1, 2)
    assert doc.related_facts(total["id"], "components") == [group, _fact(doc, 1, 2, 2)]
    assert doc.related_facts(group["id"], "totals") == [total]
    assert doc.related_facts(group["id"]) == [_fact(doc, 1, 4)]
    pairs = {(e["source"], e["type"], e["target"]) for e in doc.knowledge_graph["edges"]}
    assert (doc.tables[1]["id"], "continues", doc.tables[0]["id"]) in pairs
    assert (_fact(doc, 3, 2)["parent_id"], "child_of", _fact(doc, 2, 2)["parent_id"]) in pairs


def test_ratios_have_ordered_operands_not_additive_components() -> None:
    doc = _table([["Group", "% Female", "Total", "Female", "Male"], ["A", "33.3", "3", "1", "2"]]).pre_ingest()
    share, total, female, male = [_fact(doc, 1, col) for col in range(1, 5)]
    assert doc.related_facts(share["id"], "numerator") == [female]
    assert doc.related_facts(share["id"], "denominator") == [total]
    assert doc.related_facts(total["id"], "as_denominator") == [share]
    assert not doc.related_facts(share["id"], "components")
    assert doc.related_facts(total["id"], "components") == [female, male]
    assert next(e for e in doc.knowledge_graph["edges"] if e["type"] == "has_numerator")["status"] == "rounded"


def test_alternative_decompositions_of_one_total_are_separable() -> None:
    paths = [["Age Group"]] + [
        [k, v] for k in ("Grand Total", "Expatriate", "Omani") for v in ("Total", "Female", "Male")
    ]
    rows = [["Age Group"] + ["Total", "Female", "Male"] * 3, ["15-19", "12", "6", "6", "7", "3", "4", "5", "3", "2"]]
    doc = _book(rows, paths).pre_ingest()
    total = next(f for f in doc.table_facts if f["value"] == "12")
    gender = doc.related_facts(total["id"], "components", rule="gender_total")
    nationality = doc.related_facts(total["id"], "components", rule="nationality_total")
    assert [f["value"] for f in gender] == ["6", "6"]
    assert [f["value"] for f in nationality] == ["7", "5"]


def test_failed_totals_cannot_leak_into_graph() -> None:
    rows = [["Item", "2024", "2023"], ["East", "5101", "30"], ["West", "7302", "40"], ["Total", "9999", "70"]]
    doc = _table(rows).pre_ingest()
    _check_graph(doc)
    assert all(f["column"] == 2 for f in doc.table_facts if "numeric_value" in f)
    assert {n["value"] for n in doc.knowledge_graph["nodes"] if n["type"] == "fact"} == {"30", "40", "70"}
    assert {n["year"] for n in doc.knowledge_graph["nodes"] if n["type"] == "year"} == {2023}
    assert doc.quality_report["graph_relations"]["has_component"] == 2
    assert not doc.related_facts(_fact(doc, 1, 2)["id"])
    held = _table([["Item", "Value"], ["Hidden", "45 22 23"]]).pre_ingest()
    assert not held.knowledge_graph["edges"] and "Hidden" not in json.dumps(held.knowledge_graph)


def test_exports_are_deterministic_and_independent_of_indexes(tmp_path: Path) -> None:
    doc = _table([["Item", "2024", "2023"], ["East", "10", "9"]])
    out = doc.pre_ingest(build_index=False)
    assert not out.index
    assert doc.render("pre_ingestion")["knowledge_graph"] == out.knowledge_graph
    out.save(tmp_path / "evidence")
    for name in ("nodes", "edges"):
        lines = (tmp_path / "evidence" / f"graph_{name}.jsonl").read_text(encoding="utf8").splitlines()
        assert list(map(json.loads, lines)) == out.knowledge_graph[name]
    off = doc.pre_ingest(build_graph=False)
    assert off.knowledge_graph == {"nodes": [], "edges": []}
    assert off.table_facts == out.table_facts and not off.related_facts(_fact(off, 1, 1)["id"])
    no_facts = doc.pre_ingest(extract_table_facts=False)
    _check_graph(no_facts)
    assert not any(n["type"] == "fact" for n in no_facts.knowledge_graph["nodes"])
