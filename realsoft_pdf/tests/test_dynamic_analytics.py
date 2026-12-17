import json
from pathlib import Path

import pytest

from realsoft_pdf import Block, Page, ParseResult, PreIngestionDocument, Table, compare, parse


def evidence(rows: list[list[str]], **options: bool) -> PreIngestionDocument:
    book = ParseResult([Page(0, "", "extracted", [Table(1, "t", None, "", rows, 1, [], "t.csv")])])
    return book.pre_ingest(**options)


def test_unknown_schema_roundtrip_and_pivot(tmp_path: Path) -> None:
    rows = [
        ["Kiln", "Glaze", "Interval", "Lustre", "Wear"],
        ["Atlas", "Apricot", "Q1 2024", "2.50", "8"],
        ["Atlas", "Apricot", "Q2 2024", "3.75", "6"],
        ["Saffron", "Apricot", "Q1 2024", "2.50", "5"],
        ["Saffron", "Apricot", "Q2 2024", "5", "3"],
        ["Atlas", "Amber", "Q2 2024", "13", "5"],
    ]
    result = evidence(rows)
    a = result.analytics
    assert {m["label"] for m in a["measures"]} == {"Lustre", "Wear"}
    assert {d["label"] for d in a["dimensions"]} == {"Kiln", "Glaze", "quarter"}
    measure = next(m["id"] for m in a["measures"] if m["label"] == "Lustre")
    data = json.loads(result.to_json())
    assert data["analytics"] == a == evidence(rows, build_index=False, build_graph=False).analytics
    folder = result.save(tmp_path / "out")
    assert json.loads((folder / "analytics.json").read_text("utf8")) == a
    assert json.loads((folder / "semantic.json").read_text("utf8")) == result.semantic
    first, second = compare(data, measure, by="quarter", baseline="2024-Q1")
    assert [r["percent_change"] for r in first["rows"]] == ["0.000000", "50.000000"]
    assert second["rows"][1]["difference"] == "2.50"
    (group,) = result.compare(measure, by="Kiln", filters={"quarter": "2024-Q2", "Glaze": "Apricot"})
    assert [(r["label"], r["rank"]) for r in group["rows"]] == [("Atlas", 2), ("Saffron", 1)]
    assert all(r["citation"] and r["fact_id"] for r in group["rows"])
    assert group["axis_label"] == "Kiln" and group["measure_label"] == "Lustre"
    assert {"dimension": "Glaze", "member": "Apricot"} in group["context"]
    with pytest.raises(ValueError, match="dimension"):
        result.compare(measure, by="Product")
    with pytest.raises(ValueError, match="member"):
        result.compare(measure, by="Kiln", baseline="missing")
    data["analytics"]["observations"][0]["value"] = "9"
    with pytest.raises(ValueError, match="source fact"):
        compare(data, measure, by="Kiln")


def test_separate_measures_time_and_unknown_dimensions() -> None:
    rows = [["Folio", "Year", "Torque", "Offset"], ["Alpha", "2020", "0", "1"], ["Alpha", "2023", "9", "2"]]
    doc = evidence(rows)
    assert len(doc.analytics["observations"]) == 4
    mid = next(m["id"] for m in doc.analytics["measures"] if m["label"] == "Torque")
    (group,) = doc.compare(mid, by="year", baseline=2020)
    assert group["rows"][1]["percent_change"] is None
    assert group["rows"][1]["difference"] == "9"
    assert not doc.compare(mid, by="year", filters={"year": 2020})
    next(p for p in doc.passages if p["row"] == 1)["requires_review"] = True
    assert not doc.compare(mid, by="year")


def test_wide_arabic_percent_and_distinct_units() -> None:
    doc = evidence([["النوع", "٢٠٢٣", "٢٠٢٤"], ["ألف", "١٠٪", "١٢٪"], ["باء", "٥", "٦"]])
    assert len(doc.analytics["measures"]) == 2
    mid = next(m["id"] for m in doc.analytics["measures"] if m["unit"].get("unit_kind") == "percent")
    (group,) = doc.compare(mid, by="year", baseline=2023)
    assert group["rows"][1]["percentage_points"] == "2"
    assert "percent_change" not in group["rows"][1]


def test_repeated_subgroups_and_labels() -> None:
    doc = evidence(
        [
            ["Line", "2023", "2024"],
            ["Red", "10", "20"],
            ["X", "4", "10"],
            ["Y", "6", "10"],
            ["Blue", "30", "50"],
            ["X", "11", "13"],
            ["Y", "19", "37"],
        ]
    )
    m = next(m for m in doc.analytics["measures"] if len(m["dimension_ids"]) == 3)
    (group,) = doc.compare(m["id"], by="Line (group)", filters={"Line": "X", "year": 2024})
    assert [r["value"] for r in group["rows"]] == ["13", "10"]


def test_duplicate_coordinates_and_quarantine() -> None:
    doc = evidence([["Key", "Metric"], ["A", "11"], ["A", "10"], ["B", "13"]])
    assert doc.analytics["issues"] == {"conflicting_values": 2}
    assert not doc.compare(doc.analytics["measures"][0]["id"], by="Key")
    assert doc.quality_report["graph_relations"]["measures"] == 1
    held = evidence([["Item", "Value"], ["Hidden", "45 22 23"]])
    assert not held.analytics["observations"]
    assert "Hidden" not in json.dumps(held.analytics)
    assert not evidence([["X", "Y"], ["A", "2"]], extract_table_facts=False).analytics["observations"]


def test_members_graph_and_text_links_are_grounded() -> None:
    doc = ParseResult(
        [
            Page(
                0,
                "",
                "extracted",
                [
                    Block(1, "b", None, "Azure reflects light."),
                    Table(1, "t", None, "", [["Glaze", "2024", "2025"], ["Azure", "11", "13"]], 1, [], "t.csv"),
                ],
            )
        ]
    ).pre_ingest()
    edges = doc.knowledge_graph["edges"]
    kinds = {e["type"] for e in edges}
    assert {"measures", "has_dimension", "mentions", "member_of"} <= kinds
    (m,) = doc.semantic["mentions"]
    assert doc.sentences[0]["text"][m["start"] : m["end"]] == "Azure"
    assert len(doc.semantic["entities"][0]["member_candidates"]) == 1
    ids = {node["id"] for node in doc.knowledge_graph["nodes"]}
    assert all(e["source"] in ids and e["target"] in ids for e in edges)


def test_generated_relations_are_separate_from_observations() -> None:
    def model(prompt: str) -> str:
        row = json.loads(prompt.splitlines()[-1])[0]
        return json.dumps([dict(subject="Aurelia", predicate="coats", object="mica", sentence_ids=[row["id"]])])

    doc = parse(b"Aurelia coats mica.", file_suffix="txt").pre_ingest(generate=model)
    (edge,) = doc.semantic["candidate_edges"]
    assert edge["claim_id"] == doc.triples[0]["id"]
    assert edge["status"] == "candidate" and edge["type"] == "coats"
    assert "coats" not in doc.quality_report["graph_relations"]


def test_released_lists_are_candidates_even_without_generator() -> None:
    doc = parse(b"Samples: Moss, Clay and Ash.", file_suffix="txt").pre_ingest()
    assert len(doc.semantic["candidate_edges"]) == 3
    assert doc.quality_report["dangling_edges"] == 0
    assert "lists" not in doc.quality_report["graph_relations"]
    assert all(edge["status"] == "candidate" for edge in doc.semantic["candidate_edges"])
    assert doc.semantic["claims"][0]["sentence_ids"] == [doc.sentences[0]["id"]]


def test_depth_aliases_totals_and_ambiguous_baselines() -> None:
    doc = evidence(
        [
            ["Group", "2024", "الفئة"],
            ["Delta :-", "5", "دلتا:-"],
            ["Delta", "1", "دلتا"],
            ["Echo", "4", "ايكو"],
            ["Foxtrot :-", "8", "فوكس:-"],
            ["Tango", "8", "تانغو"],
            ["Total", "13", "الجملة"],
        ]
    )
    mid = doc.analytics["measures"][0]["id"]
    with pytest.raises(ValueError, match="ambiguous"):
        doc.compare(mid, by="Group", baseline="Delta")
    groups = doc.compare(mid, by="Group")
    assert {g["level"]: len(g["rows"]) for g in groups} == {0: 2, 1: 3}
    (group,) = doc.compare(mid, by="Group", filters={"Group": ["ايكو", "Tango"]}, baseline="Echo")
    assert group["rows"][1]["difference"] == "4"


def test_inferred_column_axis_and_independent_table_scopes() -> None:
    paths = [["Sample"], ["Faint", "Yield"], ["Bright", "Yield"]]
    rows = [["Sample", "Yield", "Yield"], ["A", "1", "2"], ["B", "10", "20"]]
    book = ParseResult(
        [
            Page(
                0,
                "",
                "extracted",
                [
                    Table(1, "a", None, "", rows, 1, paths, "a.csv"),
                    Table(1, "b", None, "", rows, 1, paths, "b.csv"),
                ],
            )
        ]
    )
    doc = book.pre_ingest()
    assert len(doc.analytics["datasets"]) == 2
    assert len(doc.analytics["measures"]) == 2
    groups = doc.compare(doc.analytics["measures"][0]["id"], by="header 1", baseline="Faint")
    assert [g["rows"][0]["difference"] for g in groups] == ["1", "10"]
    fid = doc.analytics["observations"][0]["fact_id"]
    assert all(f["table_id"] == doc.tables[0]["id"] for f in doc.related_facts(fid, "same_measure"))
