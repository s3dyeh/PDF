import json
from pathlib import Path

from realsoft_pdf import Block, Page, ParseResult, Table, rag_markdown


def _table(page: int, name: str, rows: list[list[str]]) -> Table:
    return Table(page, name, None, "", rows, 1, [], name + ".csv")


def test_local_measure_slices_round_trip_and_citations(tmp_path: Path) -> None:
    grid = _table(
        1,
        "first",
        [
            ["Kiln", "Glaze", "Period", "Lustre", "Wear"],
            ["Copper", "Pearl", "Q1 2024", "8", "15"],
            ["Copper", "Pearl", "Q2 2024", "10", "18"],
            ["Brick", "Pearl", "Q2 2024", "9", "4"],
            ["Brick", "Gold", "Q2 2024", "6", "7"],
        ],
    )
    doc = ParseResult(
        [Page(0, "", "extracted", [Block(1, "title", None, "Surface measurements", role="caption"), grid])]
    )
    evidence = doc.pre_ingest()
    profile = evidence.tables[0]["retrieval_metadata"]
    assert profile["title"] == "Surface measurements"
    assert profile["observation_count"] == 8
    assert profile["ref"] == "T1.1"
    assert all(c["table_ref"] == profile["ref"] for c in evidence.chunks if c["chunk_type"] == "table_row")
    axes = {a["label"]: a["dimension_id"] for a in profile["dimensions"]}
    measure = next(m for m in profile["measures"] if m["header"] == ["Lustre"])
    comparisons = [c for c in profile["comparisons"] if c["measure_id"] == measure["measure_id"]]
    assert {c["by"] for c in comparisons} == set(axes.values())
    time = next(c for c in comparisons if c["by"] == axes["quarter"])
    assert time["group_count"] == 1 and time["example"]["difference"] == "2"
    assert [x["value"] for x in time["example"]["points"]] == ["8", "10"]
    assert set(time["example"]["fact_ids"]) <= set(measure["fact_ids"])
    assert (
        json.loads((evidence.save(tmp_path / "bundle") / "tables.jsonl").read_text("utf8"))["retrieval_metadata"]
        == profile
    )
    assert rag_markdown(json.loads(evidence.to_json())) == evidence.rag_markdown()
    assert doc.pre_ingest(build_graph=False).tables[0]["retrieval_metadata"]["comparisons"] == profile["comparisons"]


def test_shared_labels_link_tables_without_combining_measurements() -> None:
    a = _table(1, "a", [["Surface", "2024"], ["Pearl", "7"], ["Rose", "5"]])
    b = _table(1, "b", [["Material", "2024"], ["Pearl", "120"], ["Amber", "80"]])
    doc = ParseResult([Page(0, "", "extracted", [a, b])]).pre_ingest()
    first, second = doc.tables
    pa = first["retrieval_metadata"]
    pb = second["retrieval_metadata"]
    assert pa["dataset_id"] != pb["dataset_id"]
    (link,) = pa["relations"]["shared_labels"]
    assert link["table_id"] == second["id"] and link["entity_ids"] == pa["entity_ids"]
    md = doc.rag_markdown(detailed=False, separator="===CUT===")
    guide = next(c for c in md.split("===CUT===") if "Table guide T1.1" in c)
    assert "Shared labels with T1.2" in guide and "Pearl" in guide
    assert "120" not in guide and "Amber" not in guide


def test_excluded_and_ambiguous_data_never_supply_table_comparisons() -> None:
    a = _table(1, "a", [["Texture", "Score"], ["Duplicate", "91"], ["Duplicate", "21"], ["Blue", "65"]])
    b = _table(1, "b", [["X", "Y"], ["Withheld", "45 22 23"]])
    doc = ParseResult([Page(0, "", "extracted", [a, b])]).pre_ingest()
    assert doc.tables[1]["retrieval_metadata"] == {"ref": "T1.2", "status": "withheld"}
    meta = doc.tables[0]["retrieval_metadata"]
    assert not meta["comparisons"] and meta["observation_count"] == 1
    assert "Duplicate" not in json.dumps(meta)
    md = doc.rag_markdown(detailed=False)
    assert "Table guide T1.2" not in md and "Withheld" not in md
    for p in doc.passages:
        p["requires_review"] = True
    assert "Blue" not in doc.rag_markdown()


def test_checked_arithmetic_has_sources_and_separate_unit_guides() -> None:
    grid = _table(1, "t", [["Layer", "% Female", "Total", "Female", "Male"], ["Azure", "33.3", "3", "1", "2"]])
    doc = ParseResult([Page(0, "", "extracted", [grid])]).pre_ingest()
    profile = doc.tables[0]["retrieval_metadata"]
    assert {v["rule"] for v in profile["relations"]["calculations"]} == {"gender_total", "female_share"}
    chunks = doc.rag_markdown(detailed=False, separator="---CUT---").split("---CUT---")
    guides = [s for s in chunks if "Table guide T1.1" in s]
    assert len(guides) == 2
    assert not any("gender total" in s and "female share" in s for s in guides)


def test_text_tables_keep_fields_without_numeric_inference() -> None:
    grid = _table(1, "n", [["Technique", "Surface"], ["Engrave", "Copper"], ["Inlay", "Oak"]])
    doc = ParseResult([Page(0, "", "extracted", [grid])]).pre_ingest()
    profile = doc.tables[0]["retrieval_metadata"]
    assert not profile["measures"] and not profile["comparisons"]
    assert "Technique" in doc.rag_markdown(detailed=False)
