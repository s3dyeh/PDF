import json
from pathlib import Path

import pytest

from realsoft_pdf import Block, Page, ParseResult, Table


def test_chunk_sources_hierarchy_and_continuation(tmp_path: Path) -> None:
    outline = ("Trade", "Exports")
    doc = ParseResult(
        [
            Page(0, "Exports increased.\n\nThe value reached", "extracted", outline=outline),
            Page(1, "25,054 million OMR.\n\nAnother paragraph.", "extracted", outline=outline),
            Page(2, "New paragraph.", "extracted", outline=outline),
            Page(3, "New subject.", "extracted", outline=("Trade", "Imports")),
        ]
    )
    result = doc.pre_ingest()
    first, second, third = result.chunks
    assert len(first["passage_ids"]) == 4
    assert [s["page"] for s in first["source_spans"]] == [1, 1, 2, 2]
    assert first["next_id"] == second["id"] and second["previous_id"] == first["id"]
    assert second["next_id"] is None and third["previous_id"] is None
    chapter, exports, imports = result.sections
    assert chapter["parent_id"] == result.document["id"]
    assert exports["parent_id"] == imports["parent_id"] == chapter["id"]
    assert first["parent_id"] == exports["id"] and third["parent_id"] == imports["id"]
    assert doc.pre_ingest(build_index=False).chunks == result.chunks
    result.save(tmp_path / "bundle")
    for name in ("chunks", "sections"):
        rows = (tmp_path / "bundle" / f"{name}.jsonl").read_text(encoding="utf8").splitlines()
        assert list(map(json.loads, rows)) == getattr(result, name)


def test_soft_budget_preserves_measurements_and_original_sentence_links() -> None:
    text = "بلغ مجموع الصادرات ٢٥٬٠٥٤ مليون ريال عماني خلال هذا العام."
    doc = ParseResult([Page(0, text, "extracted")])
    result = doc.pre_ingest(max_chunk_tokens=3)
    assert len(result.chunks) > 2
    amount = next(c for c in result.chunks if "٢٥" in c["text"])
    assert amount["text"] == "٢٥٬٠٥٤ مليون ريال عماني" and amount["oversized"]
    assert result.sentences[0]["chunk_ids"] == [c["id"] for c in result.chunks]
    for c in result.chunks:
        (span,) = c["source_spans"]
        assert text[span["start"] : span["end"]] == c["text"]
        assert c["sentence_ids"] == [result.sentences[0]["id"]]
    assert " ".join(c["text"] for c in result.chunks) == text
    assert all(not c["sentence_ids"] for c in doc.pre_ingest(extract_sentences=False, max_chunk_tokens=3).chunks)
    with pytest.raises(ValueError, match="max_chunk_tokens"):
        doc.pre_ingest(max_chunk_tokens=0)


def test_one_row_per_chunk_no_held_table_or_navigation_across_it() -> None:
    blocks = [
        Block(1, "a", None, "Before"),
        Table(1, "held", None, "", [["Name", "Value"], ["Secret", "45 22 23"]], 1, [], "hidden.csv"),
        Block(1, "b", None, "After"),
        Table(1, "ok", None, "", [["Name", "2024"], ["Alpha", "18"], ["Beta", "22"]], 1, [], "ok.csv"),
    ]
    result = ParseResult([Page(0, "", "extracted", blocks)]).pre_ingest(max_chunk_tokens=2)
    first, second, a, b = result.chunks
    assert first["next_id"] is None and second["previous_id"] is None
    assert "Secret" not in json.dumps(result.chunks)
    assert a["parent_id"] == b["parent_id"] == result.tables[1]["id"]
    assert result.tables[1]["parent_id"] == result.document["id"]
    assert a["chunk_type"] == "table_row" and a["oversized"]
    assert a["next_id"] == b["id"] and b["previous_id"] == a["id"]
    assert all(f["parent_id"] == (a if f["row"] == 1 else b)["id"] for f in result.table_facts)
    assert "chunk_ids" not in result.passages[1]


def test_disjoint_columns_and_missing_pages_break_groups() -> None:
    covers = ParseResult([Page(0, "August\n2025", "extracted"), Page(1, "بيانات", "extracted")])
    assert len(covers.pre_ingest().chunks) == 2
    note = Page(0, "The numbers may not add up due to rounding", "extracted")
    title = Page(1, "5 - 7\nالإنتاج والصادرات", "extracted")
    assert len(ParseResult([note, title]).pre_ingest().chunks) == 2
    blocks = [Block(1, "one", (0, 0, 20, 20), "Left"), Block(1, "two", (50, 20, 70, 40), "Right")]
    doc = ParseResult([Page(0, "", "extracted", blocks), Page(2, "continued", "extracted")])
    assert [c["text"] for c in doc.pre_ingest().chunks] == ["Left", "Right", "continued"]
