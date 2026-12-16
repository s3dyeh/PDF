import json
import sys
from pathlib import Path

import pymupdf
import pytest

from realsoft_pdf import Block, Image, Page, ParseResult, PreIngestionDocument, Table, parse
from realsoft_pdf.__main__ import main


def _book() -> ParseResult:
    text = "  قال د. عمر إن النمو ١٫٥٪. هل يشمل عام ٢٠٢٥؟\nDr. Ali paid 1.25 USD. No refund!  "
    blocks = [
        Block(2, "running", None, "header", role="header"),
        Block(2, "heading", None, "النمو", role="paragraph_title"),
        Block(2, "body", (5, 10, 80, 30), text),
        Block(2, "footer", None, "2", role="page_number"),
    ]
    page = Page(1, text, "extracted", blocks, printed_page=1, outline=("التجارة",))
    return ParseResult([page], total_pages=3, document_id="a" * 64, page_sources=((1, 0, 80), (1, 80, 160), (2, 0, 80)))


def test_bilingual_passages_and_exact_source_offsets() -> None:
    doc = _book()
    evidence = doc.pre_ingest(max_passage_chars=48)
    assert isinstance(evidence, PreIngestionDocument)
    assert evidence.quality_report["status"] == "partial"
    assert evidence.quality_report["unresolved_pages"] == []
    assert [s["text"] for s in evidence.sentences] == [
        "النمو",
        "قال د. عمر إن النمو ١٫٥٪.",
        "هل يشمل عام ٢٠٢٥؟",
        "Dr. Ali paid 1.25 USD.",
        "No refund!",
    ]
    assert len(evidence.passages) == 3
    for p in evidence.passages:
        original = doc.read(p["locator"]).text
        assert original[p["start"] : p["end"]] == p["text"]
        assert p["section_path"] == ["التجارة", "النمو"]
        assert (p["page"], p["source_page"], p["printed_page"]) == (2, 1, 1)
        assert doc.window(locator=p["citation"])["blocks"][0]["locator"] == p["locator"]
        children = [s for s in evidence.sentences if s["passage_id"] == p["id"]]
        assert evidence.index[p["id"]]["sentences"] == [s["id"] for s in children]
        for s in children:
            assert p["text"][s["start"] : s["end"]] == s["text"]
    assert doc.render("pre-ingestion", max_passage_chars=48) == json.loads(evidence.to_json())
    assert doc.pre_ingest().to_dict() == ParseResult.from_zip(doc.render("zip")).pre_ingest().to_dict()


def test_missing_blank_and_repeated_text() -> None:
    doc = ParseResult([Page(0, "", "blank"), Page(1, "", "needs_ocr"), Page(2, "One.\n\nOne.", "extracted")], 3)
    result = doc.pre_ingest()
    assert result.quality_report["unresolved_pages"] == [2]
    assert result.quality_report["blank_pages"] == [1]
    assert result.quality_report["status"] == "needs_review"
    assert len(result.index) == len(result.passages) == 2
    assert not ParseResult([]).pre_ingest().passages
    assert doc.pre_ingest(extract_sentences=False, build_index=False).index == {}
    with pytest.raises(ValueError):
        doc.pre_ingest(max_passage_chars=0)
    with pytest.raises(ValueError):
        doc.pre_ingest(languages=["fr"])


def test_grounded_triples_only() -> None:
    doc = parse(b"Ali founded Atlas in 2020. He sold it in 2025.", file_suffix="txt")

    def model(prompt: str) -> str:
        rows = json.loads(prompt.splitlines()[-1])
        assert len(rows) == 2
        triple = {
            "subject": "Ali",
            "predicate": "founded",
            "object": "Atlas",
            "sentence_ids": [rows[0]["id"]],
            "qualifiers": {"year": "2020"},
        }
        return json.dumps(
            [
                triple,
                triple,
                {**triple, "object": "Unknown"},
                {**triple, "sentence_ids": ["foreign"]},
                {**triple, "qualifiers": {"year": "2025"}},
                None,
            ]
        )

    result = doc.pre_ingest(extract_triples=True, generate=model)
    assert len(result.triples) == 1
    triple = result.triples[0]
    assert triple["sentence_ids"] == [result.sentences[0]["id"]]
    assert result.index[triple["passage_id"]]["triples"] == [triple["id"]]
    assert result.quality_report["rejected_triples"] == 4
    assert result.quality_report["status"] == "needs_review"
    assert doc.pre_ingest(generate=lambda _: "bad JSON").quality_report["rejected_triples"] == 1
    assert not doc.pre_ingest(generate=model, extract_triples=False).triples
    with pytest.raises(ValueError, match="generate"):
        doc.pre_ingest(extract_triples=True)


def test_physical_table_rows_and_figure_provenance(tmp_path: Path) -> None:
    cells = [["المحافظة", "السكان", ""], ["", "2024", "2025"], ["مسقط", "١٬٢٣٤", "1,500"]]
    table = Table(1, "tbl", None, "", cells, 2, [], "table.csv", cell_spans=[[0, 1, 1, 2], [0, 0, 2, 1]])
    chart = Image(1, "fig", None, "السكان", "chart.png", 30, 40, b"image", role="chart", visual_rows=[["2025", "٥"]])
    doc = ParseResult([Page(0, "", "extracted", [table, chart])], 1)
    result = doc.pre_ingest()
    fact = result.table_facts[-1]
    assert fact["column_path"] == ["السكان", "2025"]
    assert (fact["year"], fact["entity"], fact["measure"]) == (2025, "مسقط", "السكان")
    assert fact["value"] == cells[fact["row"]][fact["column"]] == "1,500"
    assert result.passages[0]["id"] == fact["passage_id"]
    assert "مسقط" in result.passages[0]["text"]
    assert fact["id"] in result.index[fact["passage_id"]]["table_facts"]
    assert not result.sentences and not doc.pre_ingest(extract_table_facts=False).table_facts
    assert result.figures[0]["passage_id"] == result.passages[1]["id"]
    assert result.quality_report["review_figure_ids"] == [result.figures[0]["id"]]
    folder = result.save(tmp_path / "bundle")
    assert (folder / "tables/table.csv").exists()
    assert (folder / "images/chart.png").read_bytes() == b"image"
    assert (folder / "markdown.md").read_text("utf8") == doc.markdown()
    for key in ("passages", "sentences", "tables", "table_facts", "figures", "triples"):
        assert [json.loads(s) for s in (folder / f"{key}.jsonl").read_text("utf8").splitlines()] == getattr(result, key)
    assert json.loads((folder / "evidence_index.json").read_text("utf8")) == result.index
    assert json.loads((folder / "document.json").read_text("utf8"))["schema_version"] == "1.0"
    target = result.save(tmp_path / "evidence.json")
    assert json.loads(target.read_text("utf8")) == result.to_dict()
    for saved in (target, folder):
        with pytest.raises(FileExistsError):
            result.save(saved)


@pytest.mark.parametrize("headers,review", [(["year", "year"], False), (["", ""], False), (["a", "b"], True)])
def test_ambiguous_tables_keep_rows_without_unsafe_facts(headers: list[str], review: bool) -> None:
    table = Table(1, "tbl", None, "", [headers, ["1", "2"]], 1, [], "t.csv", requires_review=review)
    result = ParseResult([Page(0, "", "extracted", [table])]).pre_ingest()
    assert result.quality_report["tables_requiring_review"] == 1
    assert not result.table_facts
    assert "2" in result.passages[0]["text"]


def test_packed_numbers_retain_original_evidence_without_cell_facts() -> None:
    table = Table(1, "numbers", None, "", [["Age", "1,450 ١٠ 20"], ["15-19", "45 22 23"]], 1, [], "t.csv")
    result = ParseResult([Page(0, "", "extracted", [table])]).pre_ingest()
    assert result.tables[0]["review_reasons"] == ["packed_numbers"]
    assert result.passages[0]["requires_review"] and "45 22 23" in result.passages[0]["text"]
    assert "normalized_text" not in result.passages[0]
    assert not result.search("٤٥ ٢٢ ٢٣")
    assert not result.table_facts


def test_rtl_table_and_caption_links() -> None:
    caption = Block(1, "caption", None, "النمو السنوي", role="caption")
    table = Table(1, "rtl", None, "", [["٢٠٢٥", "المحافظة"], ["١٫٥٪", "مسقط"]], 1, [], "t.csv")
    note = Block(1, "note", None, "أرقام أولية.", role="footnote")
    result = ParseResult([Page(0, "", "extracted", [caption, table, note])]).pre_ingest()
    assert result.tables[0]["context_locators"] == ["caption", "note"]
    fact = result.table_facts[0]
    assert (fact["year"], fact["entity"], fact["entity_column"], fact["unit"]) == (2025, "مسقط", 1, "٪")


def test_pdf_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "input.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 50), "Atlas was founded in 2020. It grew.")
        doc.save(source)
    output = tmp_path / "pre_ingestion.json"
    monkeypatch.setattr(sys, "argv", ["realsoft-pdf", "pre-ingest", str(source), str(output), "--ocr-mode", "txt"])
    main()
    result = json.loads(output.read_text("utf8"))
    assert result["quality_report"]["status"] == "ready"
    assert result["sentences"][0]["text"] == "Atlas was founded in 2020."
    assert result["passages"][0]["bbox"]
    assert result["document"]["id"] == parse(source, ocr_mode="txt").document_id
