"""Processing reports count real work and never contribute to evidence IDs."""

from pathlib import Path
from types import SimpleNamespace

import pymupdf

from realsoft_pdf import DocumentParser, ParseResult, parse, usage


def test_auto_file_usage_and_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "three.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.new_page().insert_text((50, 80), "Trade data for the current reporting period.")
        pdf.new_page()
        pdf.save(path)
    doc = parse(path, page_range="2-3")
    report = doc.usage
    assert report["requested_tier"] == report["mode"] == "auto"
    assert report["tier"] == doc.tier == "auto"
    assert report["final_tiers"] == {"flash": 2}
    assert report["processed_pages"] == 2
    assert report["parsing"]["pages"] == [2, 3]
    assert report["parsing"]["routes"] == {"native": 1, "blank": 1}
    assert report["elapsed_ms"] >= 0
    assert all(report[k]["calls"] == 0 for k in ("ocr", "layout", "vlm", "llm"))
    assert ParseResult.from_json(doc.to_json()).usage == doc.exported_usage
    assert ParseResult.from_zip(doc.render("zip")).usage == doc.exported_usage
    evidence = doc.pre_ingest()
    assert evidence.document["usage"]["pre_ingestion"]["chunks"] == len(evidence.chunks)
    assert evidence.usage["parsing"] == report["parsing"]
    assert "pre_ingestion" not in doc.usage


def test_llm_usage_is_scoped_to_one_pre_ingestion() -> None:
    doc = parse(b"Aurelia coats mica.", file_suffix="txt")

    def generate(_prompt: str) -> SimpleNamespace:
        return SimpleNamespace(output_text="[]", usage=SimpleNamespace(input_tokens=13, output_tokens=2))

    llm = doc.pre_ingest(generate=generate).usage["llm"]
    assert llm["calls"] == 1 and llm["pages"] == [1]
    assert llm["total_tokens"] == 15
    unreported = doc.pre_ingest(generate=lambda _: "[]").usage["llm"]
    assert unreported["calls"] == 1 and unreported["total_tokens"] is None
    assert doc.usage["llm"]["calls"] == doc.pre_ingest().usage["llm"]["calls"] == 0
    assert doc.pre_ingest(extract_triples=False, generate=generate).usage["llm"]["calls"] == 0


def test_visual_meter_is_scoped_and_tracks_failures() -> None:
    class Reader:
        def recognize(self, _data: bytes, task: str) -> str:
            if task == "chart":
                raise RuntimeError
            usage.tokens(9, 3)
            return "ok"

    with usage.visual_calls() as events:
        assert usage.recognize(Reader(), b"", "formula", 3) == "ok"
        assert usage.model_usage(events)["total_tokens"] == 12
        try:
            usage.recognize(Reader(), b"", "chart", 4)
        except RuntimeError:
            pass
    recorded = usage.model_usage(events)
    assert recorded["pages"] == [3, 4] and recorded["calls"] == 2
    assert recorded["failed_calls"] == 1 and recorded["total_tokens"] is None
    with usage.visual_calls() as following:
        assert following == []


def test_reused_parser_keeps_files_separate(tmp_path: Path) -> None:
    path = tmp_path / "test.txt"
    path.write_text("Annual exports", encoding="utf8")
    with DocumentParser() as parser:
        first, second = parser.parse_batch([path, path])
    assert first.usage is not second.usage
    assert first.usage["parsing"]["pages"] == second.usage["parsing"]["pages"] == [1]
    assert first.document_id == second.document_id
    assert first.to_json() == second.to_json()
