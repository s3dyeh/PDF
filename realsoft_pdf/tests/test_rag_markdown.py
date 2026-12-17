import json
import sys
from pathlib import Path

import pymupdf
import pytest

from realsoft_pdf import Block, Page, ParseResult, Table, rag_markdown
from realsoft_pdf.__main__ import main
from realsoft_pdf.gradio_ui import _export


def _report() -> ParseResult:
    rows = [["Sample", "2023", "2024"], ["Amber", "100", "125"], ["Cobalt", "50", "25"]]
    blocks = [
        Block(1, "body", None, "Notes about the experiment."),
        Block(1, "title", None, "Kiln measurements", role="caption"),
        Table(1, "t", None, "", rows, 1, [], "x.csv"),
    ]
    return ParseResult([Page(0, "", "extracted", blocks, printed_page=7, outline=("Laboratory",))], 1)


def test_rag_markdown_surfaces_and_plain_export(tmp_path: Path) -> None:
    doc = _report()
    evidence = doc.pre_ingest()
    text = doc.render("rag_md")
    assert text == doc.render("rag-markdown") == evidence.rag_markdown() == rag_markdown(json.loads(evidence.to_json()))
    assert "Sample = Amber" in text and "Kiln measurements" in text
    assert "PDF 1 · printed 7 · block 3 · row 2" in text
    assert "2023 (100) → 2024 (125) · +25 (+25.00%)" in text
    assert "Calculated change" not in doc.render("md")
    assert "Notes about the experiment." in text and "data:image" not in text
    assert evidence.save(tmp_path / "report.md").read_text("utf8") == text
    with pytest.raises(FileExistsError):
        evidence.save(tmp_path / "report.md")
    target = Path(_export(doc, "rag_md", tmp_path))
    assert target.name == "realsoft.rag.md" and target.read_text("utf8") == text


def test_held_values_and_suggestions_never_resurface() -> None:
    rows = [["Item", "2024", "2023"], ["East", "5101", "30"], ["West", "7302", "40"], ["Total", "9999", "70"]]
    doc = ParseResult([Page(0, "", "extracted", [Table(1, "t", None, "", rows, 1, [], "t.csv")])])
    data = doc.pre_ingest().to_dict()
    data["semantic"]["candidate_edges"].append({"target": "invented-metric"})
    text = rag_markdown(data)
    for s in ("5101", "7302", "9999", "invented-metric", "Calculated change"):
        assert s not in text
    assert "Partial row" in text and "2023 = 30" in text
    values = _report().pre_ingest().to_dict()
    next(p for p in values["passages"] if p.get("row") == 1)["requires_review"] = True
    assert "Amber" not in rag_markdown(values) and "125" not in rag_markdown(values)


def test_units_and_nonadjacent_years() -> None:
    rows = [["Material", "2021", "2023", "2024"], ["Silica", "7%", "10%", "14%"], ["Salt", "0", "0", "3"]]
    doc = ParseResult([Page(0, "", "extracted", [Table(1, "t", None, "", rows, 1, [], "t.csv")])])
    text = doc.render("rag_md")
    assert "+4 percentage points" in text
    assert "2021 (7%) → 2023" not in text
    assert "2023 (0) → 2024 (3) · +3" in text
    assert "Infinity" not in text


def test_subgroup_comparisons_keep_parent_and_year_in_context() -> None:
    rows = [["Cluster", "2024"], ["North :-", "11"], ["Aster", "11"], ["South :-", "22"], ["Violet", "22"]]
    doc = ParseResult([Page(0, "", "extracted", [Table(1, "t", None, "", rows, 1, [], "t.csv")])])
    text = doc.render("rag_md").split("## Category comparisons by year")[1]
    assert "2024 · Subgroup comparison" in text
    assert "North › Aster = 11 · PDF 1" in text
    assert "South › Violet = 22 · PDF 1" in text


def test_chart_titles_and_cells_replace_ticks() -> None:
    from realsoft_pdf import Image

    fig = Image(
        1,
        "f",
        None,
        "Yield\n999\n500",
        "chart.png",
        10,
        10,
        b"pixels",
        role="chart",
        visual_rows=[["Year", "Yield"], ["2020", "25"]],
        chart_data={"series": [{"method": "printed"}]},
    )
    doc = ParseResult([Page(0, "", "extracted", [fig])])
    text = doc.render("rag_md")
    assert "Year = 2020 · Yield = 25" in text
    assert "999" not in text and "base64" not in text


def test_arabic_and_wide_rows_preserve_context() -> None:
    rows = [["الفئة", *map(str, range(2012, 2024))], ["أزرق", *map(str, range(1, 13))]]
    doc = ParseResult([Page(0, "", "extracted", [Table(1, "t", None, "", rows, 1, [], "t.csv")])])
    text = doc.render("rag_md", title="تجربة")
    assert text.startswith("# تجربة")
    assert text.count("### الفئة = أزرق") == 1
    smaller = doc.render("rag_md", title="تجربة", max_chunk_tokens=45)
    assert smaller.count("### الفئة = أزرق") > 1
    assert "2023 = 12" in text and "التغيّر المحسوب" in text


def test_pre_ingest_cli_md(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "source.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 70), "Kiln records and observations.")
        doc.save(source)
    target = tmp_path / "out.md"
    monkeypatch.setattr(
        sys, "argv", ["realsoft-pdf", "pre-ingest", str(source), str(target), "--separator", "<<<DOC>>>"]
    )
    main()
    assert "Kiln records and observations." in target.read_text("utf8")
    assert "\n<<<DOC>>>\n" in target.read_text("utf8")


def test_user_separator_compact_and_gradio(tmp_path: Path) -> None:
    doc = _report()
    marker = "<<<ROW|BREAK>>>"
    text = doc.render("rag_md", separator=marker, detailed=False, title="Kiln tests")
    parts = text.split("\n" + marker + "\n")
    assert len(parts) == 4  # Prose, the table guide, then the two independent rows.
    assert "Table guide T1.1" in parts[1]
    assert all("T1.1" in part for part in parts[1:])
    assert "change from 2023 (100) = +25 (+25.00%)" in text
    assert "Time series" not in text and "%%%%%%%%%%%%%%" not in text
    assert text == Path(_export(doc, "rag_md", tmp_path, marker, False, "Kiln tests")).read_text("utf8")
    assert doc.pre_ingest().save(tmp_path / "custom.md", separator=marker).read_text("utf8").count(marker) > 1
    for bad in ("", "  ", "first\nsecond", "line\r"):
        with pytest.raises(ValueError, match="separator"):
            doc.render("rag_md", separator=bad)


def test_report_title_joins_prose_and_survives_zip() -> None:
    from realsoft_pdf import parse

    with pymupdf.open() as pdf:
        pdf.set_metadata({"title": "Survey results"})
        pdf.new_page().insert_text((50, 70), "A short introduction.")
        report = parse(pdf.tobytes())
    assert ParseResult.from_zip(report.render("zip")).source_title == "Survey results"
    assert report.render("rag_md").startswith("# Survey results")
    doc = ParseResult(
        [
            Page(
                0,
                "",
                "extracted",
                [
                    Block(1, "heading", None, "Introduction", role="paragraph_title"),
                    Block(1, "a", None, "This is the first half,"),
                    Block(1, "b", None, "and this is the second."),
                ],
            )
        ]
    )
    text = doc.render("rag_md", detailed=False)
    assert text.count("Introduction") == 1
    assert "first half, and this" in text
    assert "Document evidence" not in text


def test_physical_units_and_percent_override_monetary_caption() -> None:
    rows = [["Item", "2024", "2025"], ["Output (MWH)", "100", "125"], ["% Share", "68", "62"], ["Sales", "45", "65"]]
    doc = ParseResult(
        [
            Page(
                0,
                "",
                "extracted",
                [
                    Block(1, "c", None, "Sales indicators", role="caption"),
                    Block(1, "u", None, "million OMR", role="unit"),
                    Table(1, "t", None, "", rows, 1, [], "t.csv"),
                ],
            )
        ]
    )
    data = doc.pre_ingest()
    text = data.rag_markdown(separator="@@@", detailed=False)
    output = next(c for c in text.split("@@@") if "Output (MWH)" in c)
    assert "MWh" in output and "OMR" not in output
    pct = next(c for c in text.split("@@@") if "% Share" in c)
    assert "-6 percentage points" in pct and "OMR" not in pct
    assert {f.get("unit_kind") for f in data.table_facts if "numeric_value" in f} == {"MWh", "currency", "percent"}


def test_separator_on_local_http_route() -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from httpx import Response

    from realsoft_pdf.server import create_app

    with TestClient(create_app(max_bytes=1024)) as client:

        def convert(separator: str) -> Response:
            return client.post(
                "/parse",
                params={"suffix": "txt", "format": "rag_md", "separator": separator},
                content=b"A local sentence.",
                headers={"Content-Type": "application/octet-stream"},
            )

        result = convert("<BREAK>")
        assert result.status_code == 200 and "\n<BREAK>\n" in result.text
        assert convert("a\nb").status_code == 422


def test_gradio_separator_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("gradio")
    from realsoft_pdf.gradio_ui import create_ui

    app = create_ui()
    monkeypatch.setattr(app, "GRADIO_CACHE", str(tmp_path))
    event = next(fn for fn in app.fns.values() if fn.api_name == "export_file")
    assert event.inputs[2].elem_id == "rag-separator"
    path = event.fn(_report(), "rag_md", "--CUT--", False, "Heat")
    assert "\n--CUT--\n" in Path(path).read_text("utf8")
