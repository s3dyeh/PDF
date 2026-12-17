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
    assert target.name == "s3dyeh-pdf.rag.md" and target.read_text("utf8") == text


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


@pytest.mark.parametrize("detailed", [False, True])
def test_row_alone_has_values_comparisons_and_local_references(detailed: bool) -> None:
    report = _report()
    other = Table(1, "b", None, "", [["Colour", "Rate"], ["Amber", "901"], ["Red", "902"]], 1, [], "b.csv")
    report.pages[0].blocks.append(other)
    md = report.render("rag_md", title="Survey", separator="---CUT---", detailed=detailed)
    row = next(part for part in md.split("---CUT---") if "### Sample = Amber" in part)
    assert "Survey" not in md
    assert all(v in row for v in ("Laboratory", "T1.1", "Kiln measurements", "PDF 1", "row 2", "2023 = 100", "2024 = 125"))
    assert "change from 2023 (100) = +25 (+25.00%)" in row
    assert "Shared label · Amber ↔ T1.2" in row and "901" not in row
    assert "Compare by Sample · Cobalt" in row and "versus Cobalt = 50" in row
    assert "2023 = 100" in row and "Cobalt = 25" not in row


def test_repeated_category_keeps_ancestry_in_each_view() -> None:
    rows = [
        ["Cluster", "2023", "2024"],
        ["North :-", "15", "18"],
        ["Other", "12", "14"],
        ["Blue", "3", "4"],
        ["South :-", "50", "54"],
        ["Other", "21", "23"],
        ["Amber", "29", "31"],
    ]
    doc = ParseResult([Page(0, "", "extracted", [Table(1, "g", None, "", rows, 1, [], "g.csv")])])
    chunks = doc.render("rag_md", separator="==END==").split("==END==")
    for group, value, sibling in [("North", "14", "Blue"), ("South", "23", "Amber")]:
        for kind in ("### Cluster = Other", "Time series", "### Calculated change"):
            chunk = next(c for c in chunks if kind in c and f"{group} › Other" in c)
            assert "T1.1" in chunk and "PDF 1" in chunk and value in chunk
            if kind == "### Cluster = Other":
                assert f"Compare by Cluster · {sibling}" in chunk
                assert ("Amber" if sibling == "Blue" else "Blue") not in chunk


def test_review_transcription_is_separate_and_never_used_as_a_baseline(tmp_path: Path) -> None:
    rows = [
        ["Item", "2023", "2024", "2025"],
        ["A", "1", "5101", "3"],
        ["B", "2", "7302", "5"],
        ["Total", "3", "9999", "8"],
    ]
    doc = ParseResult([Page(0, "", "extracted", [Table(1, "t", None, "", rows, 1, [], "t.csv")])])
    evidence = doc.pre_ingest()
    safe = evidence.rag_markdown(separator="@@@")
    audit = doc.render("rag_md_review", separator="@@@")
    assert audit == rag_markdown(evidence.to_dict(), separator="@@@", include_review=True)
    assert audit == Path(_export(doc, "rag_md_review", tmp_path, "@@@")).read_text("utf8")
    assert audit.startswith(safe) and "Calculated change" not in safe
    assert "Calculated difference" not in safe
    assert "2023 = 1" in safe and "2025 = 3" in safe
    for i, value in enumerate(("5101", "7302", "9999"), 2):
        assert value not in safe
        (part,) = [c for c in audit.split("@@@") if value in c]
        assert "Review only" in part and f"T1.1 · PDF 1 · row {i}" in part
        assert "column 3 · 2024" in part and "confidence score 0" in part
        assert "change from" not in part


def test_grouped_columns_have_readable_axes_and_matching_units() -> None:
    rows = [
        ["Batch", "First", "First", "Second", "Second"],
        ["", "Mass", "Cost", "Mass", "Cost"],
        ["Teal", "123", "77", "456", "88"],
    ]
    doc = ParseResult([Page(0, "", "extracted", [Table(1, "p", None, "", rows, 2, [], "p.csv")])])
    text = doc.render("rag_md")
    assert "header 1" not in text
    assert "Compare by Column groups" in text
    assert "First / Mass = 123 · versus Second = 456" in text


def test_bilingual_aliases_are_scoped_to_their_source_parent() -> None:
    from realsoft_pdf.analytics import _profile

    rows = {
        1: {0: {"value": "6. Other", "ancestor_rows": [0]}, 2: {"value": "أخرى"}},
        3: {0: {"value": "7. Other", "ancestor_rows": [2]}, 2: {"value": "أخرى"}},
    }
    paths = [["Category"], ["Amount"], ["الفئة"]]
    assert _profile(rows, paths)[:2] == ([0], True)
    rows[3][0]["ancestor_rows"] = [0]
    assert _profile(rows, paths)[:2] == ([0, 2], False)


def test_adjacent_headings_are_context_only_and_respect_review_flags() -> None:
    grid = Table(1, "t", None, "", [["Station", "Reading"], ["North", "10"], ["South", "12"]], 1, [], "x.csv")
    blocks = [Block(1, "a", None, "Outside column"), Block(1, "b", None, "Mean rainfall"), grid]
    data = ParseResult([Page(0, "", "extracted", blocks)]).pre_ingest().to_dict()
    data["tables"][0]["bbox"] = [0, 30, 100, 100]
    for p in data["passages"]:
        if "table_id" in p:
            p["bbox"] = data["tables"][0]["bbox"]
        else:
            p["role"] = "text"
            p["bbox"] = [20, 19, 80, 29] if p["text"] == "Mean rainfall" else [150, 8, 190, 18]
    md = rag_markdown(data, separator="@@@")
    row = next(c for c in md.split("@@@") if "### Station = North" in c)
    assert "Text above table · Mean rainfall" in row and "Outside column" not in row
    next(p for p in data["passages"] if p["text"] == "Mean rainfall")["requires_review"] = True
    assert "Mean rainfall" not in rag_markdown(data)


def test_optional_navigation_does_not_crowd_out_split_row_values() -> None:
    from realsoft_pdf.evidence_chunks import _count

    tables = [
        Table(
            1,
            f"t{i}",
            None,
            "",
            [
                [f"Group {i}", *map(str, range(2010, 2025))],
                ["Copper", *map(str, range(100, 115))],
                ["Pearl", *map(str, range(200, 215))],
            ],
            1,
            [],
            f"t{i}.csv",
        )
        for i in range(8)
    ]
    doc = ParseResult([Page(0, "", "extracted", tables)])
    text = doc.render("rag_md", detailed=False, separator="@@@", max_chunk_tokens=80, title="Measurements")
    parts = [t for t in text.split("@@@") if "### Group 0 = Copper" in t]
    assert len(parts) > 1
    assert all("PDF 1" in t and "T1.1" in t and _count(t) <= 80 for t in parts)
    for i in range(15):
        assert sum(f"- {2010 + i} = {100 + i}" in t for t in parts) == 1


def test_review_table_and_custom_separator_do_not_affect_released_results() -> None:
    rows = [["Subject", "Reading"], ["Amber", "45 22 23"]]
    doc = ParseResult([Page(0, "", "extracted", [Table(1, "t", None, "", rows, 1, [], "t.csv")])])
    safe = doc.render("rag_md", separator="@@@")
    audit = doc.render("rag_md", separator="@@@", include_review=True)
    assert "45 22 23" not in safe and audit.startswith(safe)
    part = next(c for c in audit.split("@@@") if "45 22 23" in c)
    assert "Review only" in part and "T1.1" in part and "Amber" in part and "Reading" in part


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


def test_sibling_share_uses_the_printed_denominator_and_discloses_rounding() -> None:
    rows = [
        ["Route", "2024"],
        ["First :-", "601"],
        ["Red", "601"],
        ["Second :-", "400"],
        ["Blue", "400"],
        ["Total", "1000"],
    ]
    doc = ParseResult([Page(0, "", "extracted", [Table(1, "g", None, "", rows, 1, [], "g.csv")])])
    text = doc.render("rag_md", separator="=====", detailed=False)
    part = next(c for c in text.split("=====") if "Calculated share of total" in c)
    assert "2024" in part and "1000 · PDF 1" in part and "Sum minus total +1" in part
    assert "First = 601 · 60.10%" in part and "Second = 400 · 40.00%" in part
    assert "Red" not in part and "Blue" not in part
    rows[-1][1] = "1200"
    assert "Calculated share of total" not in doc.render("rag_md")


def test_hierarchy_breakdown_stops_at_total_and_does_not_cross_units() -> None:
    rows = [
        ["Item", "2024"],
        ["Group A :-", "40"],
        ["West", "24"],
        ["East", "16"],
        ["Output (MWH)", "300"],
        ["Group B :-", "15"],
        ["South", "15"],
        ["Total", "55"],
        ["Independent series", "9"],
    ]
    blocks = [Block(1, "unit", None, "million OMR", role="unit"), Table(1, "t", None, "", rows, 1, [], "t.csv")]
    doc = ParseResult([Page(0, "", "extracted", blocks)])
    md = doc.render("rag_md", separator="---CUT---")
    assert "Group B › Independent series" not in md
    part = next(c for c in md.split("---CUT---") if "Group A · 2024 · Calculated share" in c)
    assert "West = 24 · 60.00%" in part and "East = 16 · 40.00%" in part and "MWH" not in part


def test_merged_yearly_total_keeps_its_label_and_excludes_overall_value_from_peak() -> None:
    rows = [
        ["Code", "Name", "Total", "Blue", "Red", "Year"],
        ["Grand Total", "", "150", "100", "50", "2022"],
        ["", "", "130", "50", "80", "2023"],
    ]
    grid = Table(1, "g", None, "", rows, 1, [], "g.csv", cell_spans=[[1, 0, 2, 2]])
    doc = ParseResult([Page(0, "", "extracted", [Block(1, "unit", None, "million OMR", role="unit"), grid])])
    md = doc.render("rag_md", separator="@@@", detailed=False)
    part = next(c for c in md.split("@@@") if "### Code = Grand Total" in c and "Year = 2023" in c)
    assert "Highest listed value excluding total · Red = 80" in part
    assert "Total = 130" in part and "Blue = 50" in part


def test_sign_labels_retain_note_and_never_use_withheld_text() -> None:
    rows = [["Series", "2023"], ["Increase (+) / decrease (-)", "-50"]]
    blocks = [Table(1, "t", None, "", rows, 1, [], "t.csv"), Block(1, "note", None, "Note: source convention.")]
    data = ParseResult([Page(0, "", "extracted", blocks)]).pre_ingest().to_dict()
    md = rag_markdown(data, separator="@@@", detailed=False)
    assert "source convention" in next(c for c in md.split("@@@") if "minus sign" in c)
    next(p for p in data["passages"] if "source convention" in p["text"])["requires_review"] = True
    assert "source convention" not in rag_markdown(data)


def test_arabic_and_wide_rows_preserve_context() -> None:
    rows = [["الفئة", *map(str, range(2012, 2024))], ["أزرق", *map(str, range(1, 13))]]
    doc = ParseResult([Page(0, "", "extracted", [Table(1, "t", None, "", rows, 1, [], "t.csv")])])
    text = doc.render("rag_md", title="تجربة")
    assert "تجربة" not in text and text.startswith("# مصادر البيانات")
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


def test_report_title_stays_in_document_metadata_and_survives_zip() -> None:
    from realsoft_pdf import parse

    with pymupdf.open() as pdf:
        pdf.set_metadata({"title": "Survey results"})
        pdf.new_page().insert_text((50, 70), "A short introduction.")
        report = parse(pdf.tobytes())
    assert ParseResult.from_zip(report.render("zip")).source_title == "Survey results"
    assert report.pre_ingest().document["title"] == "Survey results"
    assert "Survey results" not in report.render("rag_md")
    assert report.render("rag_md", detailed=False).startswith("# PDF 1")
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

        def convert(separator: str, fmt: str = "rag_md") -> Response:
            return client.post(
                "/parse",
                params={"suffix": "txt", "format": fmt, "separator": separator},
                content=b"A local sentence.",
                headers={"Content-Type": "application/octet-stream"},
            )

        result = convert("<BREAK>")
        assert result.status_code == 200 and "\n<BREAK>\n" in result.text
        audit = convert("!==!", "rag_md_review")
        assert audit.status_code == 200 and "\n!==!\n" in audit.text
        assert "document.rag.review.md" in audit.headers["content-disposition"]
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
