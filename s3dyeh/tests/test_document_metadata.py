from __future__ import annotations

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pymupdf
import pytest

from s3dyeh import Nuqta, ParseResult, enrich_metadata, parse


def test_metadata_export_and_graph_references(tmp_path: Path) -> None:
    data = """<h1>التجارة</h1><p>Annual trade</p><p>صادرات ٢٠٢٦</p>
    <table><tr><th colspan="2">Year</th></tr><tr><td>2025</td><td>2026</td></tr></table>""".encode()
    original = r"C:\uploads\تقرير `التجارة`.html"
    result = parse(BytesIO(data), file_name=original)
    metadata = result.metadata()
    assert metadata["file_name"] == "تقرير `التجارة`.html"
    assert metadata["file_size_bytes"] == len(data)
    assert metadata["file_suffix"] == "html"
    assert metadata["document_id"] == result.document_id == sha256(data).hexdigest()
    assert result.pre_ingest(build_graph=False, build_index=False).document["id"] == metadata["document_id"]
    assert metadata["counts"]["characters"] == sum(map(len, ("التجارة", "Annual trade", "صادرات ٢٠٢٦", "Year", "2025", "2026")))
    assert metadata["counts"]["words"] == 8
    assert metadata["counts"]["paragraphs"] == 2
    assert metadata["counts"]["tables"] == 1
    table = metadata["tables"][0]
    assert table["merged_cells"] == 1
    assert result.read(table["locator"]) == result.tables[0]

    target = tmp_path / "export"
    result.save(target)
    markdown = (target / "metadata.md").read_text(encoding="utf-8")
    assert "تقرير `التجارة`.html" in markdown and "uploads" not in markdown
    assert markdown == result.metadata_markdown() == result.render("metadata_md")
    assert (target / table["csv_path"]).is_file()
    for filename in ("structured_content.json", "middle_json.json"):
        assert json.loads((target / filename).read_bytes())["metadata"] == metadata
    archive = result.render("zip")
    with ZipFile(BytesIO(archive)) as zipped:
        assert zipped.read("metadata.md").decode() == markdown
    for restored in (ParseResult.load(target), ParseResult.from_zip(archive), ParseResult.from_json(result.to_json())):
        assert restored.metadata() == metadata


def test_pdf_metadata_uses_original_file_and_selected_pages(tmp_path: Path) -> None:
    source = tmp_path / "report.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 70), "Skipped first page")
        pdf.new_page().insert_text((50, 70), "Selected page")
        pdf.set_metadata({"title": "Report", "author": "Example office", "subject": "Trade"})
        pdf.set_toc([[1, "Trade chapter", 2]])
        pdf.save(source)

    result = parse(source, page_range="2", tier="flash", ocr_mode="txt", auto_models=False)
    result = enrich_metadata(result, source, nodes=("identity", "contents"))
    metadata = result.metadata()
    assert metadata["file_name"] == "report.pdf"
    assert metadata["file_size_bytes"] == source.stat().st_size
    assert metadata["title"] == "Report"
    assert metadata["source_properties"] == {"author": "Example office", "subject": "Trade"}
    assert metadata["coverage"]["total_source_pages"] == 2
    assert metadata["coverage"]["parsed_pages"] == 1
    assert metadata["pages"][0]["source_page"] == 2
    assert metadata["sections"] == [{"path": ["Trade chapter"], "page": 2, "source_page": 2}]
    assert metadata["counts"]["words"] == 2

    old = result.to_dict()
    old["metadata"] = {key: old["metadata"][key] for key in ("file_suffix", "producer")}
    restored = ParseResult.from_dict(old).metadata()
    assert restored["file_name"] is None and restored["file_size_bytes"] is None
    assert restored["counts"] == metadata["counts"]
    assert restored["document_id"] == metadata["document_id"]


def test_unnamed_bytes_have_known_size_and_unknown_filename() -> None:
    data = b"Annual exports"
    metadata = parse(data, file_suffix="txt").metadata()
    assert metadata["file_size_bytes"] == len(data)
    assert metadata["file_name"] is None


def test_publication_profile_uses_the_cover_and_preserves_bookmark_hierarchy(tmp_path: Path) -> None:
    source = tmp_path / "report-2024.pdf"
    with pymupdf.open() as pdf:
        cover = pdf.new_page()
        cover.insert_text((55, 225), "Tourism Indicators Report", fontsize=30)
        cover.insert_text((55, 340), "Data: September 2026")
        cover.insert_text((55, 360), "Published: October 2026")
        cover.insert_text((55, 380), "Publisher: Example Statistics Office")
        for heading in ("Visitor activity", "Arrivals"):
            pdf.new_page().insert_text((55, 100), heading)
        pdf.set_metadata({"author": "Administrator", "creationDate": "D:20290101000000Z"})
        pdf.set_toc([[1, "Chapter 1: Visitor activity", 2], [2, "Section 1: Arrivals", 3]])
        pdf.save(source)

    result = parse(source, page_range="1", tier="flash", ocr_mode="txt", auto_models=False)
    assert "publication_date" not in result.metadata()["publication"]
    result = enrich_metadata(result, source, ocr=False)
    metadata = result.metadata()
    assert metadata["title"] == "Tourism Indicators Report"
    assert metadata["publication"]["publication_date"]["value"] == "2026-10"
    assert metadata["publication"]["reporting_period"]["value"] == "2026-09"
    assert metadata["publication"]["publisher"]["value"] == "Example Statistics Office"
    assert [(e["kind"], e["number"], e["depth"], e["page"]) for e in metadata["contents"]] == [
        ("chapter", "1", 1, 2), ("section", "1", 2, 3),
    ]
    markdown = result.metadata_markdown()
    assert "**Published** October 2026" in markdown and "**Data period** September 2026" in markdown
    assert "- **Chapter 1** · Visitor activity" in markdown and "  - **Section 1** · Arrivals" in markdown
    for technical in ("Administrator", "D:20290101000000Z", "Extraction coverage", "SHA-256", "flash"):
        assert technical not in markdown
    assert metadata["source_properties"]["created_at"] == "D:20290101000000Z"
    assert ParseResult.from_json(result.to_json()).metadata_markdown() == markdown


def test_contents_keep_printed_pages_and_pdf_timestamps_do_not_supply_publication_date() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((55, 185), "Table of contents", fontsize=20)
        page.insert_text((55, 240), "Introduction ..................... 5")
        page.insert_text((55, 270), "Labour market .................... 12")
        pdf.set_metadata({"creationDate": "D:20260101000000Z"})
        data = pdf.tobytes()
        result = parse(data, file_name="survey-2026.pdf", tier="flash", ocr_mode="txt", auto_models=False)

    metadata = enrich_metadata(result, data, ocr=False).metadata()
    assert "publication_date" not in metadata["publication"]
    assert [(item["title"], item["printed_page"]) for item in metadata["contents"]] == [("Introduction", 5), ("Labour market", 12)]
    assert all("page" not in item and item["source_page"] == 1 for item in metadata["contents"])


def _publication_pdf(native: str = "") -> bytes:
    with pymupdf.open() as artwork, pymupdf.open() as pdf:
        image = artwork.new_page(width=460, height=80)
        image.insert_text((12, 38), "Publication details set as artwork", fontsize=18)
        for page_number in (1, 2):
            page = pdf.new_page()
            page.insert_text((50, 55), f"Statistical bulletin, source page {page_number}")
            page.insert_image(pymupdf.Rect(50, 160, 510, 240), pixmap=image.get_pixmap())
            if native:
                page.insert_text((50, 300), native)
        return pdf.tobytes()


def test_publication_ocr_recovers_agreeing_dates_with_physical_page_citations(tmp_path: Path) -> None:
    images = []

    def read(image: bytes) -> str:
        images.append(image)
        return "### إصدار\n٢٠٢٦\n\nForeign investment survey for the period (2021-2025)."

    data = _publication_pdf()
    client = Nuqta(read)
    extracted = parse(data, page_range="2", tier="flash", nuqta=client, auto_models=False)
    assert not images
    assert "publication_date" not in extracted.metadata()["publication"]
    result = enrich_metadata(extracted, data, nodes=("dates",), nuqta=client, auto_models=False)
    assert len(images) == 2 and images[0] != images[1]
    assert [page.page_idx for page in result.pages] == [1]
    dates = result.metadata()["publication"]
    assert dates["publication_date"]["value"] == "2026"
    assert dates["reporting_period"]["value"] == "2021/2025"
    assert dates["publication_date"]["source_page"] == dates["reporting_period"]["source_page"] == 2
    assert dates["publication_date"]["evidence"] == "إصدار ٢٠٢٦"
    assert dates["publication_date"]["verification"] == "ocr_agreement"

    export = tmp_path / "export"
    result.save(export)
    markdown = (export / "metadata.md").read_text(encoding="utf-8")
    assert "**Published** 2026 · source p. 2" in markdown
    assert "**Data period** 2021–2025 · source p. 2" in markdown
    assert ParseResult.load(export).metadata()["publication"] == dates


def test_publication_ocr_keeps_native_values_and_omits_disputed_dates() -> None:
    readings = iter(("Published: August 2026\nData: 2021", "Published: September 2026\nData: 2022"))
    data = _publication_pdf("Data: 2025")
    extracted = parse(data, page_range="1", tier="flash", ocr_mode="txt", auto_models=False)
    result = enrich_metadata(extracted, data, nuqta=Nuqta(lambda _image: next(readings, "")), auto_models=False)
    fields = result.metadata()["publication"]
    assert fields["reporting_period"]["value"] == "2025"
    assert "publication_date" not in fields


def test_publication_ocr_respects_native_only_and_already_known_dates() -> None:
    images = []

    def read(image: bytes) -> str:
        images.append(image)
        return "Published: January 2026\nData: December 2025"

    client = Nuqta(read)
    first, second = _publication_pdf(), _publication_pdf("Published: March 2026\nData: 2025")
    extraction = parse(first, tier="flash", ocr_mode="txt", auto_models=False)
    identity = enrich_metadata(extraction, first, nodes=("identity", "contents"), nuqta=client, auto_models=False)
    native = enrich_metadata(identity, first, nodes=("dates",), ocr=False, nuqta=client, auto_models=False)
    complete = enrich_metadata(parse(second, tier="flash", ocr_mode="txt", auto_models=False), second,
                               nuqta=client, auto_models=False)
    with pytest.raises(ValueError, match="does not match"):
        enrich_metadata(extraction, second, nodes=("contents",))
    assert images == []
    assert "publication_date" not in native.metadata()["publication"]
    assert complete.metadata()["publication"]["publication_date"]["value"] == "2026-03"
    assert complete.metadata()["publication"]["reporting_period"]["value"] == "2025"


def test_date_nodes_distinguish_cover_issue_citation_and_rights() -> None:
    with pymupdf.open() as pdf:
        for lines in (
            ("Regional Transport Bulletin", "2024", "Edition 27"),
            ("Copyright November 2025", "Suggested citation: Transit Office, 2025. Regional Transport Bulletin 2024"),
        ):
            pdf.new_page().insert_text((60, 160), "\n".join(lines))
        data = pdf.tobytes()
    extracted = parse(data, tier="flash", ocr_mode="txt", auto_models=False)
    fields = enrich_metadata(extracted, data, nodes=("dates",), ocr=False).metadata()["publication"]
    assert (fields["publication_date"]["value"], fields["publication_date"]["source_page"]) == ("2025", 2)
    assert fields["publication_date"]["basis"] == "recommended_citation"
    assert (fields["copyright_date"]["value"], fields["copyright_date"]["source_page"]) == ("2025-11", 2)
    assert (fields["reporting_period"]["value"], fields["reporting_period"]["source_page"]) == ("2024", 1)
    assert "issue" not in fields


def test_scanned_edition_year_can_be_confirmed_across_transcript_formats() -> None:
    data = _publication_pdf()
    extracted = parse(data, page_range="1", tier="flash", ocr_mode="txt", auto_models=False)
    readings = iter(("<table><tr><td>2024</td></tr><tr><td>Edition Twenty-Third</td></tr>",
                     "# 2024\nEdition Twenty-Third\n48739"))
    report = enrich_metadata(extracted, data, nodes=("dates",), nuqta=Nuqta(lambda _image: next(readings)), auto_models=False)
    published = report.metadata()["publication"]["publication_date"]
    assert (published["value"], published["basis"], published["source_page"]) == ("2024", "cover_edition", 1)
    assert published["evidence"] == published["confirmation_evidence"] == "2024 | Edition Twenty-Third"


@pytest.mark.parametrize("imprint", ("August\n2025\nIssue 53", "Issue 53 · August 2025", "August 2025 - Issue 53"))
def test_cover_edition_month_keeps_reporting_month_separate(imprint: str) -> None:
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 700), f"Annual Statistics\nData: May 2025\n{imprint}")
        data = pdf.tobytes()
    extraction = parse(data, tier="flash", ocr_mode="txt", auto_models=False)
    result = enrich_metadata(extraction, data, nodes=("dates",), ocr=False)
    fields = result.metadata()["publication"]
    published = fields["publication_date"]
    assert (published["value"], published["source_page"]) == ("2025-08", 1)
    assert "August 2025" in published["evidence"] and "Issue 53" in published["evidence"]
    assert fields["reporting_period"]["value"] == "2025-05"
    assert "**Published** August 2025 · source p. 1" in result.metadata_markdown()


@pytest.mark.parametrize("native", ("", "Data: 2025", "Published: 2026\nData: 2025"))
def test_dates_ocr_cover_footer_and_confirm_a_publication_month(native: str) -> None:
    with pymupdf.open() as pdf, pymupdf.open() as artwork:
        footer = artwork.new_page(width=460, height=48)
        footer.draw_rect(footer.rect, color=None, fill=(0, 1, 0))
        footer.insert_text((12, 28), "Published: September 2026")
        cover = pdf.new_page(width=600, height=800)
        if native:
            cover.insert_text((45, 230), native)
        cover.insert_image(pymupdf.Rect(45, 720, 505, 768), pixmap=footer.get_pixmap())
        data = pdf.tobytes()

    images = []

    def read(image: bytes) -> str:
        images.append(image)
        pixels = pymupdf.Pixmap(image)
        # The green marker is in the lower band of the physical PDF page.
        if pixels.pixel(pixels.width // 2, round(pixels.height * .68)) == (0, 255, 0):
            return "Published\nSeptember\n2026"
        return "Data: 2025"

    extraction = parse(data, tier="flash", ocr_mode="txt", auto_models=False)
    result = enrich_metadata(extraction, data, nodes=("dates",), nuqta=Nuqta(read), auto_models=False)
    assert len(images) == (2 if native else 4) and images[0] != images[1]
    fields = result.metadata()["publication"]
    published = fields["publication_date"]
    assert (published["value"], published["source_page"], published["source_region"]) == ("2026-09", 1, "cover_footer")
    assert published["verification"] == "ocr_agreement"
    assert fields["reporting_period"]["value"] == "2025"
    assert "**Published** September 2026 · source p. 1 · cover footer" in result.metadata_markdown()


@pytest.mark.parametrize(("literal", "page", "field", "date"), (
    ("Annual report\n2021\nStatistical Office\nVolume\n19", 1, "publication_date", "2021"),
    ("January/يناير٢٠١٨", 1, "publication_date", "2018-01"),
    ("الإصدار السابع: حزيران 2017\nبيانات 2016", 1, "publication_date", "2017-06"),
    ("طبعة المؤسسة الثانية\n١٤٠٥ هـ - ١٩٨٥ م", 3, "publication_date", "1985"),
    ("كانون الثاني\n2018\n.\nجميع\nالحقوق\n.محفوظة", 2, "copyright_date", "2018-01"),
))
def test_date_roles_use_printed_context_across_layouts(literal: str, page: int, field: str, date: str) -> None:
    from s3dyeh.bibliography import _date_evidence

    recovered = _date_evidence(literal, page, cover=page == 1, front=True)[field]
    assert (recovered["value"], recovered["source_page"]) == (date, page)


def test_dates_exclude_an_obsolete_date_painted_over_on_the_cover() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((60, 100), "Quarterly indicators")
        page.insert_text((60, 190), "Q4 2018")
        page.draw_rect(pymupdf.Rect(48, 166, 208, 202), color=None, fill=(1, 1, 1), overlay=True)
        page.insert_text((60, 190), "Q2 2019")
        page.insert_text((60, 235), "Edition 17: September 2019")
        data = pdf.tobytes()
    extraction = parse(data, tier="flash", ocr_mode="txt", auto_models=False)
    result = enrich_metadata(extraction, data, nodes=("dates",), ocr=False)
    publication = result.metadata()["publication"]
    assert publication["reporting_period"]["value"] == "2019-Q2"
    assert publication["publication_date"]["value"] == "2019-09"


def test_dates_preserve_a_title_year_and_an_edition_span_as_unclassified() -> None:
    from s3dyeh.bibliography import _date_evidence

    assert "publication_date" not in _date_evidence("Yearbook of Resources\n2019", 1, cover=True, front=True)
    assert "publication_date" not in _date_evidence("Edition 30\n2024–2023", 1, cover=True, front=True)
