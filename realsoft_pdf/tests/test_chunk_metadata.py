"""Document titles stay in the source. Retrieval headers describe their own evidence."""

import json

import pytest

from realsoft_pdf import Block, Page, ParseResult, Table, rag_markdown


@pytest.mark.parametrize("detailed", [True, False])
def test_document_heading_stays_out_of_local_context(detailed: bool) -> None:
    book = "الكتاب الإحصائي السنوي"
    blocks = [
        Block(1, "cover", None, book, role="doc_title"),
        Block(1, "intro", None, "هذه مقدمة قصيرة."),
        Block(1, "heading", None, "المحافظات", role="paragraph_title"),
        Block(1, "body", None, "ترد القيم حسب المحافظة."),
    ]
    parsed = ParseResult([Page(0, "", "extracted", blocks, outline=(book, "النقل"))])
    evidence = parsed.pre_ingest()
    assert evidence.document["title"] == book
    assert parsed.pages[0].blocks[0].text == book
    assert all(book not in chunk["embedding_text"] for chunk in evidence.chunks)
    result = evidence.rag_markdown(detailed=detailed, separator="@@@", title="Legacy book title")
    assert book not in result and "Legacy book title" not in result
    intro, body = [p.strip() for p in result.split("@@@") if "PDF 1" in p]
    assert intro.startswith("# النقل · PDF 1") and "المحافظات" not in intro
    assert body.startswith("# النقل › المحافظات · PDF 1")


def test_chunk_metadata_is_local_and_escaped_without_modifying_saved_data() -> None:
    rows = [["Item", "2024"], ["North", "14"], ["South", "28"]]
    table = Table(1, "table", None, "", rows, 1, [], "regions.csv")
    doc = ParseResult([Page(0, "", "extracted", [table], printed_page=7, outline=("Regions",))])
    data = doc.pre_ingest().to_dict()
    data["document"]["title"] = "Annual book"
    for p in data["passages"]:
        p["section_path"].insert(0, "Annual book")  # older saved evidence
    data["chunks"][0]["metadata"] = {
        "Series": "Stations <A> @@@",
        "revision": 0,
        "book_title": "Old name",
        "empty": "",
        "missing": None,
    }
    original = json.dumps(data)
    text = rag_markdown(data, separator="@@@", detailed=False)
    north, south = [p.strip() for p in text.split("@@@") if "### Item =" in p]
    assert north.startswith("# Regions · PDF 1 · printed 7 · block 1 · row 2 · T1.1")
    assert "Series = Stations &lt;A&gt; &#64;&#64;&#64;" in north and "revision = 0" in north
    assert "Stations" not in south and "revision" not in south
    assert all(label not in text for label in ("Annual book", "Old name", "empty =", "missing ="))
    assert json.dumps(data) == original
    data["passages"][0]["requires_review"] = True
    assert "Stations" not in rag_markdown(data, detailed=False)


def test_missing_metadata_and_literal_title_in_prose() -> None:
    doc = ParseResult([Page(0, "See Annual book for details.", "extracted")], source_title="Annual book")
    data = doc.pre_ingest().to_dict()
    data.pop("chunks")
    text = rag_markdown(data, detailed=False)
    assert text.startswith("# PDF 1") and text.count("Annual book") == 1
    assert "See Annual book for details." in text
