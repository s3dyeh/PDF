from __future__ import annotations

from pathlib import Path

import pymupdf

from s3dyeh.extract import extract_pdf


def test_printed_contents_links_a_partial_pdf_range_to_citable_outline_anchors(tmp_path: Path) -> None:
    source = tmp_path / "report.pdf"
    with pymupdf.open() as document:
        contents = document.new_page()
        contents.insert_text((50, 65), "Contents")
        contents.insert_text((495, 90), "Page No")
        contents.insert_text((50, 120), "Chapter 2: Operations")
        contents.insert_text((508, 120), "33")
        contents.insert_text((50, 150), "Section 4 : Safety")
        contents.insert_text((508, 150), "34")
        contents.insert_text((50, 180), "Section 5 : Unverified")
        contents.insert_text((508, 203), "35")
        for folio in ("33", "34", "35", "70"):
            body = document.new_page()
            body.insert_text((280, 40), folio)
            body.insert_text((50, 120), "A reported observation.")
        document.save(source)

    result = extract_pdf(source, start_page=3, max_pages=1)
    body = next(unit for unit in result["units"] if "observation" in unit["textContent"])
    assert body["locatorJson"]["printedPage"] == 34
    assert body["locatorJson"]["documentOutline"] == [
        {"title": "Operations", "kind": "chapter", "locator": "page:1:outline:0"},
        {"title": "Safety", "kind": "section", "locator": "page:1:outline:1"},
    ]
    contents_units = extract_pdf(source, max_pages=1)["units"]
    anchors = [unit for unit in contents_units if unit["extractionMethod"] == "pdf-outline"]
    assert [(unit["locator"], unit["textContent"]) for unit in anchors] == [
        ("page:1:outline:0", "Operations"),
        ("page:1:outline:1", "Safety"),
    ]
    assert all(unit["locatorKind"] == "page_bbox" for unit in anchors)
    assert all("documentOutline" not in unit["locatorJson"] for unit in extract_pdf(source, start_page=5)["units"])


def test_native_bookmarks_keep_explicit_roles_and_real_destination_pages(tmp_path: Path) -> None:
    source = tmp_path / "outline.pdf"
    with pymupdf.open() as document:
        for _ in range(3):
            page = document.new_page()
            page.insert_text((50, 120), "Some source text.")
        document.set_toc([[1, "Chapter I: Results", 1], [2, "Materials", 2], [2, "Methods", 3]])
        document.save(source)

    units = extract_pdf(source, start_page=3)["units"]
    body = next(unit for unit in units if unit["textContent"] == "Some source text.")
    assert body["locatorJson"]["documentOutline"] == [
        {"title": "Results", "kind": "chapter", "locator": "page:1:outline:0"},
        {"title": "Methods", "kind": "subsection", "locator": "page:3:outline:2"},
    ]
    anchor = next(unit for unit in units if unit["locator"] == "page:3:outline:2")
    assert anchor["locatorJson"]["outlineDepth"] == 2
    assert anchor["locatorKind"] == "page"


def test_printed_outline_verifies_rotated_folios_among_margin_numbers(tmp_path: Path) -> None:
    source = tmp_path / "rotated.pdf"
    with pymupdf.open() as document:
        contents = document.new_page()
        contents.insert_text((50, 65), "Contents")
        contents.insert_text((495, 90), "Page No")
        contents.insert_text((50, 120), "Chapter 1: Operations")
        contents.insert_text((508, 120), "33")
        contents.insert_text((50, 150), "Section 2: Safety")
        contents.insert_text((508, 150), "34")
        for folio, note in ((33, 8), (34, 1), (35, 2), (36, 8)):
            page = document.new_page()
            page.insert_text((280, 40), str(folio))
            page.insert_text((50, 120), "A reported observation.")
            page.insert_text((280, 810), str(note))
            page.set_rotation(270)
        document.save(source)

    units = extract_pdf(source, start_page=3, max_pages=1)["units"]
    body = next(unit for unit in units if "observation" in unit["textContent"])
    assert body["locatorJson"]["printedPage"] == 34
    assert [entry["title"] for entry in body["locatorJson"]["documentOutline"]] == ["Operations", "Safety"]


def test_outline_bridges_an_unnumbered_page_without_claiming_a_printed_folio(tmp_path: Path) -> None:
    source = tmp_path / "missing-folio.pdf"
    with pymupdf.open() as document:
        contents = document.new_page()
        contents.insert_text((50, 65), "Contents")
        contents.insert_text((495, 90), "Page No")
        contents.insert_text((50, 120), "Chapter 1: Operations")
        contents.insert_text((508, 120), "33")
        contents.insert_text((50, 150), "Section 2: Safety")
        contents.insert_text((508, 150), "35")
        for folio in (33, 34, None, 36, 37):
            page = document.new_page()
            if folio is not None:
                page.insert_text((280, 40), str(folio))
            page.insert_text((50, 120), "A reported observation.")
        document.save(source)

    units = extract_pdf(source, start_page=4, max_pages=1)["units"]
    body = next(unit for unit in units if "observation" in unit["textContent"])
    assert "printedPage" not in body["locatorJson"]
    assert [entry["title"] for entry in body["locatorJson"]["documentOutline"]] == ["Operations", "Safety"]
