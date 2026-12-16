from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from realsoft_pdf.extract import PdfExtractionProfile, extract_pdf


@pytest.mark.parametrize("profile", ["standard", "layout"])
def test_unmapped_table_glyph_is_not_evidence_and_preserves_readable_sibling(
    tmp_path: Path, profile: PdfExtractionProfile
) -> None:
    path = tmp_path / "unmapped-table-glyph.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=480, height=300)
        page.insert_text((50, 40), "Publication metadata")
        for top in (75, 180):
            for x in (50, 245, 440):
                page.draw_line((x, top), (x, top + 70), width=0.6)
            for y in (top, top + 35, top + 70):
                page.draw_line((50, y), (440, y), width=0.6)
            page.insert_text((68, top + 22), "Item")
            page.insert_text((259, top + 22), "Observation")
            page.insert_text((68, top + 55), "A")
        # The pinned renderer leaves a connected Arabic lam without a Unicode mapping.
        page.insert_htmlbox(pymupdf.Rect(253, 113, 433, 140), '<p dir="rtl" lang="ar">طلب دعم</p>')
        page.insert_text((259, 235), "Published (cid:123)")
        document.save(path)

    result = extract_pdf(path, profile=profile)

    assert result["needsVlmPages"] == [1]
    assert result["coverage"]["pages"] == [{"page": 1, "status": "needs_ocr"}]
    units = {unit["locator"]: unit["textContent"] for unit in result["units"]}
    assert units["page:1:block:0"] == "Publication metadata"
    assert "page:1:table:0" not in units
    assert units["page:1:table:1"] == "Item | Observation\nA | Published (cid:123)"
