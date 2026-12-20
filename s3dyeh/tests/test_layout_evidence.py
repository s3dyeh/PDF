from __future__ import annotations

from dataclasses import replace

import pymupdf
import pytest

from s3dyeh import Block, Image, Page, ParseResult, Table, visual


def test_fragmented_ocr_stays_visible_but_not_retrievable() -> None:
    image = Image(1, "scan", (0, 0, 400, 500), "x\n7\nlabel\n" * 12, "map.png", 400, 500, b"image")
    page = Page(0, "", "ocr_extracted", [image], processing={"route": "overlay"})
    doc = ParseResult([page]).pre_ingest()
    assert doc.quality_report["unresolved_pages"] == [1]
    assert doc.figures[0]["verification"]["reasons"] == ["fragmented_overlay_ocr"]
    assert doc.passages[0]["text"] == image.text.strip()
    assert not list(doc.retrieval_passages())
    clear = replace(page, blocks=[replace(image, text="Governorate boundaries\n" * 36)])
    assert len(list(ParseResult([clear]).pre_ingest().retrieval_passages())) == 1
    mixed = replace(page, blocks=[image, Block(1, "body", None, "Independent page text")])
    result = ParseResult([mixed]).pre_ingest()
    assert not result.quality_report["unresolved_pages"]
    assert [p["text"] for p in result.retrieval_passages()] == ["Independent page text"]


def test_in_grid_rate_marker_prevents_addition_of_rates() -> None:
    headers = ["Governorate", "Total", "Females", "Males", "المحافظات"]
    cells = [headers, ["Muscat", "1.5", "4.6", "0.7", "مسقط"], ["Dhofar", "2.8", "11.5", "1.0", "ظفار"]]
    t = Table(1, "grid", (10, 10, 400, 300), "", cells, 1, [[s] for s in headers], "grid.csv")
    unit = Block(1, "unit", (30, 20, 80, 35), "المعدل\nRate")
    page = Page(0, "", "extracted", [unit, t])
    table = ParseResult([page]).pre_ingest().tables[0]
    assert not table["checks"] and table["unit_locator"] == "unit"
    outside = replace(page, blocks=[replace(unit, bbox=(0, 0, 5, 5)), t])
    assert ParseResult([outside]).pre_ingest().tables[0]["checks"]


def test_combined_map_requires_callout_overlap_and_full_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    image = Image(2, "scan", (0, 0, 400, 500), "", "map.png", 400, 500, b"image")
    tables = [Table(2, str(i), (0, i * 20, 40, i * 20 + 10), "", [["1"]], 0, [], "") for i in range(4)]
    page = Page(1, "", "extracted", [image, *tables])
    prev = Page(0, "", "extracted", [replace(tables[0], page_number=1)])
    calls = []

    def verify(native: pymupdf.Page, current: Page, previous: Page, source: Table) -> Image | None:
        calls.append(current.page_idx)
        return None if len(calls) == 1 else replace(image, role="map")

    monkeypatch.setattr(visual, "_legend_map", verify)
    with pymupdf.open() as pdf:
        native = pdf.new_page()
        other = replace(page, blocks=[replace(image, bbox=(500, 500, 550, 550)), *tables])
        visual.verify_panels(native, other, prev)
        assert not calls
        visual.verify_panels(native, page, prev)
        assert calls == [1] and page.tables == tables
        visual.verify_panels(native, page, prev)
        assert not page.tables and page.images[0].role == "map"
