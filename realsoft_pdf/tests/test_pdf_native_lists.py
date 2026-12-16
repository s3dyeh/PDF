from __future__ import annotations

from pathlib import Path

import pymupdf

from realsoft_pdf.extract import extract_pdf
from realsoft_pdf.lists import TaggedListItem, link_pdf_list_items


def test_decorative_frame_does_not_hide_native_list_items(tmp_path: Path) -> None:
    source = tmp_path / "list-frame.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.draw_rect((40, 75, 540, 395))
        page.draw_line((40, 110), (540, 110))
        page.draw_line((175, 75), (175, 110))
        page.draw_line((380, 75), (380, 110))
        page.insert_text((180, 95), "Research Notes")
        page.insert_htmlbox((70, 141, 420, 173), "<p>• Original subject A was observed.</p>")
        page.insert_htmlbox((70, 184, 420, 218), "<p>• Original subject B was not observed.</p>")
        document.save(source)

    units = extract_pdf(source)["units"]

    assert not any(":table:" in unit["locator"] for unit in units)
    items = [unit for unit in units if unit["locatorJson"].get("kind") == "list_item"]
    assert len(items) == 2
    assert "Original subject A was observed" in items[0]["textContent"]
    assert "Original subject B was not observed" in items[1]["textContent"]
    assert all(unit["locatorJson"]["listContainerLocator"] == items[0]["locator"] for unit in items)
    assert [unit["locatorJson"]["listLabel"] for unit in items] == ["•", "•"]


def test_tagged_lists_attach_only_positioned_source_parts_and_keep_level() -> None:
    parts = [
        {
            "locator": "page:4:block:8",
            "locatorJson": {"bbox": [12, 70, 172, 92]},
            "textContent": "• First source fragment",
        },
        {
            "locator": "page:4:block:9",
            "locatorJson": {"bbox": [28, 91, 172, 110]},
            "textContent": "continued next line",
        },
        {
            "locator": "page:4:block:10",
            "locatorJson": {"bbox": [38, 160, 204, 178]},
            "textContent": "Unrelated content",
        },
    ]
    source = TaggedListItem((10, 70, 174, 111), level=2, container=2, label="•")

    link_pdf_list_items(parts, [source], pymupdf.Identity)

    assert parts[0]["locatorJson"]["kind"] == "list_item"
    assert parts[0]["locatorJson"]["listLevel"] == 2
    assert parts[1]["locatorJson"]["kind"] == "list_item_continuation"
    assert parts[1]["locatorJson"]["listItemLocator"] == parts[0]["locator"]
    assert "listItemLocator" not in parts[2]["locatorJson"]
