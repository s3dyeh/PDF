"""End-to-end checks of model associations on an unfamiliar layout."""

from unittest.mock import Mock

import pymupdf
import pytest

from realsoft_pdf import Page, ParseResult
from realsoft_pdf.terra import TerraReader
from realsoft_pdf.visual_pages import apply_visual_page, confirm_visual_panels


@pytest.mark.parametrize("mode", ["match", "swapped", "missing", "uncertain", "conflict"])
def test_blind_readback_checks_order_and_native_multiplicity(mode: str) -> None:
    with pymupdf.open() as pdf:
        native = pdf.new_page(width=400, height=400)
        native.insert_text((110, 215), "928")
        if mode != "missing":
            native.insert_text((220, 95), "761")
        page = Page(0, "", "extracted", [])
        reader = TerraReader(api_key="test", page_context=True)
        reader.read_bindings = Mock(
            return_value={
                "panel_0": {
                    "values": ["761", "928"] if mode == "swapped" else ["928", "761"],
                    "uncertain": ["legend"] if mode == "uncertain" else [],
                    "labels_match": mode != "conflict",
                }
            }
        )
        reader.review_visual_page = Mock(return_value={"panels": []})
        record = {
            "task": "visual_page",
            "page": 1,
            "status": "candidate",
            "locator": "review",
            "result": {
                "panels": [
                    {
                        "kind": "chart",
                        "title": "Shipments",
                        "headers": ["Route", "Boxes"],
                        "rows": [["North", "928"], ["South", "761"]],
                        "bbox": [50, 50, 950, 950],
                        "notes": ["Reporting period Q2 2027"],
                    }
                ]
            },
        }
        checked = confirm_visual_panels(native, page, record, reader)
        result, logs = apply_visual_page(native, page, checked)
        if mode != "missing":
            image, questions = reader.read_bindings.call_args.args
            assert image.startswith(b"\x89PNG")
            assert questions["panel_0"]["rows"] == [["North", "[1]"], ["South", "[2]"]]
        assert bool(logs[0]["approved_panels"]) == (mode == "match")
        data = ParseResult([result], 1, vision_reviews=tuple(logs)).render("pre_ingestion_clean")
        assert [a["value"] for a in data["table_facts"]] == (["928", "761"] if mode == "match" else [])
        if mode == "match":
            assert all(f["year"] == 2027 and "Q2" in f["column_path"] for f in data["table_facts"])
