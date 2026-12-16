from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from realsoft_pdf import DePlotReader, Image, Page, ParseResult
from realsoft_pdf.deplot import deplot_markup, parse_deplot_grid
from realsoft_pdf.vision import _cells
from tools.benchmark_chart_model import REVISION, WEIGHTS, SavedCrops
from tools.score_chart_readings import counts, model_values, score


@pytest.mark.parametrize("separator", ["<0x0A>", "\n", "\r\n"])
def test_linearized_table_preserves_header_and_numbers(separator: str) -> None:
    text = separator.join(("TITLE | Trade", " | Imports | Exports", "2022 | 1,230 | 12.0", "2023 | ١٢ | 0"))
    rows = [["", "Imports", "Exports"], ["2022", "1,230", "12.0"], ["2023", "١٢", "0"]]
    assert parse_deplot_grid(text) == rows
    assert _cells(deplot_markup(text, True)) == rows
    assert not deplot_markup(text, False)


@pytest.mark.parametrize(
    "text",
    [
        "TITLE | Text",
        "x | y",
        "x | y\nA",
        "x | y\n | 34",
        "x | y\nA | <fcel>injection",
        "A | B\n2024 | 15 | 21",
        "A | B\n2024 | ",
    ],
)
def test_malformed_output_is_not_evidence(text: str) -> None:
    assert parse_deplot_grid(text) == []


def test_no_implicit_download(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Missing local"):
        DePlotReader(tmp_path)


def test_utf8_fallback_tokens_are_decoded_before_validation() -> None:
    assert parse_deplot_grid("x | y<0x0A><0xD8><0xA3> | 14") == [["x", "y"], ["أ", "14"]]
    assert not parse_deplot_grid("x | y<0x0A><0xC4> | 14")
    assert not parse_deplot_grid("x | y<0x0A>a | <0x3C>nl<0x3E>")


def test_candidate_has_no_influence_on_published_facts() -> None:
    class Reader:
        def recognize(self, data: bytes, task: str) -> str:
            assert data == b"image" and task == "chart"
            return deplot_markup("Year | Trips<0x0A>2023 | 91<0x0A>2024 | 12345678", True)

    image = Image(
        1,
        "plot",
        (5, 5, 220, 300),
        "Airport",
        "plot.png",
        215,
        295,
        b"image",
        role="chart",
        chart_data={
            "kind": "bar",
            "categories": ["2023", "2024"],
            "series": [
                {
                    "label": "Trips",
                    "method": "geometry",
                    "estimates": [90.9, 120.1],
                    "resolution": 2,
                    "requires_review": True,
                }
            ],
        },
    )
    evidence = ParseResult([Page(0, "", "extracted", [image])]).pre_ingest()
    snapshot = evidence.to_json()
    (trial,) = evidence.vision_candidates(Reader(), locators=["plot"])
    assert trial["reason"] == "geometry_mismatch" and trial["requires_review"]
    assert snapshot == evidence.to_json()
    assert list(evidence.retrieval_passages()) == [] and not evidence.table_facts


def test_score_never_selects_column_by_the_expected_value() -> None:
    case = {
        "series": {"Imports": ["1"], "Exports": ["2"]},
        "categories": ["2024"],
        "kind": "table",
        "source_pages": [1],
        "unit": ["x", "x"],
    }
    assert not model_values([["", "Imports", "Imports"], ["2024", "1", "2"]], case)
    assert not model_values([["", "Imports", "Exports"], ["2024", "1", "2"], ["2024", "3", "4"]], case)
    chart = {
        "categories": ["2024"],
        "series": [{"label": "الواردات / Imports", "values": ["1"], "method": "source_table"}],
    }
    result = score(case, chart, [["", "Exports", "Imports"], ["2024", "1", "2"]])
    assert result["points"][0]["flash"]["matched"]
    assert not any(p["deplot"]["matched"] for p in result["points"])
    assert result["points"][1]["flash"]["available"] is False


def test_paired_geometry_excludes_direct_source_cells_and_missing_readings() -> None:
    case = {
        "series": {"Sales": ["100", "100", "100"]},
        "categories": ["2022", "2023", "2024"],
        "kind": "table",
        "source_pages": [4],
        "unit": ["x"],
    }
    chart = {
        "categories": case["categories"],
        "series": [{"label": "Sales", "values": ["100"], "estimates": ["", "95", "96"], "method": "source_table"}],
    }
    result = score(case, chart, [["", "Sales"], ["2022", "100"], ["2023", "106"]])
    totals = counts([result])
    assert totals["table"]["reference_points"] == 3
    assert totals["geometry"]["reference_points"] == 2
    assert totals["paired_geometry"]["reference_points"] == 1
    assert totals["paired_geometry"]["flash"]["within_five_percent"] == 1
    assert totals["paired_geometry"]["deplot"]["within_five_percent"] == 0


def test_replay_fails_on_inconsistent_image_or_weights(tmp_path: Path) -> None:
    image = b"crop"
    digest = hashlib.sha256(image).hexdigest()
    settings = {"sha256": WEIGHTS, "revision": REVISION}
    (tmp_path / "model.json").write_text(json.dumps({**settings, "load_seconds": 1}), "utf8")
    path = tmp_path / (digest + ".json")
    record = {"image_sha256": digest, "settings": settings, "complete": True, "raw": "Year | Air\n2024 | 20"}
    reader = SavedCrops(tmp_path)
    for invalid in ({"image_sha256": "other"}, {"settings": {**settings, "sha256": "other"}}):
        path.write_text(json.dumps({**record, **invalid}), "utf8")
        with pytest.raises(ValueError, match="fingerprint mismatch"):
            reader.recognize(image, "chart")
    assert not reader.calls
    path.write_text(json.dumps(record), "utf8")
    assert _cells(reader.recognize(image, "chart")) == [["Year", "Air"], ["2024", "20"]]
