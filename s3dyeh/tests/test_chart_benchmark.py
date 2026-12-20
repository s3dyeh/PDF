from __future__ import annotations

from s3dyeh import Image, Page, ParseResult
from s3dyeh.tests.chart_benchmark_helpers import counts, model_values, score


def test_candidate_has_no_influence_on_published_facts() -> None:
    class Reader:
        def recognize(self, data: bytes, task: str) -> list[list[str]]:
            assert data == b"image" and task == "chart"
            return [["Year", "Trips"], ["2023", "91"], ["2024", "12345678"]]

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
    assert result["points"][0]["basic"]["matched"]
    assert not any(p["deplot"]["matched"] for p in result["points"])
    assert result["points"][1]["basic"]["available"] is False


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
    assert totals["paired_geometry"]["basic"]["within_five_percent"] == 1
    assert totals["paired_geometry"]["deplot"]["within_five_percent"] == 0
