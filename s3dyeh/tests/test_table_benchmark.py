import json
from dataclasses import replace
from pathlib import Path

import pytest

from s3dyeh import Page, ParseResult, Table
from s3dyeh.examples.sample import write_sample
from tools.verify_nuqta_book import _compare, main


def test_inventory_reference_benchmark_runs_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, output = tmp_path / "inventory.pdf", tmp_path / "benchmark"
    write_sample(source)
    reference = Path(__file__).resolve().parents[1] / "examples" / "inventory-reference.json"
    monkeypatch.setattr("sys.argv", [
        "verify_nuqta_book", str(source), str(output), "--benchmark", "--tier", "basic", "--ocr-mode", "txt",
        "--reference", str(reference),
    ])
    assert main() == 0
    report = json.loads((output / "report.json").read_bytes())["reference_agreement"]
    assert report["exact_cell_matrices"] == 1 and report["matching_grid_values"] == 4
    assert report["matching_numeric_positions"] + report["index_only_positions"] == 4
    assert report["retrieval_agreement"] == {
        "correct_released": 4, "incorrect_released": 0,
        "correct_value_not_released": 0, "incorrect_value_not_released": 0, "missing_value": 0,
        "reference_fields": {"year": {"checked": 4, "matched": 4}},
    }


def test_benchmark_counts_incorrect_release_held_values_and_missing_pages() -> None:
    bbox = (0, 0, 300, 75)
    headers = [["Country / الدولة"], ["2024", "%"], ["2025", "%"]]
    cells = [["الدولة / Country", "2024", "2025"], ["عُمان", "١٢", "١٣"], ["الأردن", "٣٠", "٤٠"]]
    boxes = {"1:1": [100, 25, 200, 50], "1:2": [200, 25, 300, 50],
             "2:1": [100, 50, 200, 75], "2:2": [200, 50, 300, 75]}
    table = Table(1, "table", bbox, "", cells, 1, headers, "table.csv", value_boxes=boxes,
                  ocr_unverified_cells=[[2, 1]])
    doc = ParseResult([
        Page(index, "", "ocr_extracted", [replace(table, page_number=index + 1, locator=f"table:{index + 1}")], 300, 75)
        for index in range(3)
    ])
    reference = {
        "bbox": bbox, "columnHeaderPaths": headers, "valueBoxes": boxes,
        "cells": [cells[0], ["عُمان", "12", "13"], ["الأردن", "30", "40"]],
        "facts": {"1:1": {"year": 2024, "unit_kind": "percent"}},
    }
    wrong_value = {**reference, "cells": [cells[0], ["عُمان", "11", "13"], reference["cells"][2]]}
    wrong_year = {**reference, "facts": {"1:1": {"year": 2025, "unit_kind": "percent"}}}
    references = [{"page": page, "tables": [ref]}
                  for page, ref in enumerate((reference, wrong_value, wrong_year, reference), 1)]
    report = _compare(doc, references, doc.pre_ingest())
    assert report["matching_numeric_positions"] == report["matching_row_and_column"] == 12
    assert report["reference_numeric_positions"] == 16 and report["matching_position_and_value"] == 11
    assert report["retrieval_agreement"] == {
        "correct_released": 1, "incorrect_released": 2,
        "correct_value_not_released": 9, "incorrect_value_not_released": 0, "missing_value": 4,
        "reference_fields": {"unit_kind": {"checked": 3, "matched": 3}, "year": {"checked": 3, "matched": 2}},
    }
