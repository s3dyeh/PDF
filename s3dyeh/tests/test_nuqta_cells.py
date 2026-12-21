from __future__ import annotations

import json
import re

import numpy as np
import pymupdf
import pytest

from s3dyeh import nuqta_cells, table_structure
from s3dyeh.nuqta_table_review import review_table_page
from s3dyeh.pdf import Page, Table
from s3dyeh.runtime import PdfRuntime
from s3dyeh.table_structure import NativePage, RecoveredGrid, repair_same_grid


def _runtime() -> PdfRuntime:
    return PdfRuntime(arabic_book_api_base="http://nuqta-ocr:8080/v1", arabic_book_model_id="nuqta-arabic-ocr-4b",
                      arabic_book_revision="pinned")


def _ink() -> np.ndarray:
    crop = np.full((30, 70), 255, dtype=np.uint8)
    crop[6:22, 10:40] = 0
    return crop


def test_nuqta_confirms_local_numeric_candidate_with_one_isolated_crop(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def model(image: bytes, runtime: PdfRuntime, *, prompt: str, max_tokens: int) -> str:
        assert runtime.arabic_book_model_id == "nuqta-arabic-ocr-4b"
        assert "isolated table cell" in prompt
        calls.append(image)
        return "١٢٫٥"

    monkeypatch.setattr(nuqta_cells, "_read_book_server", model)
    reader = nuqta_cells.NuqtaCellReader(_runtime())
    assert reader.read(_ink(), numeric=True, candidates=["12.5", "125"]) == ("12.5", "nuqta_cell_candidate")
    assert len(calls) == reader.calls == 1


def test_nuqta_requires_crop_consensus_for_unresolved_numeric_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    readings = iter(["١٢٫٥", "125", "-١٢٫٥", "-12.5"])
    monkeypatch.setattr(nuqta_cells, "_read_book_server", lambda *a, **k: next(readings))
    reader = nuqta_cells.NuqtaCellReader(_runtime())
    assert reader.read(_ink(), numeric=True) is None
    assert reader.read(_ink(), numeric=True) == ("-12.5", "nuqta_cell_consensus")
    assert reader.calls == 4


def test_nuqta_cannot_override_a_confirmed_number_without_local_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nuqta_cells, "_read_book_server", lambda *a, **k: "99")
    reader = nuqta_cells.NuqtaCellReader(_runtime())
    assert reader.read(_ink(), numeric=True, candidates=["12", "13"], require_candidate=True) is None
    assert reader.calls == 1


def test_nuqta_reads_damaged_native_label_without_changing_v6_span(monkeypatch: pytest.MonkeyPatch) -> None:
    from s3dyeh import nuqta_page_reader

    original_read = table_structure.read_cell

    def damaged(glyphs: list) -> str:
        value = original_read(glyphs)
        return "\ufffd" if value == "Category" else value

    monkeypatch.setattr(table_structure, "read_cell", damaged)
    calls = []

    def model(image: bytes, runtime: PdfRuntime, max_tokens: int, callback: object, *, prompt: str) -> nuqta_page_reader.Reading:
        calls.append(image)
        assert runtime.arabic_book_timeout <= 90
        return nuqta_page_reader.Reading(json.dumps(["Category" if key == "T1R1C1" else grid.cells[int(r) - 1][int(c) - 1]
                           for key, r, c in re.findall(r"(T1R(\d+)C(\d+))", prompt)]), True, "stop")

    monkeypatch.setattr(nuqta_page_reader, "_server_read", model)
    with pymupdf.open() as document:
        page = document.new_page(width=250, height=120)
        for x, y, text in [(15, 22, "Category"), (110, 22, "2025"), (175, 22, "2026"),
                           (15, 55, "A"), (115, 55, "10"), (175, 55, "20"),
                           (115, 85, "30"), (175, 85, "40")]:
            page.insert_text((x, y), text, fontsize=10)
        native = NativePage(page)
        grid = native.read_grid([10, 100, 165, 240], [8, 35, 65, 100], 1, [[1, 0, 2, 1]],
                                cell_numeric_evidence=True)
        assert grid is not None and grid.cells[0][0] == "\ufffd" and not calls
        table = Table(1, "table", tuple(grid.bounds), "", grid.cells, grid.header_rows, grid.paths, "t.csv",
                      cell_spans=grid.spans, value_boxes=grid.value_boxes)
        result = review_table_page(page, Page(0, "", "needs_ocr", [table]), _runtime())
    fixed = result.tables[0]
    assert len(calls) == 1 and fixed.cells[0][0] == "Category"
    assert fixed.cell_spans == [[1, 0, 2, 1]]
    assert fixed.ocr_cross_checks[0]["status"] == "nuqta_page_unverified"
    assert fixed.value_boxes == grid.value_boxes


def test_nuqta_reads_multiple_tables_with_one_source_image_and_keeps_local_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    from s3dyeh import nuqta_page_reader

    cells = [["Item", "2024", "2025"], ["A", "", "20"], ["B", "30", "40"], ["C", "50", "60"]]
    position = [100, 60, 120, 70]
    first = Table(1, "first", (10, 10, 200, 100), "", cells, 1, [["Item"], ["2024"], ["2025"]], "a.csv",
                  ocr_unverified_cells=[[1, 1]], ocr_candidates={"1:1": {"values": ["11.2"], "bbox": position}})
    second = Table(1, "second", (10, 110, 200, 200), "", cells, 1, [["Item"], ["2024"], ["2025"]], "b.csv",
                   ocr_unverified_cells=[[1, 1]], ocr_candidates={"1:1": {"values": ["11.2"], "bbox": position}})
    calls = []

    def model(image: bytes, runtime: PdfRuntime, max_tokens: int, callback: object, *, prompt: str) -> nuqta_page_reader.Reading:
        calls.append(prompt)
        values = []
        for key, t, r, c in re.findall(r"(T(\d+)R(\d+)C(\d+))", prompt):
            value = "11.2" if (r, c) == ("2", "2") else cells[int(r) - 1][int(c) - 1]
            if t == "2" and (r, c) != ("2", "2"):
                value = "9999"
            values.append(value)
        return nuqta_page_reader.Reading(json.dumps(values), True, "stop")

    monkeypatch.setattr(nuqta_page_reader, "_server_read", model)
    with pymupdf.open() as document:
        source = document.new_page(width=250, height=220)
        result = review_table_page(source, Page(0, "", "needs_ocr", [first, second]), _runtime())
        verified = Page(0, "", "extracted", [result.tables[0]])
        assert review_table_page(source, verified, _runtime()) is verified
    assert len(calls) == 1
    assert result.tables[0].cells[1][1] == "11.2" and result.tables[0].value_boxes["1:1"] == position
    assert result.tables[0].ocr_unverified_cells == []
    assert result.tables[1] == second
    assert result.processing["nuqta_table_ocr"]["confirmed_cells"] == 1


def test_primary_nuqta_rereads_only_missing_numeric_ink_in_one_grouped_call(monkeypatch: pytest.MonkeyPatch) -> None:
    from s3dyeh import nuqta_page_reader

    cells = [["Item", "2024", "2025"], ["A", "", "20"], ["B", "30", "40"], ["C", "50", "60"]]
    bbox = [100, 60, 120, 70]
    table = Table(1, "table", (10, 10, 200, 100), "", cells, 1, [["Item"], ["2024"], ["2025"]], "a.csv",
                  ocr_unverified_cells=[[1, 1], [2, 0]],
                  ocr_candidates={"1:1": {"values": [], "bbox": bbox, "missing_numeric_ink": True}})
    calls = []

    def model(image: bytes, runtime: PdfRuntime, tokens: int, callback: object, *, prompt: str) -> nuqta_page_reader.Reading:
        calls.append(prompt)
        with pymupdf.open("png", image) as png:
            width, height = png[0].rect.width, png[0].rect.height
            assert 1.9 < width / height < 2.2 and width * height <= 2_400_000
        values = ["11.2" if (r, c) == ("2", "2") else cells[int(r) - 1][int(c) - 1]
                  for _, r, c in re.findall(r"(T1R(\d+)C(\d+))", prompt)]
        return nuqta_page_reader.Reading(json.dumps(values), True, "stop")

    monkeypatch.setattr(nuqta_page_reader, "_server_read", model)
    with pymupdf.open() as pdf:
        source = pdf.new_page(width=250, height=120)
        page = Page(0, "", "needs_ocr", [table], processing={"nuqta_primary": {"status": "needs_review"}})
        result = review_table_page(source, page, _runtime(), run=nuqta_page_reader.NuqtaRun())
        assert review_table_page(source, result, _runtime()) is result
    fixed = result.tables[0]
    assert len(calls) == 1 and fixed.cells[1][1] == "11.2" and fixed.value_boxes["1:1"] == bbox
    assert fixed.ocr_unverified_cells == [[1, 1], [2, 0]]
    assert result.processing["nuqta_table_ocr"]["mode"] == "missing_numeric_cells"
    assert result.processing["nuqta_table_ocr"]["requested_cells"] == 1


def test_repaired_v6_grid_keeps_original_cell_span_and_header_paths() -> None:
    cells = [["\ufffd", "2025", "2026"], ["Item", "1", "2"], ["", "3", "4"]]
    current = Table(1, "table", (0, 0, 100, 100), "", cells, 1, [["\ufffd"], ["2025"], ["2026"]],
                    "t.csv", cell_spans=[[1, 0, 2, 1]])
    fixed = [["Description", "2025", "2026"], ["Item", "1", "2"], ["", "3", "4"]]
    check = {"row": 0, "column": 0, "value": "Description", "original": "\ufffd", "status": "nuqta_cell_consensus"}
    grid = RecoveredGrid(pymupdf.Rect(0, 0, 100, 100), fixed, 1, [[1, 0, 2, 1]],
                         [["Description"], ["2025"], ["2026"]], {},
                         verified_numeric_positions=frozenset({(1, 1), (1, 2), (2, 1), (2, 2)}),
                         ocr_cross_checks=(check,))
    table = repair_same_grid(current, grid)
    assert table is not None and table.cells == fixed
    assert table.cell_spans == current.cell_spans
    assert table.column_header_paths[0] == ["Description"]
    assert table.ocr_cross_checks == [check]


def test_v6_does_not_replace_a_readable_native_number_with_nuqta_only_evidence() -> None:
    cells = [["Item", "2025", "2026"], ["A", "10", "20"], ["B", "30", "40"]]
    current = Table(1, "table", (0, 0, 100, 100), "", cells, 1, [["Item"], ["2025"], ["2026"]], "t.csv")
    changed = [row.copy() for row in cells]
    changed[1][1] = "90"
    grid = RecoveredGrid(pymupdf.Rect(0, 0, 100, 100), changed, 1, [], current.column_header_paths, {},
                         verified_numeric_positions=frozenset({(1, 2), (2, 1), (2, 2)}),
                         ocr_cross_checks=({"row": 1, "column": 1, "value": "90", "original": "\ufffd",
                                            "status": "nuqta_cell_consensus"},))
    assert repair_same_grid(current, grid) is None
