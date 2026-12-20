from __future__ import annotations

import numpy as np
import pymupdf
import pytest

from s3dyeh import nuqta_cells, table_structure
from s3dyeh.pdf import Table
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
    monkeypatch.setattr(table_structure, "load_pdf_runtime", _runtime)
    original_read = table_structure.read_cell

    def damaged(glyphs: list) -> str:
        value = original_read(glyphs)
        return "\ufffd" if value == "Category" else value

    monkeypatch.setattr(table_structure, "read_cell", damaged)
    monkeypatch.setattr(nuqta_cells.NuqtaCellReader, "read", lambda *a, **k: ("Category", "nuqta_cell_consensus"))
    with pymupdf.open() as document:
        page = document.new_page(width=250, height=120)
        for x, y, text in [(15, 22, "Category"), (110, 22, "2025"), (175, 22, "2026"),
                           (15, 55, "A"), (115, 55, "10"), (175, 55, "20"),
                           (115, 85, "30"), (175, 85, "40")]:
            page.insert_text((x, y), text, fontsize=10)
        native = NativePage(page)
        grid = native.read_grid([10, 100, 165, 240], [8, 35, 65, 100], 1, [[1, 0, 2, 1]],
                                cell_numeric_evidence=True)
    assert grid is not None
    assert grid.cells[0][0] == "Category"
    assert grid.spans == [[1, 0, 2, 1]]
    assert grid.ocr_cross_checks[0]["row"] == 0
    assert grid.ocr_cross_checks[0]["column"] == 0
    assert len(grid.value_boxes) == 4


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
