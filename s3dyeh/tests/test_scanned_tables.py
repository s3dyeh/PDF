import io
import json
from dataclasses import replace

import numpy as np
import pymupdf
import pytest

from s3dyeh import nuqta_cells, scanned_tables
from s3dyeh.historical_digits import HistoricalDigits
from s3dyeh.pdf import Page, ParseResult, Table
from s3dyeh.runtime import PdfRuntime
from s3dyeh.scanned_tables import (
    _numeric_ink,
    _numeric_read,
    _raster_regions,
    reconcile_scanned_editions,
    recover_scan_table,
    scan_grid,
)


def _scan(omit_stub_border: bool = False, headings: list[str] | None = None, *, ruled: bool = True) -> tuple[pymupdf.Document, list[list[str]]]:
    document = pymupdf.open()
    page = document.new_page(width=260, height=100)
    if ruled:
        for x in (10, 100, 150, 200, 250):
            if x != 10 or not omit_stub_border:
                page.draw_line((x, 10), (x, 90), width=0.6)
        for y in (10, 30, 90):
            page.draw_line((10, y), (250, y), width=0.6)
    rows = [
        headings or ["Item", "1976", "1977", "1978"],
        ["Alpha", "11.2" if ruled else "-11.2", "20", "30"],
        ["Beta", "40", "50", "60"],
        ["Total", "51.2", "70", "90"],
    ]
    for y, row in zip((24, 44, 64, 84), rows, strict=True):
        for x, text in zip((15, 107, 157, 207), row, strict=True):
            page.insert_text((x, y), text, fontsize=10)
    raster = page.get_pixmap(matrix=pymupdf.Matrix(4, 4), alpha=False)
    scanned = pymupdf.open()
    image_page = scanned.new_page(width=260, height=100)
    image_page.insert_image(image_page.rect, pixmap=raster)
    document.close()
    return scanned, rows


@pytest.mark.parametrize("open_stub", [False, True])
def test_raster_rules_recover_numeric_columns_and_baselines(open_stub: bool) -> None:
    document, _ = _scan(open_stub)
    with document:
        page = document[0]
        assert not page.get_text("words")
        pix = page.get_pixmap(matrix=pymupdf.Matrix(4, 4), colorspace=pymupdf.csGRAY, clip=pymupdf.Rect(8, 8, 252, 92))
        gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        clean, x, y, numeric = scan_grid(gray, 4)
        assert len(x) == 5 and len(y) == 5
        assert numeric == {1, 2, 3}
        assert clean[:, x[1]].min() >= 185
        assert len(_raster_regions(page, [])) == 1


def test_raster_detection_separates_ruled_tables_on_a_dark_spread() -> None:
    from PIL import Image

    document, _ = _scan()
    with document, pymupdf.open() as spread:
        pix = document[0].get_pixmap(colorspace=pymupdf.csGRAY, alpha=False)
        ink = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        gray = np.full((pix.height, 2 * pix.width + 20), 148, dtype=np.uint8)
        for start in (0, pix.width + 20):
            gray[:, start:start + pix.width] = ink.astype(np.float32) * 0.44 + np.linspace(24, 48, pix.width)
        target = spread.new_page(width=gray.shape[1], height=gray.shape[0])
        image = io.BytesIO()
        Image.fromarray(gray).save(image, format="PNG")
        target.insert_image(target.rect, stream=image.getvalue())
        regions = sorted(_raster_regions(target, []), key=lambda region: region.box.x0)
        assert len(regions) == 2 and regions[0].box.x1 < regions[1].box.x0
        for region in regions:
            crop = target.get_pixmap(matrix=pymupdf.Matrix(4, 4), clip=region.box + (-2, -2, 2, 2),
                                     colorspace=pymupdf.csGRAY, alpha=False)
            raster = np.frombuffer(crop.samples, dtype=np.uint8).reshape(crop.height, crop.width)
            assert scan_grid(raster, 4) is not None


def test_nuqta_primary_uses_local_grid_and_rejects_wrong_box_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    from s3dyeh import nuqta_page_reader
    from s3dyeh.nuqta_primary import read_scan_page

    document, expected = _scan()
    runtime = PdfRuntime(arabic_book_api_base="http://nuqta-ocr:8080/v1", arabic_book_model_id="nuqta-arabic-ocr-4b")
    calls = []

    def model(*args: object, **kwargs: object) -> nuqta_page_reader.Reading:
        schema = kwargs["response_schema"]
        calls.append(schema)
        assert [item["minItems"] for item in schema["properties"].values()] == [4, 4, 4, 4]
        return nuqta_page_reader.Reading(json.dumps(dict(zip(schema["required"], expected, strict=True))), True, "stop")

    monkeypatch.setattr(nuqta_page_reader, "_server_read", model)
    monkeypatch.setattr(scanned_tables, "ArabicOCR", lambda *a, **k: pytest.fail("local cell OCR invoked"))
    with document:
        units, plan, complete = read_scan_page(document[0], runtime)
        table = next(u["locatorJson"] for u in units if "cells" in u["locatorJson"])
        assert len(calls) == 1 and plan["tables_extracted"] == 1 and complete
        assert plan["mode"] == "grouped_cells"
        assert table["cells"] == expected
        assert len(table["valueBoxes"]) == 9
        assert table["valueBoxes"]["1:1"][0] < table["valueBoxes"]["1:2"][0]

        monkeypatch.setattr(nuqta_page_reader, "_server_read", lambda *a, **k: nuqta_page_reader.Reading(
            json.dumps(dict(zip(k["response_schema"]["required"], [row[:-1] for row in expected], strict=True))), True, "stop"))
        units, plan, complete = read_scan_page(document[0], runtime)
        assert not complete and plan["status"] == "needs_review"
        assert not units and plan["rows_read"] == 0


def test_nuqta_recovers_only_the_omitted_row_in_one_grouped_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    from s3dyeh import nuqta_page_reader
    from s3dyeh.nuqta_primary import read_scan_page

    document, expected = _scan()
    image_sizes = []

    def model(image: bytes, *args: object, **kwargs: object) -> nuqta_page_reader.Reading:
        with pymupdf.open("png", image) as png:
            image_sizes.append(png[0].rect.get_area())
        keys = kwargs["response_schema"]["required"]
        if len(image_sizes) == 1:
            assert len(keys) == 4
            return nuqta_page_reader.Reading(json.dumps(dict(zip(keys[:3], expected[:3], strict=True))), True, "stop")
        assert len(keys) == 1
        return nuqta_page_reader.Reading(json.dumps({keys[0]: expected[3]}), True, "stop")

    monkeypatch.setattr(nuqta_page_reader, "_server_read", model)
    runtime = PdfRuntime(arabic_book_api_base="http://nuqta:8080/v1", arabic_book_model_id="nuqta-arabic-ocr-4b")
    with document:
        units, plan, complete = read_scan_page(document[0], runtime)
    table = next(u["locatorJson"] for u in units if "cells" in u["locatorJson"])
    assert complete and plan["calls"] == 2 and plan["grouped_batches"][1]["rows"] == 1
    assert table["cells"] == expected and len(table["valueBoxes"]) == 9


def test_nuqta_retries_suspicious_numeric_boxes_together(monkeypatch: pytest.MonkeyPatch) -> None:
    from s3dyeh import nuqta_page_reader
    from s3dyeh.nuqta_primary import read_scan_page

    document, expected = _scan()
    requests = []

    def model(*args: object, **kwargs: object) -> nuqta_page_reader.Reading:
        schema = kwargs["response_schema"]
        keys = schema["required"]
        requests.append(schema)
        if len(requests) == 1:
            rows = [row.copy() for row in expected]
            rows[1][1] = "1"
            rows[2][2] = "unreadable"
            answer = dict(zip(keys, rows, strict=True))
        else:
            assert keys == ["R002V", "R003V"]
            assert all(schema["properties"][key]["minItems"] == 1 for key in keys)
            answer = dict(zip(keys, [["11.2"], ["50"]], strict=True))
        return nuqta_page_reader.Reading(json.dumps(answer), True, "stop")

    monkeypatch.setattr(nuqta_page_reader, "_server_read", model)
    runtime = PdfRuntime(arabic_book_api_base="http://nuqta:8080/v1", arabic_book_model_id="nuqta-arabic-ocr-4b")
    with document:
        units, plan, complete = read_scan_page(document[0], runtime)
    table = next(u["locatorJson"] for u in units if "cells" in u["locatorJson"])
    assert len(requests) == 2 and plan["numeric_rereads"] == 2
    assert table["cells"] == expected and table["ocrUnverifiedCells"] == [[1, 1], [2, 2]]
    assert all(check["status"] == "grouped_numeric_reread" for check in table["ocrCrossChecks"])
    assert not complete and table["requiresReview"]


def test_nuqta_primary_inherits_continuation_headers_without_losing_first_row() -> None:
    from s3dyeh.nuqta_primary import _geometry, _table_unit

    document, expected = _scan()
    with document:
        page = document[0]
        grid = _geometry(page, pymupdf.Rect(8, 8, 252, 92), None)
        first, _ = _table_unit(page, grid, expected, 1)
        continued = [["D", "1", "2", "3"], *expected[1:]]
        second, _ = _table_unit(page, grid, continued, 2, first)
    assert second["locatorJson"]["headerRowCount"] == 0
    assert second["locatorJson"]["columnHeaderPaths"] == first["locatorJson"]["columnHeaderPaths"]
    assert second["locatorJson"]["columnHeaderSource"] == first["locator"]
    assert second["locatorJson"]["valueBoxes"]["0:1"]


def test_nuqta_uses_printed_rules_without_v6_inference_when_the_html_grid_agrees() -> None:
    from s3dyeh.nuqta_primary import ReadingTable, _geometry

    class UnneededModel:
        def predict(self, *args: object) -> None:
            pytest.fail("unnecessary V6 inference on a verified ruled grid")

    document, expected = _scan()
    with document:
        grid = _geometry(document[0], pymupdf.Rect(8, 8, 252, 92), UnneededModel(), ReadingTable(expected, [], 1))
    assert grid.shape == (4, 4) and grid.source == "raster"


def test_nuqta_preserves_headerless_first_row_and_exports_numeric_positions() -> None:
    from s3dyeh.nuqta_primary import Grid, _table_unit

    cells = [["Alpha", "12"], ["Beta", "34"]]
    ink = {(0, 0): [1, 1, 11, 8], (0, 1): [21, 1, 29, 8], (1, 0): [1, 11, 12, 18], (1, 1): [20, 11, 29, 18]}
    grid = Grid([0, 20, 30], [0, 10, 20], 0, [], {1}, ink, "raster")
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=30, height=20)
        unit, complete = _table_unit(page, grid, cells, 1)
    assert complete and unit["locatorJson"]["headerRowCount"] == 0
    assert unit["locatorJson"]["valueBoxes"] == {"0:1": ink[0, 1], "1:1": ink[1, 1]}
    metadata = unit["locatorJson"]
    table = Table(1, unit["locator"], (0, 0, 30, 20), unit["textContent"], cells, 0, [], "test.csv",
                  value_boxes=metadata["valueBoxes"], column_edges=metadata["columnEdges"])
    doc = ParseResult([Page(0, unit["textContent"], "ocr_extracted", [table], 30, 20)])
    block = doc.structured_content()["pages"][0]["blocks"][0]
    assert block["value_boxes"] == metadata["valueBoxes"] and block["value_box_coordinate_space"] == "pdf_points"


def test_scanned_table_reads_each_cell_independently_and_records_positions() -> None:
    document, expected = _scan()

    class OCR:
        def __init__(self) -> None:
            self.readings = iter(
                value
                for row in expected
                for c, text in enumerate(row)
                for value in ([text] if c == 0 else [text, text])
            )

        def _recognize(self, crop: np.ndarray, *, visual_order: bool = False) -> tuple[str, float]:
            return next(self.readings), 0.99

    with document:
        table = recover_scan_table(document[0], pymupdf.Rect(8, 8, 252, 92), OCR(), 1, False)
    assert table is not None
    assert table.cells == expected
    assert table.header_row_count == 1
    assert table.column_header_paths[1:] == [["1976"], ["1977"], ["1978"]]
    assert not table.requires_review
    assert len(table.value_boxes) == 9
    assert table.value_boxes["1:1"][0] < table.value_boxes["1:2"][0]
    cells = [row.copy() for row in table.cells]
    cells[0][0] = ""
    cells[1][1] = ""
    partial = replace(
        table,
        cells=cells,
        column_header_paths=[[], *table.column_header_paths[1:]],
        requires_review=True,
        ocr_unverified_cells=[[0, 0], [1, 1]],
        value_boxes={k: v for k, v in table.value_boxes.items() if k != "1:1"},
    )
    result = ParseResult([Page(0, "", "needs_ocr", [partial])]).pre_ingest()
    facts = [f for f in result.table_facts if "numeric_value" in f and not f.get("requires_review")]
    assert any(f.get("year") == 1977 and f["value"] == "20" for f in facts)
    assert not any(f.get("row") == 1 and f.get("column") == 1 for f in facts)


def test_local_scan_uses_onnx_strips_for_a_borderless_table(monkeypatch: pytest.MonkeyPatch) -> None:
    from s3dyeh.layout import Region
    from s3dyeh.table_geometry import COLUMN_CLASS, ROW_CLASS

    document, expected = _scan(ruled=False)
    readings = iter(value for row in expected for value in row[1:])
    labels = iter(row[0] for row in expected)
    monkeypatch.setattr(scanned_tables, "ArabicOCR", lambda *_: object())
    monkeypatch.setattr(scanned_tables, "_scan_label", lambda *_: (next(labels), True))
    monkeypatch.setattr(scanned_tables, "_numeric_read", lambda *_: (next(readings), True, False, []))

    class Structure:
        def predict(self, pix: pymupdf.Pixmap) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            # The model merges the middle numeric columns and crosses one printed baseline.
            cols = [(0, 0, 0.38, 1), (0.38, 0, 0.76, 1), (0.76, 0, 1, 1)]
            rows = [(0, a, 1, b) for a, b in zip((0, .23, .51, .78), (.23, .51, .78, 1), strict=True)]
            classes = [COLUMN_CLASS] * len(cols) + [ROW_CLASS] * len(rows)
            return np.array(classes), np.array(cols + rows), np.ones(len(classes))

    with document:
        page = document[0]
        region = Region("table", page.rect, .97)
        result = scanned_tables.recover_scanned_tables(
            page, Page(0, "", "needs_ocr", []), [region], None, False, structure=Structure(),
        )
    assert len(result.tables) == 1
    table = result.tables[0]
    assert table.cells == expected
    assert table.header_row_count == 1
    assert table.requires_review and len(table.value_boxes) == 9
    assert table.value_boxes["1:1"][2] < table.value_boxes["1:2"][0]
    assert table.value_boxes["1:1"][3] < table.value_boxes["2:1"][1]
    assert result.processing["scanned_table_geometry"] == {"onnx": 1}
    facts = ParseResult([result]).pre_ingest().retrieval_dict()["table_facts"]
    assert not any("numeric_value" in fact for fact in facts)


def test_onnx_radix_requires_fragment_agreement_and_an_isolated_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    crop = np.full((28, 74), 255, dtype=np.uint8)
    crop[4:24, 4:13] = crop[4:24, 15:24] = crop[4:24, 26:35] = crop[4:24, 43:53] = 0
    readings = iter((("-317", True), ("6", True), ("-317", True), ("86", True)))
    monkeypatch.setattr(scanned_tables, "_recognize", lambda *a, **k: next(readings))
    assert scanned_tables._read_spaced_radix(object(), crop, "-3176") == "-317.6"
    assert scanned_tables._read_spaced_radix(object(), crop, "-317 6") is None
    crop[4:24, 35:43] = 0
    assert scanned_tables._read_spaced_radix(object(), crop, "-3176") is None


def test_onnx_radix_reuses_verified_digit_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    crop = np.full((28, 74), 255, dtype=np.uint8)
    crop[4:24, 4:13] = crop[4:24, 15:24] = crop[4:24, 26:35] = crop[4:24, 43:53] = 0
    monkeypatch.setattr(scanned_tables, "_recognize", lambda *a, **k: pytest.fail("verified groups were read again"))
    assert scanned_tables._read_spaced_radix(object(), crop, "-317 6", {1}) == "-317.6"


def test_onnx_radix_uses_the_gap_that_matches_the_confirmed_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    crop = np.full((28, 80), 255, dtype=np.uint8)
    crop[4:24, 4:13] = crop[4:24, 19:28] = crop[4:24, 32:51] = crop[4:24, 58:68] = 0
    monkeypatch.setattr(scanned_tables, "_recognize", lambda *a, **k: pytest.fail("verified groups were read again"))
    assert scanned_tables._read_spaced_radix(object(), crop, "1234 5", {1}) == "1234.5"


def test_onnx_radix_retry_requires_the_verified_digits(monkeypatch: pytest.MonkeyPatch) -> None:
    crop = np.full((28, 55), 255, dtype=np.uint8)
    crop[4:24, 4:27] = crop[4:24, 35:46] = 0
    reads = iter((("23", True), ("6", True), ("23 8", True),
                  ("23", True), ("6", True), ("23 6", True), ("23 3", True)))
    monkeypatch.setattr(scanned_tables, "_recognize", lambda *a, **k: next(reads))
    assert scanned_tables._read_spaced_radix(object(), crop, "238", {1}, finer=lambda _: crop) == "23.8"
    assert scanned_tables._read_spaced_radix(object(), crop, "238", {1}, finer=lambda _: crop) is None


def test_visual_number_drops_only_a_physically_separate_raised_note() -> None:
    crop = np.full((35, 55), 255, dtype=np.uint8)
    crop[14:30, 5:37] = crop[2:8, 42:47] = 0
    raster, value = scanned_tables._numeric_raised_note(crop, "-48 2 ^")
    assert value == "-48 2"
    assert not np.any(raster[:14] < 185)
    assert np.array_equal(raster[14:], crop[14:])
    crop[2:8, 30:35] = 0
    assert scanned_tables._numeric_raised_note(crop, "-48 2 ^") is None


def test_visual_digit_reread_changes_only_the_letter(monkeypatch: pytest.MonkeyPatch) -> None:
    readings = iter((("1305", True), ("1305", True), ("1385", True)))
    monkeypatch.setattr(scanned_tables, "_recognize", lambda *a, **k: next(readings))
    def source(_: float) -> np.ndarray:
        return np.zeros((5, 5), dtype=np.uint8)

    assert scanned_tables._read_digit_lookalike(object(), "130S", source) == "1305"
    assert scanned_tables._read_digit_lookalike(object(), "130S", source) is None


def test_onnx_radix_shares_precision_only_within_a_consistent_year_series() -> None:
    cells = [
        ["2006", "2005", "2004", "Total", "2001", "2002", "2003"],
        ["14.5", "41.0", "", "", "1.24", "3.4", ""],
        ["9.2", "51.2", "", "", "1.25", "3.6", ""],
    ]
    precision = scanned_tables._visual_radix_precisions(cells, 1, set(range(7)))
    assert precision == {0: {1}, 1: {1}, 2: {1}, 4: {2}, 5: {1}}


def test_onnx_attached_minus_requires_two_matching_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    crop = np.full((28, 33), 255, dtype=np.uint8)
    crop[4:24, 13:22] = crop[13:17, 5:13] = 0
    assert scanned_tables._dash_at_edge(crop)
    reads = iter((("-14.9", True), ("-14.9", True), ("-14.9", True), ("14.9", True)))
    monkeypatch.setattr(scanned_tables, "_recognize", lambda *a, **k: next(reads))
    assert scanned_tables._read_fused_minus(object(), "14.9", lambda _: crop, 1.25) == "-14.9"
    assert scanned_tables._read_fused_minus(object(), "14.9", lambda _: crop, 1.25) is None
    assert not scanned_tables._dash_at_edge(crop[:, 13:])


def test_nuqta_repairs_only_the_unresolved_source_cell_in_scanned_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    document, expected = _scan()
    values = iter(value for row in expected for value in row[1:])
    labels = iter(row[0] for row in expected)

    def numeric(*args: object) -> tuple[str, bool, bool, list[str]]:
        value = next(values)
        return ("", False, False, ["11.2", "112"]) if value == "11.2" else (value, True, False, [])

    monkeypatch.setattr(scanned_tables, "_numeric_read", numeric)
    monkeypatch.setattr(scanned_tables, "_scan_label", lambda *args: (next(labels), True))
    monkeypatch.setattr(nuqta_cells, "_read_book_server", lambda *args, **kwargs: "١١٫٢")
    reader = nuqta_cells.NuqtaCellReader(PdfRuntime(arabic_book_api_base="http://nuqta-ocr:8080/v1",
                                                  arabic_book_model_id="nuqta-arabic-ocr-4b"))
    with document:
        table = recover_scan_table(document[0], pymupdf.Rect(8, 8, 252, 92), object(), 1, False, nuqta=reader)
    assert table is not None and table.cells == expected
    assert reader.calls == 1 and table.ocr_unverified_cells == []
    assert table.ocr_cross_checks[0]["status"] == "nuqta_cell_candidate"
    assert table.ocr_cross_checks[0]["bbox"] == table.value_boxes["1:1"]
    assert table.value_boxes["1:1"][0] < table.value_boxes["1:2"][0]


def test_ruled_scan_recovers_a_table_with_measure_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    document, expected = _scan(headings=["Area", "Land", "Water", "Total"])
    measures = iter(value for row in expected for value in row[1:])
    labels = iter(row[0] for row in expected)
    monkeypatch.setattr(scanned_tables, "_numeric_read", lambda *a: (next(measures), True, False, []))
    monkeypatch.setattr(scanned_tables, "_scan_label", lambda *a: (next(labels), True))
    with document:
        table = recover_scan_table(document[0], pymupdf.Rect(8, 8, 252, 92), object(), 1, False)
    assert table is not None
    assert table.cells == expected and table.header_row_count == 1
    assert table.column_header_paths == [["Area"], ["Land"], ["Water"], ["Total"]]
    assert len(table.value_boxes) == 9


def test_historical_arabic_decimal_and_trailing_sign_keep_printed_digit_order() -> None:
    assert _numeric_ink("27ر1") == "27.1"
    assert _numeric_ink("4ر6-") == "-4.6"
    assert _numeric_ink("-4ر6") == "-4.6"
    assert _numeric_ink("1978") == "1978"
    assert _numeric_ink("٣٢ و ٥ —") == "-32.5"
    assert _numeric_ink("٣٢ و ٥") == "32.5"
    assert _numeric_ink("32 و 5 أشخاص") == "32 و 5 أشخاص"
    assert _numeric_ink("1978–1979") == "1978–1979"


def test_cell_reader_retains_a_detached_minus_that_ocr_omits() -> None:
    class OCR:
        def _recognize(self, crop: np.ndarray, *, visual_order: bool = False) -> tuple[str, float]:
            return "316", 0.99

    crop = np.full((33, 100), 255, dtype=np.uint8)
    for x in (15, 28, 41):
        crop[8:25, x:x + 7] = 0
    crop[15:17, 59:80] = 0
    assert _numeric_read(OCR(), crop, None)[:2] == ("-316", True)
    crop[15:17, 59:80] = 255
    assert _numeric_read(OCR(), crop, None)[:2] == ("316", True)
    crop[1:3, 59:80] = 0
    assert _numeric_read(OCR(), crop, None)[:2] == ("316", True)


def test_matching_bilingual_scan_corrects_only_punctuation_and_flags_digit_conflicts() -> None:
    en = [
        ["Item", "1976", "1977", "1978"],
        ["A", "11.2", "20", "30"],
        ["B", "40", "50", "60"],
        ["Total", "51.2", "70", "90"],
    ]
    ar = [
        ["1978", "1977", "1976", "البيان"],
        ["30", "99", "112", "ألف"],
        ["60", "50", "40", "باء"],
        ["90", "70", "51.2", "المجموع"],
    ]
    source = Table(
        2,
        "page:2:scanned-table:1",
        None,
        "",
        en,
        1,
        [[x] for x in en[0]],
        "en.csv",
        column_edges=[0, 90, 140, 190, 240],
    )
    target = Table(
        1,
        "page:1:scanned-table:1",
        None,
        "",
        ar,
        1,
        [[x] for x in ar[0]],
        "ar.csv",
        column_edges=[0, 50, 100, 150, 240],
        value_boxes={"1:2": [100, 0, 150, 10], "1:1": [50, 0, 100, 10]},
    )
    pages = [Page(0, "", "needs_ocr", [target]), Page(1, "", "needs_ocr", [source])]
    fixed = reconcile_scanned_editions(pages)[0].tables[0]
    assert fixed.cells[1] == ["30", "", "11.2", "ألف"]
    assert fixed.ocr_unverified_cells == [[1, 1]]
    assert {check["status"] for check in fixed.ocr_cross_checks} == {"paired_punctuation", "conflicting_digits"}
    assert target.cells[1] == ["30", "99", "112", "ألف"]

    nuqta_pages = [replace(pages[0], status="ocr_extracted", processing={"nuqta_primary": {"status": "completed"}}), pages[1]]
    checked = reconcile_scanned_editions(nuqta_pages)[0]
    fixed = checked.tables[0]
    assert fixed.cells[1] == ["30", "99", "112", "ألف"] and fixed.value_boxes == target.value_boxes
    assert fixed.ocr_unverified_cells == [[1, 1], [1, 2]] and fixed.requires_review
    assert checked.status == "needs_ocr" and checked.processing["nuqta_primary"]["status"] == "needs_review"
    evidence = ParseResult([checked]).pre_ingest()
    assert not any(f.get("row") == 1 and f.get("column") in {1, 2} and not f.get("requires_review") for f in evidence.table_facts)


def test_scanned_subtraction_row_withholds_an_unconfirmed_positive_sign() -> None:
    cells = [["1978", "1977", "1976", "البيان"], ["-4.6", "2.0", "-1.1", "ناقصا الضرائب"]]
    table = Table(
        1,
        "page:1:scanned-table:1",
        None,
        "",
        cells,
        1,
        [[x] for x in cells[0]],
        "ar.csv",
        column_edges=[0, 50, 100, 150, 240],
        value_boxes={"1:1": [50, 0, 100, 10]},
    )
    fixed = reconcile_scanned_editions([Page(0, "", "needs_ocr", [table])])[0].tables[0]
    assert fixed.cells[1] == ["-4.6", "", "-1.1", "ناقصا الضرائب"]
    assert fixed.ocr_cross_checks[-1]["status"] == "conflicting_sign"


def test_historical_glyph_agreement_preserves_decimal_and_retains_alternative_readings() -> None:
    crop = np.full((20, 30), 255, dtype=np.uint8)
    crop[4:12, 4:8] = 0

    class Glyphs:
        def __init__(self, values: list[str | None]) -> None:
            self.values = iter(values)

        def read(self, image: np.ndarray, threshold: int) -> str | None:
            return next(self.values)

    class OCR:
        def _recognize(self, image: np.ndarray, *, visual_order: bool = False) -> tuple[str, float]:
            return "١٦", 0.96

    assert _numeric_read(OCR(), crop, Glyphs(["16.8", "16.8"])) == ("16.8", True, True, [])
    value, confirmed, glyph, alternatives = _numeric_read(OCR(), crop, Glyphs(["16.8", None, None, None]))
    assert not value and not confirmed and not glyph
    assert alternatives == ["16.8", "16"]


def test_decimal_curl_splits_one_reading_without_rewriting_a_full_height_digit(monkeypatch: pytest.MonkeyPatch) -> None:
    class OCR:
        def _recognize(self, image: np.ndarray, *, visual_order: bool = False) -> tuple[str, float]:
            columns = (image[:, :, 0] < 185).any(axis=0)
            runs = np.count_nonzero(np.diff(np.r_[False, columns]) == 1) // 2
            return {1: "4", 2: "12"}.get(runs, "1284"), 0.99

    crop = np.full((28, 51), 255, dtype=np.uint8)
    for x in (4, 14, 37):
        crop[6:19, x:x + 5] = 0
    crop[9:15, 27:30] = 0
    crop[14:17, 26:29] = 0
    crop[16:21, 24:27] = 0
    model = object.__new__(HistoricalDigits)
    monkeypatch.setattr(HistoricalDigits, "read", lambda *args: "1284")
    monkeypatch.setattr(HistoricalDigits, "classify", lambda *args: None)

    assert _numeric_read(OCR(), crop, model)[:2] == ("12.4", True)
    crop[:, 24:30] = 255
    crop[6:19, 24:30] = 0
    assert _numeric_read(OCR(), crop, model)[:2] == ("1284", True)


def test_numeric_views_accept_a_supported_radix_and_confirm_digit_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    clean, contrast, detail, verification = (np.full((3, 3), i, dtype=np.uint8) for i in range(4))
    values = ["-52.7", "-5297", "-527", "4125"]

    def read(ocr: object, crop: np.ndarray, *args: object) -> tuple[str, bool, bool, list[str]]:
        return values[int(crop[0, 0])], True, False, []

    monkeypatch.setattr(scanned_tables, "_numeric_read", read)
    model = object.__new__(HistoricalDigits)
    assert scanned_tables._read_number_views(object(), clean, contrast, model)[:2] == ("-52.7", True)
    values[:] = ["4120", "4120", "4125", "4125"]
    assert scanned_tables._read_number_views(
        object(), clean, contrast, model, finer=lambda factor: detail if factor < 2 else verification,
    )[:2] == ("4125", True)
    values[3] = "4126"
    assert scanned_tables._read_number_views(
        object(), clean, contrast, model, finer=lambda factor: detail if factor < 2 else verification,
    )[:2] == ("4120", True)
    values[:] = ["-12.4", "-12.4", "12.4", "12.4"]
    monkeypatch.setattr(scanned_tables, "_detached_minus", lambda image: image is contrast)
    assert scanned_tables._read_number_views(
        object(), clean, contrast, model, finer=lambda factor: detail if factor < 2 else verification,
    )[:2] == ("-12.4", True)
    monkeypatch.setattr(scanned_tables, "_numeric_read", lambda *args: ("4120", True, True, []))
    assert scanned_tables._read_number_views(
        object(), clean, contrast, model, finer=lambda _: pytest.fail("a verified glyph does not need another render"),
    )[:2] == ("4120", True)


def test_finer_cells_reuse_a_table_render_in_source_coordinates() -> None:
    document, _ = _scan()
    with document:
        page = document[0]
        frame = pymupdf.Rect(8.2, 8.4, 252.8, 91.8)
        raster_cache = {}
        for clip in (pymupdf.Rect(104.1, 34.8, 145.2, 47.7), pymupdf.Rect(155.2, 52.1, 195.8, 65.7)):
            recovered = scanned_tables._finer_number(page, frame, 4, raster_cache, clip, 1.5)
            direct = page.get_pixmap(matrix=pymupdf.Matrix(6, 6), clip=clip, colorspace=pymupdf.csGRAY, alpha=False)
            gray = np.frombuffer(direct.samples, dtype=np.uint8).reshape(direct.height, direct.width)
            expected = scanned_tables._number_contrast(gray)
            assert recovered.shape == expected.shape
            actual_ink, expected_ink = recovered < 185, expected < 185
            # MuPDF can slightly change antialiasing at different clip boundaries.
            assert (actual_ink & expected_ink).sum() / (actual_ink | expected_ink).sum() > 0.97
        assert set(raster_cache) == {1.5}


def test_paired_published_value_can_confirm_a_physically_positioned_glyph_candidate() -> None:
    en = [
        ["Item", "1976", "1977", "1978"],
        ["A", "11.2", "20", "30"],
        ["B", "40", "50", "60"],
        ["Total", "51.2", "70", "90"],
    ]
    ar = [
        ["1978", "1977", "1976", "البيان"],
        ["30", "", "11.2", "ألف"],
        ["60", "50", "40", "باء"],
        ["90", "70", "51.2", "المجموع"],
    ]
    source = Table(
        2,
        "page:2:scanned-table:1",
        None,
        "",
        en,
        1,
        [[x] for x in en[0]],
        "en.csv",
        column_edges=[0, 90, 140, 190, 240],
    )
    target = Table(
        1,
        "page:1:scanned-table:1",
        None,
        "",
        ar,
        1,
        [[x] for x in ar[0]],
        "ar.csv",
        column_edges=[0, 50, 100, 150, 240],
        requires_review=True,
        ocr_unverified_cells=[[1, 1]],
        ocr_candidates={"1:1": {"values": ["20", "200"], "bbox": [50, 0, 100, 10]}},
    )
    fixed = reconcile_scanned_editions([Page(0, "", "needs_ocr", [target]), Page(1, "", "needs_ocr", [source])])[
        0
    ].tables[0]
    assert fixed.cells[1][1] == "20"
    assert fixed.value_boxes["1:1"] == [50, 0, 100, 10]
    assert not fixed.ocr_unverified_cells
    assert fixed.ocr_cross_checks[-1]["status"] == "paired_glyph_candidate"
