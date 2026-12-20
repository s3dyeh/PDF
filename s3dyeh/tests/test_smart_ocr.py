from pathlib import Path
from typing import Callable

import pymupdf
import pytest

from s3dyeh import ParseResult, engine, extract, parse, pipeline, recovery, scan
from s3dyeh.arabic import recover_mixed_line


def _fixture(path: Path, rotation: int = 0, *, overlay: bool = False) -> None:
    with pymupdf.open() as doc, pymupdf.open() as raster:
        doc.new_page()
        doc.new_page().insert_text((40, 40), "Native 123")
        page = doc.new_page(width=600, height=800)
        page.insert_text((40, 40), "Original native record 481")
        image = raster.new_page(width=480, height=170)
        image.insert_text((20, 58), "Inventory reference 85421", fontsize=21)
        image.insert_text((20, 103), "Received 240 units", fontsize=19)
        page.insert_image((60, 350, 540, 520), pixmap=image.get_pixmap(matrix=pymupdf.Matrix(2, 2)))
        if overlay:
            page.insert_text((85, 404), "Inventory reference 85421")
        page.set_rotation(rotation)
        doc.save(path)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_routes_only_uncovered_regions_and_preserves_coordinates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_runtime_config: Callable, rotation: int
) -> None:
    path = tmp_path / "mixed.pdf"
    _fixture(path, rotation)
    pdf_runtime_config(ocr={"tessdataDirectory": str(tmp_path), "revision": "test"})
    calls = []

    def read(page: pymupdf.Page, box: pymupdf.Rect, tessdata: str, dpi: int) -> list:
        assert not page.rotation and box == pymupdf.Rect(60, 350, 540, 520)
        calls.append(dpi)
        return [("Inventory reference 85421", pymupdf.Rect(80, 390, 320, 412))]

    monkeypatch.setattr(scan, "read_region", read)
    monkeypatch.setattr(extract, "_ocr_blocks", lambda *_a, **_k: pytest.fail("full-page OCR"))
    monkeypatch.setattr(pipeline, "_recover_local_pages", lambda *_a, **_k: pytest.fail("unnecessary recovery"))
    doc = parse(path, image_analysis=False)
    assert [p.status for p in doc.pages] == ["blank", "extracted", "ocr_extracted"]
    assert [p.processing["route"] for p in doc.pages] == ["blank", "native", "mixed"]
    assert len(calls) == 2 and calls[0] < calls[1]
    assert doc.usage["ocr"]["pages"] == [3]
    assert doc.usage["ocr"]["engines"] == {"tesseract": 2}
    p = doc.pages[-1]
    assert p.text.count("481") == p.text.count("85421") == 1
    with pymupdf.open(path) as original:
        assert original[2].rotation == rotation
        expected = pymupdf.Rect(80, 390, 320, 412) * original[2].rotation_matrix
    assert next(b.bbox for b in p.blocks if "85421" in b.text) == tuple(expected)
    assert p.processing["regions_accepted"] == 1
    assert doc.pre_ingest().quality_report["page_routes"] == {"native": 1, "blank": 1, "mixed": 1}
    doc.save(tmp_path / "export")
    assert ParseResult.load(tmp_path / "export").pages[-1].processing == p.processing


def test_native_mode_and_searchable_overlay_skip_region_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_runtime_config: Callable
) -> None:
    pdf_runtime_config(ocr={"tessdataDirectory": str(tmp_path), "revision": "test"})
    monkeypatch.setattr(scan, "read_region", lambda *_: pytest.fail("unexpected OCR"))
    path = tmp_path / "mixed.pdf"
    _fixture(path)
    assert "85421" not in parse(path, ocr_mode="txt").pages[2].text
    path = tmp_path / "layer.pdf"
    _fixture(path, overlay=True)
    assert parse(path, page_range="3").pages[0].text.count("85421") == 1


def test_white_graphics_are_blank_without_hiding_visible_marks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "painted-blank.pdf"
    with pymupdf.open() as doc:
        white = doc.new_page(width=200, height=200)
        white.draw_rect(white.rect, color=None, fill=(1, 1, 1))
        ink = doc.new_page(width=200, height=200)
        ink.draw_rect((20, 20, 180, 40), color=None, fill=(0.5, 0.5, 0.5))
        doc.save(path)
    pending = []

    def recover(_path: Path, pages: list[int], **_options: object) -> None:
        pending.extend(pages)

    monkeypatch.setattr(pipeline, "_recover_local_pages", recover)
    doc = parse(path, image_analysis=False)
    assert [p.status for p in doc.pages] == ["blank", "needs_ocr"]
    assert [p.processing["route"] for p in doc.pages] == ["blank", "scan"]
    assert pending == [2]


def test_clipped_trim_artwork_does_not_count_as_a_scanned_page() -> None:
    with pymupdf.open() as doc:
        bleed = doc.new_page(width=200, height=200)
        bleed.draw_rect((-20, 0, 3, 200), color=None, fill=(0.4, 0.4, 0.4))
        assert scan.blank_background(bleed, bleed.get_bboxlog())
        mark = doc.new_page(width=200, height=200)
        mark.draw_rect((1, 20, 3, 30), color=None, fill=(0.4, 0.4, 0.4))
        assert not scan.blank_background(mark, mark.get_bboxlog())


def test_visually_white_page_with_white_text_is_distinct_from_visible_text() -> None:
    with pymupdf.open() as doc:
        blank = doc.new_page(width=200, height=200)
        blank.insert_text((20, 50), "Invisible", color=(1, 1, 1))
        assert scan.visually_white(blank)
        blank.insert_text((20, 80), "Visible", color=(0.8, 0.8, 0.8))
        assert not scan.visually_white(blank)


def test_changed_number_keeps_region_unresolved_and_preserves_native(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_runtime_config: Callable
) -> None:
    path = tmp_path / "conflict.pdf"
    _fixture(path)
    pdf_runtime_config(ocr={"tessdataDirectory": str(tmp_path), "revision": "test"})
    reads = iter(["Received 240 units", "Received 249 units"])
    monkeypatch.setattr(scan, "read_region", lambda *_: [(next(reads), pymupdf.Rect(80, 390, 320, 412))])
    monkeypatch.setattr(pipeline, "_recover_local_pages", lambda *_a, **_k: pytest.fail("bypassed region check"))
    page = parse(path, page_range="3", image_analysis=False).pages[0]
    assert page.status == "needs_ocr" and page.text == "Original native record 481"
    assert page.processing["issues"] == ["region_disagreement"]
    assert page.processing["regions_accepted"] == 0


def test_rotated_scan_retry_is_bounded_and_keeps_arabic_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_runtime_config: Callable
) -> None:
    path = tmp_path / "scan.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=300, height=450)
        page.draw_line((10, 10), (200, 10))
        page.set_rotation(90)
        doc.save(path)
    pdf_runtime_config(ocr={"tessdataDirectory": str(tmp_path), "revision": "test"})
    calls = []

    def read(scan_page: pymupdf.Page, number: int, _dir: str, **kwargs: object) -> list:
        assert scan_page.rotation == 0
        calls.append(kwargs.get("dpi", 200))
        if len(calls) == 1:
            return []
        return [
            extract._unit(
                "scan",
                "page:1:ocr:0",
                "المختبر١٣٧يوما",
                extraction_method="tesseract",
                page=number,
                bounds=[20, 40, 200, 60],
            )
        ]

    monkeypatch.setattr(extract, "_ocr_blocks", read)
    page = parse(path, image_analysis=False).pages[0]
    assert page.status == "ocr_extracted" and page.text == "المختبر ١٣٧ يوما"
    assert len(calls) == 2 and calls[0] != calls[1]
    assert page.blocks[0].bbox == (390, 20, 410, 200)
    assert page.processing["attempts"] == 2


def test_region_missing_ocr_is_reported_without_losing_native(tmp_path: Path) -> None:
    path = tmp_path / "mixed.pdf"
    _fixture(path)
    page = parse(path, page_range="3", image_analysis=False).pages[0]
    assert page.status == "needs_ocr"
    assert page.processing["issues"] == ["region_ocr_unavailable"]
    assert page.text == "Original native record 481"


def test_lazy_layout_model_is_only_loaded_for_selected_complex_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_runtime_config: Callable
) -> None:
    path = tmp_path / "layout.pdf"
    _fixture(path)
    for name in ("layout.onnx", "layout.yml"):
        (tmp_path / name).touch()
    pdf_runtime_config(local={"modelDirectory": str(tmp_path), "modelRevision": "test"})
    calls = []

    class Layout:
        def __init__(self, folder: Path) -> None:
            calls.append("load")

        def regions(self, page: pymupdf.Page) -> list:
            calls.append(page.number + 1)
            return []

    monkeypatch.setattr(engine, "Layout", Layout)
    parse(path, tier="flash", page_range="1-2")
    assert calls == []
    assert parse(path, tier="flash").tier == "flash"
    assert calls == ["load", 3]
    calls.clear()
    parse(path, tier="flash", layout_pages="all")
    assert calls == ["load", 2, 3]
    calls.clear()
    parse(path, page_range="1-2", layout_pages="auto")
    assert calls == []
    parse(path, layout_pages="auto")
    assert calls == ["load", 3]
    calls.clear()
    result = parse(path)
    assert result.tier == "auto"
    assert calls == ["load", 3]
    assert [p.processing["tier"] for p in result.pages] == ["flash", "flash", "basic"]
    calls.clear()
    assert parse(path, tier="basic").tier == "basic"
    assert calls == ["load", 2, 3]
    calls.clear()
    parse(path, layout_pages="all")
    assert calls == ["load", 2, 3]


def test_region_budget_limits_extra_work(monkeypatch: pytest.MonkeyPatch) -> None:
    box = pymupdf.Rect(10, 10, 300, 80)
    monkeypatch.setattr(scan, "read_region", lambda *_: [("Approved 721", box)])
    with pymupdf.open() as doc:
        report = {"issues": [], "attempts": 0}
        scan.read_panels(doc.new_page(), [box] * (scan.MAX_REGIONS + 3), "local", report)
    assert report["attempts"] == 2 * scan.MAX_REGIONS
    assert report["issues"] == ["region_budget"]


def test_disputed_line_does_not_remove_consistent_neighbours(monkeypatch: pytest.MonkeyPatch) -> None:
    first = pymupdf.Rect(12, 12, 180, 28)
    second = pymupdf.Rect(12, 45, 180, 60)
    reads = iter(["12.5", "125"])
    monkeypatch.setattr(scan, "read_region", lambda *_: [("Record 716", first), (next(reads), second)])
    with pymupdf.open() as doc:
        report = {"issues": [], "attempts": 0}
        result = scan.read_panels(doc.new_page(), [first | second], "local", report)
    assert result == [("Record 716", first)] and report["issues"] == ["region_disagreement"]


def test_composed_graphic_is_left_for_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "graphic.pdf"
    _fixture(path)
    with pymupdf.open(path) as doc:
        page = doc[2]
        monkeypatch.setattr(
            page, "get_image_info", lambda: [{"bbox": (60, 350, 540, 520)}, {"bbox": (62, 352, 520, 510)}]
        )
        assert scan.text_panels(page, []) == []


def test_preserve_arabic_line_and_only_add_unambiguous_numeric_run() -> None:
    original = ("المختبر يوما", 0.94)
    parts = [("يوما۔", 0.88), ("137", 0.999), ("المختبر", 0.98)]
    assert recover_mixed_line(original, parts) == ("المختبر 137 يوما", 0.94)
    assert recover_mixed_line(original, [parts[0], ("١٣٧", 0.99), parts[2]])[0] == "المختبر ١٣٧ يوما"
    assert recover_mixed_line(original, [parts[0], ("1", 0.99), ("37", 0.99), parts[2]]) == original
    assert recover_mixed_line(original, [*parts[:2], ("المخبر", 0.99)]) == original
    assert recover_mixed_line(original, [parts[0], ("137", 0.85), parts[2]]) == original


@pytest.mark.parametrize(
    ("value", "accepted"), [("137", True), ("١٣٧", True), ("139", False), ("-137", False), ("", False)]
)
def test_independent_engine_cannot_overwrite_scored_number(value: str, accepted: bool) -> None:
    units = [
        {
            "textContent": "المختبر 137 يوما",
            "locatorJson": {"page": 1, "bbox": [10, 10, 300, 80], "recognitionScore": 0.99},
        }
    ]
    lines = [(f"المختبر {value} يوما", pymupdf.Rect(15, 20, 290, 60))]
    assert bool(recovery._verify_scan_regions(units, lines)) is accepted


def test_weak_line_retry_requires_same_content_and_stronger_score(monkeypatch: pytest.MonkeyPatch) -> None:
    from s3dyeh.ocr import ArabicOCR

    reader = object.__new__(ArabicOCR)
    reads = iter([("Expiry 2026", 0.98), ("Expiry 2025", 0.65), ("Expiry 2025", 0.97)])
    monkeypatch.setattr(reader, "_recognize", lambda _: next(reads))
    with pymupdf.open() as doc:
        page = doc.new_page()
        box = pymupdf.Rect(50, 100, 320, 150)
        assert reader._retry_line(page, box, "Expiry 2025") == ("", 0.0)
        assert reader._retry_line(page, box, "Expiry 2025") == ("", 0.0)
        assert reader._retry_line(page, box, "Expiry 2025") == ("Expiry 2025", 0.97)


def test_mixed_record_number_is_not_a_running_header() -> None:
    from s3dyeh.layout import Region

    with pymupdf.open() as doc:
        page = doc.new_page()
        units = [
            extract._unit("native", "n", "Record 481", extraction_method="pymupdf", page=1, bounds=[10, 8, 200, 24]),
            extract._unit(
                "panel", "p", "Units 240", extraction_method="tesseract-region", page=1, bounds=[10, 170, 200, 205]
            ),
        ]
        parsed = engine._page_result(
            page, units, "ocr_extracted", False, [Region("header", pymupdf.Rect(10, 8, 200, 24), 0.99)]
        )
        passages = ParseResult([parsed]).pre_ingest().retrieval_passages()
        assert [p["text"] for p in passages] == ["Record 481", "Units 240"]
