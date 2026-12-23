from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from subprocess import TimeoutExpired
from typing import Never

import pymupdf
import pytest

from s3dyeh import parse, pipeline
from s3dyeh.extract import _unit


def test_native_artwork_overlays_are_deferred_to_visual_review_with_vllm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_runtime_config: Callable[..., Path],
) -> None:
    from s3dyeh import nuqta_primary

    source = tmp_path / "artwork-and-scan.pdf"
    with pymupdf.open() as raster, pymupdf.open() as document:
        image = raster.new_page(width=250, height=300)
        image.insert_text((25, 150), "Scanned source content")
        pixmap = image.get_pixmap()
        cover = document.new_page(width=250, height=300)
        cover.insert_image(cover.rect, pixmap=pixmap)
        cover.insert_text((30, 100), "Culture statistics")
        cover.insert_text((30, 180), "September 2026")
        scan = document.new_page(width=250, height=300)
        scan.insert_image(scan.rect, pixmap=pixmap)
        scan.insert_text((100, 285), "2")
        contact = document.new_page(width=250, height=300)
        contact.insert_image(contact.rect, pixmap=pixmap)
        contact.insert_text((100, 285), "3")
        for i in range(30):
            contact.draw_rect((30 + i, 70, 31 + i, 75), color=None, fill=(0, .2, .5))
        document.save(source)
    pdf_runtime_config(ocr={"arabicBook": {
        "apiBase": "http://nuqta-ocr:8080/v1", "modelId": "nuqta-arabic-ocr-4b", "revision": "test",
    }})
    calls = []

    def read_scan(page: pymupdf.Page, *args: object, **kwargs: object) -> tuple[list[dict], dict, bool]:
        calls.append(page.number + 1)
        return [], {"status": "needs_review", "calls": 1}, False

    monkeypatch.setattr(nuqta_primary, "read_scan_page", read_scan)
    result = pipeline.extract_with_recovery(source, review_native_artwork=True)
    assert calls == [2]
    assert [p.get("recovery") for p in result["pageProcessing"]] == [
        "native_artwork_visual_review", "incomplete", "native_artwork_visual_review",
    ]
    assert result["needsVlmPages"] == [1, 2, 3]
    assert any(u["textContent"] == "Culture statistics" for u in result["units"])

    calls.clear()
    pipeline.extract_with_recovery(source)
    assert calls == [1, 2, 3]


def test_nuqta_is_the_only_ocr_engine_for_scans_and_failure_stays_for_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_runtime_config: Callable[..., Path],
) -> None:
    from s3dyeh import nuqta_page_reader, runtime

    source = tmp_path / "nuqta-scan.pdf"
    with pymupdf.open() as raster, pymupdf.open() as document:
        image = raster.new_page(width=200, height=100)
        image.insert_text((20, 45), "Printed source 123")
        page = document.new_page(width=200, height=100)
        page.insert_image(page.rect, pixmap=image.get_pixmap())
        document.new_page().insert_text((30, 40), "Native PDF text 456")
        document.save(source)
    pdf_runtime_config(ocr={"tessdataDirectory": str(tmp_path), "revision": "legacy", "arabicBook": {
        "apiBase": "http://nuqta-ocr:8080/v1", "modelId": "nuqta-arabic-ocr-4b", "revision": "test",
    }})
    assert runtime.load_pdf_runtime().tessdata_dir is None
    calls = []

    def model(*args: object, **kwargs: object) -> nuqta_page_reader.Reading:
        calls.append(1)
        return nuqta_page_reader.Reading("Printed source 123", True, "stop")

    monkeypatch.setattr(nuqta_page_reader, "_server_read", model)
    monkeypatch.setattr(pipeline, "_recover_local_pages", lambda *a, **k: pytest.fail("local OCR invoked"))
    result = parse(source, auto_models=False, image_analysis=False)
    assert calls == [1]
    assert result.pages[0].status == "ocr_extracted"
    assert result.pages[0].processing["nuqta_primary"]["status"] == "completed"
    assert "Printed source 123" in result.pages[0].text
    assert "Native PDF text 456" in result.pages[1].text
    assert "nuqta_primary" not in result.pages[1].processing
    evidence = pipeline.extract_pdf_document(source, auto_models=False)
    assert calls == [1, 1] and not evidence["needsVlmPages"]
    assert evidence["pageProcessing"][0]["nuqta_primary"]["status"] == "completed"

    monkeypatch.setattr(nuqta_page_reader, "_server_read", lambda *a, **k: nuqta_page_reader.Reading("", False, "timeout"))
    failed = parse(source, auto_models=False, image_analysis=False, page_range="1")
    assert failed.pages[0].status == "needs_ocr"
    assert failed.pages[0].processing["nuqta_primary"]["status"] == "needs_review"
    assert not failed.pages[0].text


def test_caller_owned_model_transports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import json

    from s3dyeh import ModelRequest, Nuqta, VLLM, extract_pdf_document, parse_async
    from s3dyeh import nuqta_page_reader
    from s3dyeh.runtime import load_pdf_runtime

    pytest.importorskip("jsonschema")
    source = tmp_path / "external-clients.pdf"
    with pymupdf.open() as raster, pymupdf.open() as document:
        image = raster.new_page(width=200, height=100)
        image.insert_text((20, 45), "Printed source 123")
        scan = document.new_page(width=200, height=100)
        scan.insert_image(scan.rect, pixmap=image.get_pixmap())
        artwork = document.new_page(width=420, height=350)
        artwork.insert_text((30, 45), "Weekly readings")
        artwork.draw_circle((180, 150), 60, fill=(0.2, 0.8, 0.4))
        artwork.insert_text((155, 150), "321")
        artwork.insert_text((260, 155), "812")
        document.new_page().insert_text((30, 40), "Native PDF text 456")
        document.save(source)
    calls = []

    def external_ocr(image: bytes) -> str:
        assert image.startswith(b"\x89PNG")
        calls.append("ocr")
        return "Printed source 123"

    def external_model(task: ModelRequest) -> str:
        assert task.model == "caller-selected-vision"
        assert task.image.startswith(b"\x89PNG") and task.schema
        calls.append("vision")
        return json.dumps({"headings": [], "text": [], "panels": [], "uncertain": []})

    ocr = Nuqta(external_ocr)
    vision = VLLM(model="caller-selected-vision", transport=external_model, page_context=True)
    monkeypatch.setattr(nuqta_page_reader, "_server_read", lambda *a, **k: pytest.fail("internal OCR transport used"))
    monkeypatch.setattr(VLLM, "_request", lambda *a, **k: pytest.fail("internal model transport used"))

    evidence = extract_pdf_document(source, auto_models=False, nuqta=ocr, vllm=vision)
    assert calls == ["ocr", "vision"] and evidence["ok"]
    assert evidence["visionReviews"][0]["reason"] == "no_statistical_panel"
    assert any(u["textContent"] == "Printed source 123" for u in evidence["units"])
    assert not load_pdf_runtime().arabic_book_enabled

    calls.clear()
    parsed = asyncio.run(parse_async(source, auto_models=False, nuqta=ocr, vllm=vision))
    assert calls == ["ocr", "vision"] and parsed.pages[0].status == "ocr_extracted"
    assert "Native PDF text 456" in parsed.pages[2].text

    calls.clear()
    skipped = extract_pdf_document(source, auto_models=False, nuqta=ocr)
    assert "visionReviews" not in skipped and "vision" not in calls


def test_injected_ocr_unavailability_preserves_native_text(tmp_path: Path) -> None:
    from s3dyeh import Nuqta, extract_pdf_document

    source = tmp_path / "unavailable-client.pdf"
    with pymupdf.open() as raster, pymupdf.open() as document:
        image = raster.new_page(width=200, height=100)
        image.insert_text((20, 45), "Printed source 123")
        for _ in range(2):
            scan = document.new_page(width=200, height=100)
            scan.insert_image(scan.rect, pixmap=image.get_pixmap())
        document.new_page().insert_text((30, 40), "Native PDF text 456")
        document.save(source)
    calls = []

    def unavailable(image: bytes) -> str:
        calls.append(image)
        raise ConnectionError("unreachable")

    result = extract_pdf_document(source, auto_models=False, nuqta=Nuqta(unavailable))
    assert len(calls) == 1 and result["needsVlmPages"] == [1, 2]
    assert any(u["textContent"] == "Native PDF text 456" for u in result["units"])


def test_busy_nuqta_does_not_queue_each_remaining_scan_or_silently_export_empty_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_runtime_config: Callable[..., Path],
) -> None:
    from s3dyeh import nuqta_page_reader

    source = tmp_path / "busy-nuqta.pdf"
    with pymupdf.open() as raster, pymupdf.open() as document:
        image = raster.new_page(width=200, height=100)
        image.insert_text((20, 45), "Printed source 123")
        for _ in range(3):
            page = document.new_page(width=200, height=100)
            page.insert_image(page.rect, pixmap=image.get_pixmap())
        document.new_page().insert_text((30, 40), "Native PDF text 456")
        document.save(source)
    pdf_runtime_config(ocr={"arabicBook": {
        "apiBase": "http://nuqta-ocr:8080/v1", "modelId": "nuqta-arabic-ocr-4b", "revision": "test",
    }})
    calls = []

    def busy(*args: object, **kwargs: object) -> nuqta_page_reader.Reading:
        calls.append(1)
        return nuqta_page_reader.Reading("", False, "server_busy", 0)

    monkeypatch.setattr(nuqta_page_reader, "_server_read", busy)
    result = parse(source, auto_models=False, image_analysis=False)
    assert calls == [1]
    assert all(p.processing["nuqta_primary"]["reading_status"] == "server_busy" for p in result.pages[:3])
    assert all("server_busy" in p.markdown() for p in result.pages[:3])
    assert "Native PDF text 456" in result.pages[3].text
    assert all(not p.text and p.status == "needs_ocr" for p in result.pages[:3])

    # A new parse can use the service again once it has recovered.
    monkeypatch.setattr(nuqta_page_reader, "_server_read", lambda *a, **k: nuqta_page_reader.Reading("Read 123", True, "stop"))
    recovered = parse(source, auto_models=False, image_analysis=False)
    assert all(p.text == "Read 123" and p.status == "ocr_extracted" for p in recovered.pages[:3])


def test_scanned_pdf_with_invisible_ocr_is_read_from_the_image(tmp_path: Path) -> None:
    from s3dyeh.scan import discard_hidden_scan_ocr

    source = tmp_path / "searchable-scan.pdf"
    with pymupdf.open() as raster, pymupdf.open() as document:
        image = raster.new_page(width=240, height=240)
        image.insert_text((20, 40), "Printed figures 123")
        page = document.new_page(width=240, height=240)
        page.insert_image(page.rect, pixmap=image.get_pixmap())
        page.insert_text((20, 40), "Incorrect searchable text 987", render_mode=3)
        page = document.new_page(width=240, height=240)
        page.insert_image(page.rect, pixmap=image.get_pixmap())
        page.insert_text((20, 100), "Visible native caption")
        document.save(source)
    original = source.read_bytes()
    with pymupdf.open(source) as document:
        printed = document[0].get_pixmap().samples
        assert discard_hidden_scan_ocr(document, [1, 2]) == {1}
        assert document[0].get_pixmap().samples == printed
        assert not document[0].get_text("words")

    result = parse(source, image_analysis=False, auto_models=False, page_range="1")
    assert result.pages[0].processing["route"] == "scan"
    assert result.pages[0].processing["embedded_ocr_ignored"] is True
    assert "Incorrect searchable text" not in result.pages[0].text

    evidence = pipeline.extract_pdf_document(source, auto_models=False)
    assert evidence["pageProcessing"][0]["embedded_ocr_ignored"] is True
    assert evidence["pageProcessing"][0]["route"] == "scan"
    assert any("Visible native caption" in u["textContent"] for u in evidence["units"])
    assert not any("Incorrect searchable text" in u["textContent"] for u in evidence["units"])
    assert source.read_bytes() == original


@pytest.mark.parametrize("worker_available", [True, False])
def test_image_only_pages_are_recovered_by_local_ocr_before_tesseract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_runtime_config: Callable[..., Path], worker_available: bool
) -> None:
    from s3dyeh import extract, runtime

    source = tmp_path / "scan.pdf"
    with pymupdf.open() as raster, pymupdf.open() as document:
        image = raster.new_page(width=100, height=100)
        image.insert_text((10, 40), "Scanned source")
        page = document.new_page(width=100, height=100)
        page.insert_image(page.rect, pixmap=image.get_pixmap())
        document.save(source)
    for name in runtime.OCR_FILES:
        (tmp_path / name).touch()
    pdf_runtime_config(
        local={"modelDirectory": str(tmp_path), "modelRevision": "test"},
        ocr={"tessdataDirectory": str(tmp_path), "revision": "test"},
    )
    recovered = _unit("local", "page:1:local:0", "Scanned source", extraction_method="s3dyeh-ocr",
                      page=1, bounds=[10, 25, 90, 45])
    calls = []

    def ocr_blocks(*_args: object, **_kwargs: object) -> list[dict]:
        assert calls == ["local"] and not worker_available
        calls.append("tesseract")
        return [recovered]

    def recover(_source: Path, pages: list[int], *, deadline: float) -> dict:
        assert pages == [1] and deadline > 0
        calls.append("local")
        if not worker_available:
            return {"ok": False, "error": "worker_failed"}
        return {"ok": True, "units": [recovered], "parserVersions": {},
                "coverage": {"totalPages": 1, "pages": [{"page": 1, "status": "ocr_extracted"}]}}

    monkeypatch.setattr(extract, "_ocr_blocks", ocr_blocks)
    monkeypatch.setattr(pipeline, "_recover_local_pages", recover)
    result = pipeline.extract_pdf_document(source, auto_models=False)
    assert result["needsVlmPages"] == []
    assert result["units"] == [recovered]
    assert calls == (["local"] if worker_available else ["local", "tesseract"])


def test_interactive_scanned_pages_report_progress_before_next_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from s3dyeh import engine

    source = tmp_path / "scans.pdf"
    with pymupdf.open() as raster, pymupdf.open() as document:
        sample = raster.new_page(width=100, height=100)
        sample.insert_text((10, 40), "Scanned source")
        for _ in range(3):
            page = document.new_page(width=100, height=100)
            page.insert_image(page.rect, pixmap=sample.get_pixmap())
        document.save(source)
    progress = []
    batches = []

    def recover(_path: Path, *, start_page: int, max_pages: int, **_options: object) -> dict:
        batches.append((start_page, max_pages))
        assert progress[-1][0] == start_page - 1
        rows = [{"page": n, "status": "needs_ocr"} for n in range(start_page, start_page + max_pages)]
        return {"ok": True, "units": [], "coverage": {"totalPages": 3, "pages": rows}}

    monkeypatch.setattr(engine, "extract_with_recovery", recover)
    parse(source, image_analysis=False, on_progress=lambda done, total: progress.append((done, total)))
    assert batches == [(1, 1), (2, 1), (3, 1)]
    assert progress == [(0, 3), (1, 3), (2, 3), (3, 3)]


def test_parse_keeps_physical_order_and_deduplicates_overlaps(tmp_path: Path) -> None:
    source = tmp_path / "ranges.pdf"
    with pymupdf.open() as doc:
        for number in range(1, 6):
            doc.new_page().insert_text((45, 45), f"Original page number {number}")
        doc.save(source)

    result = parse(source, page_range="4-5,2,4", ocr_mode="txt")
    assert [page.page_idx for page in result.pages] == [1, 3, 4]
    assert result.markdown().count("بداية الصفحة") == 3
    assert result.markdown().count("نهاية الصفحة") == 3
    assert result.markdown(page_breaks=False) == "\n\n".join(f"Original page number {n}" for n in (2, 4, 5))
    for invalid in ("0", "1-6", "4-2"):
        with pytest.raises(ValueError, match="Page range"):
            parse(source, page_range=invalid)


def test_pdf_pipeline_merges_local_only_on_unresolved_original_pages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "source.pdf"
    native_units = [
        _unit(
            "native-2",
            "page:2:block:0",
            "Native verified page",
            extraction_method="pymupdf",
            page=2,
            bounds=[0, 20, 100, 40],
        ),
        _unit(
            "native-3",
            "page:3:block:0",
            "Verified title",
            extraction_method="pymupdf",
            page=3,
            bounds=[0, 20, 100, 40],
        ),
    ]
    native = {
        "ok": True,
        "units": native_units,
        "parserVersions": {"pdf-extraction-pipeline": "builtin-v1"},
        "coverage": {
            "totalPages": 5,
            "pages": [
                {"page": 2, "status": "extracted"},
                {"page": 3, "status": "needs_ocr"},
                {"page": 4, "status": "needs_ocr"},
            ],
        },
        "needsVlmPages": [3, 4],
    }

    def local_unit(page: int, text: str, bounds: list[float], index: int) -> dict[str, object]:
        return _unit(
            f"local-{page}-{index}",
            f"page:{page}:local:{index}",
            text,
            extraction_method="s3dyeh-ocr-tesseract",
            page=page,
            bounds=bounds,
        )

    earlier = local_unit(3, "طلب دعم", [0, 0, 100, 15], 2)
    recovered = local_unit(3, "128 days", [0, 60, 100, 80], 1)
    partial = local_unit(4, "A partial footnote", [0, 20, 100, 40], 0)

    def extract(source: Path, *, max_pages: int, start_page: int) -> dict[str, object]:
        assert (source, max_pages, start_page) == (path, 3, 2)
        return native

    def recover(source: Path, candidates: list[int], *, deadline: float) -> dict[str, object]:
        assert source == path
        assert candidates == [3, 4]
        assert deadline > 0
        return {
            "ok": True,
            "units": [
                local_unit(2, "Outside request", [0, 60, 100, 80], 0),
                local_unit(3, "Verified title duplicate", [0, 20, 100, 40], 0),
                recovered,
                earlier,
                partial,
            ],
            "parserVersions": {"s3dyeh": "1.0.0"},
            "coverage": {
                "totalPages": 5,
                "pages": [
                    {"page": 2, "status": "extracted"},
                    {"page": 3, "status": "ocr_extracted"},
                    {"page": 4, "status": "needs_ocr"},
                ],
            },
        }

    monkeypatch.setattr(pipeline, "extract_pdf", extract)
    monkeypatch.setattr(pipeline, "_recover_local_pages", recover)

    result = pipeline.extract_pdf_document(path, start_page=2, max_pages=3)

    assert result["units"] == [native_units[0], earlier, native_units[1], recovered, partial]
    assert result["coverage"]["pages"] == [
        {"page": 2, "status": "extracted"},
        {"page": 3, "status": "ocr_extracted"},
        {"page": 4, "status": "needs_ocr"},
    ]
    assert result["needsVlmPages"] == [4]
    assert result["parserVersions"] == {"pdf-extraction-pipeline": "builtin-v1", "s3dyeh": "1.0.0"}


def test_local_worker_timeout_preserves_native_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pdf_runtime_config: Callable[..., Path]
) -> None:
    path = tmp_path / "source.pdf"
    pdf_runtime_config(local={"modelDirectory": str(tmp_path), "modelRevision": "pinned"})
    native = {"ok": True, "needsVlmPages": [3, 5], "pageProcessing": [{"page": n, "route": "scan"} for n in (3, 5)]}
    monkeypatch.setattr(pipeline, "extract_pdf", lambda *_args, **_kwargs: native)

    def timeout(arguments: list[str], **options: object) -> Never:
        assert arguments[1:4] == ["-m", "s3dyeh.recovery", str(path)]
        assert arguments[-2:] == ["3", "5"]
        assert 0 < options["timeout"] < pipeline.PDF_PARSE_TIMEOUT_SECONDS
        assert options["check"] is True
        raise TimeoutExpired(arguments, options["timeout"])

    monkeypatch.setattr(pipeline.subprocess, "run", timeout)

    assert pipeline.extract_pdf_document(path) is native
    assert [r["recovery"] for r in native["pageProcessing"]] == ["timeout", "timeout"]


def test_failed_ocr_batch_is_split_before_page_review(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    native = {"ok": True, "units": [], "parserVersions": {}, "needsVlmPages": [1, 2],
              "coverage": {"totalPages": 2, "pages": [{"page": n, "status": "needs_ocr"} for n in (1, 2)]},
              "pageProcessing": [{"page": n, "route": "scan", "issues": []} for n in (1, 2)]}
    monkeypatch.setattr(pipeline, "extract_pdf", lambda *_a, **_k: native)
    attempts = []

    def recover(_path: Path, pages: list[int], *, deadline: float) -> dict:
        attempts.append(pages)
        if len(pages) > 1:
            return {"ok": False, "error": "timeout"}
        number = pages[0]
        return {"ok": True, "units": [_unit(f"ocr-{number}", f"page:{number}:ocr", f"Text {number}",
                                           extraction_method="s3dyeh-ocr", page=number, bounds=[10, 10, 50, 20])],
                "coverage": {"totalPages": 2, "pages": [{"page": number, "status": "ocr_extracted"}]},
                "parserVersions": {}, "pageProcessing": [{"page": number, "ocr_calls": {"onnx_detection": 1},
                                                          "line_retries": 0, "issues": []}]}

    monkeypatch.setattr(pipeline, "_recover_local_pages", recover)
    result = pipeline.extract_with_recovery(tmp_path / "source.pdf", retry_failed=True)
    assert attempts == [[1, 2], [1], [2]]
    assert result["needsVlmPages"] == []
    assert [p["recovery"] for p in result["pageProcessing"]] == ["completed", "completed"]
    assert [p["ocr_calls"] for p in result["pageProcessing"]] == [{"onnx_detection": 1}] * 2
