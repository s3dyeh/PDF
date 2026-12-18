from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from subprocess import TimeoutExpired
from typing import Never

import pymupdf
import pytest

from realsoft_pdf import parse, pipeline
from realsoft_pdf.extract import _unit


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
            extraction_method="realsoft-ocr-tesseract",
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
            "parserVersions": {"realsoft-pdf": "1.0.0"},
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
    assert result["parserVersions"] == {"pdf-extraction-pipeline": "builtin-v1", "realsoft-pdf": "1.0.0"}


def test_local_worker_timeout_preserves_native_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pdf_runtime_config: Callable[..., Path]
) -> None:
    path = tmp_path / "source.pdf"
    pdf_runtime_config(local={"modelDirectory": str(tmp_path), "modelRevision": "pinned"})
    native = {"ok": True, "needsVlmPages": [3, 5], "pageProcessing": [{"page": n, "route": "scan"} for n in (3, 5)]}
    monkeypatch.setattr(pipeline, "extract_pdf", lambda *_args, **_kwargs: native)

    def timeout(arguments: list[str], **options: object) -> Never:
        assert arguments[1:4] == ["-m", "realsoft_pdf.recovery", str(path)]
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

    def recover(_path, pages, *, deadline):
        attempts.append(pages)
        if len(pages) > 1:
            return {"ok": False, "error": "timeout"}
        number = pages[0]
        return {"ok": True, "units": [_unit(f"ocr-{number}", f"page:{number}:ocr", f"Text {number}",
                                           extraction_method="realsoft-ocr", page=number, bounds=[10, 10, 50, 20])],
                "coverage": {"totalPages": 2, "pages": [{"page": number, "status": "ocr_extracted"}]},
                "parserVersions": {}, "pageProcessing": [{"page": number, "ocr_calls": {"onnx_detection": 1},
                                                          "line_retries": 0, "issues": []}]}

    monkeypatch.setattr(pipeline, "_recover_local_pages", recover)
    result = pipeline.extract_with_recovery(tmp_path / "source.pdf", retry_failed=True)
    assert attempts == [[1, 2], [1], [2]]
    assert result["needsVlmPages"] == []
    assert [p["recovery"] for p in result["pageProcessing"]] == ["completed", "completed"]
    assert [p["ocr_calls"] for p in result["pageProcessing"]] == [{"onnx_detection": 1}] * 2
