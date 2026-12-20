from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pymupdf
import pytest

from s3dyeh import __version__, recovery


def test_missing_unicode_uses_ocr_without_scan_rereading() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((45, 45), "ABC")
        font = page.get_fonts()[0][0]
        cmap = doc.get_new_xref()
        doc.update_object(cmap, "<<>>")
        doc.update_stream(
            cmap,
            b"begincmap 1 begincodespacerange <00> <ff> endcodespacerange "
            b"3 beginbfchar <41> <0637> <42> <fffd> <43> <0628> endbfchar endcmap",
        )
        doc.xref_set_key(font, "ToUnicode", f"{cmap} 0 R")
        with pymupdf.open(stream=doc.tobytes(), filetype="pdf") as saved:
            assert recovery._page_mode(saved[0]) == ("ocr", False)
        assert recovery._page_mode(doc.new_page()) == ("ocr", True)


def test_scan_language_follows_observed_script_without_assuming_every_page_is_bilingual() -> None:
    arabic = [{"textContent": "البيانات الإحصائية التاريخية لسلطنة عمان حسب النشاط الاقتصادي"}]
    english = [{"textContent": "Population and annual economic indicators of the Sultanate"}]
    assert recovery._scan_language(arabic) == "ara"
    assert recovery._scan_language(english) == "eng"
    assert recovery._scan_language(arabic + english) == "ara+eng"


def test_bundled_engine_preserves_noncontiguous_page_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_runtime_config: Callable[..., Path]
) -> None:
    pdf_runtime_config(local={"modelDirectory": str(tmp_path), "modelRevision": "test"})
    source = tmp_path / "input.bin"
    with pymupdf.open() as doc:
        for number in range(1, 5):
            doc.new_page().insert_text((45, 45), f"Regional statistics for district number {number}")
        source.write_bytes(doc.tobytes())
    items, versions = recovery._analyze(source, {2: "txt", 4: "txt"})
    assert versions["s3dyeh"] == __version__
    assert {item["page_idx"] for item in items} == {1, 3}
    for index in (1, 3):
        assert any(item["page_idx"] == index and f"number {index + 1}" in item.get("text", "") for item in items)


def test_local_keeps_original_page_and_rereads_its_scan_regions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_runtime_config: Callable[..., Path]
) -> None:
    path = tmp_path / "scanned.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page(width=100, height=100)
        pdf.new_page(width=100, height=100)
        pdf.save(path)

    def analyze(_path: Path, modes: dict[int, str]) -> tuple[list[dict[str, object]], dict[str, str]]:
        assert modes == {2: "ocr"}
        return [
            {
                "page_idx": 1,
                "type": "table",
                "table_body": "<table><tr><td>Original OCR read 17 days.</td></tr></table>",
                "bbox": [100, 300, 700, 400],
            },
            {
                "page_idx": 1,
                "type": "text",
                "text": "An unmatched heading",
                "bbox": [100, 100, 700, 150],
            },
        ], {"local": "test"}

    for language in ("ara", "eng"):
        (tmp_path / f"{language}.traineddata").touch()
    pdf_runtime_config(ocr={"tessdataDirectory": str(tmp_path), "revision": "test-ocr"})
    monkeypatch.setattr(recovery, "_analyze", analyze)
    monkeypatch.setattr(
        recovery,
        "_tesseract_lines",
        lambda *_: [("مدة حفظ سجلات المختبر 137 يوما.", pymupdf.Rect(11, 31, 69, 38))],
    )

    result = recovery.extract_local(path, [2])

    assert result["coverage"] == {"totalPages": 2, "pages": [{"page": 2, "status": "needs_ocr"}]}
    assert result["needsVlmPages"] == [2]
    assert result["parserVersions"]["tesseract-ara-eng"] == "test-ocr"
    assert len(result["units"]) == 1
    unit = result["units"][0]
    assert unit["locator"] == "page:2:local:0"
    assert unit["locatorKind"] == "page_bbox"
    assert unit["locatorJson"] == {"page": 2, "bbox": [10.0, 30.0, 70.0, 40.0]}
    assert unit["extractionMethod"] == "s3dyeh-ocr-tesseract"
    assert unit["textContent"] == "مدة حفظ سجلات المختبر 137 يوما."


def test_local_does_not_cite_a_line_inside_two_regions() -> None:
    regions = [
        {"locatorJson": {"bbox": [10, 10, 80, 30]}},
        {"locatorJson": {"bbox": [12, 10, 75, 30]}},
    ]
    lines = [("مدة حفظ السجلات ١٣٧ يوما.", pymupdf.Rect(16, 14, 70, 25))]

    assert recovery._verify_scan_regions(regions, lines) == []


@pytest.mark.parametrize(
    ("first_days", "second_days", "fragment_y", "repaired"),
    [
        (186, 186, 32, True),
        (186, 126, 32, False),
        (126, 126, 32, False),
        (186, 186, 46, False),
    ],
)
def test_local_repairs_split_arabic_numeric_line_without_changing_its_citation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pdf_runtime_config: Callable[..., Path],
    first_days: int,
    second_days: int,
    fragment_y: int,
    repaired: bool,
) -> None:
    path = tmp_path / "scanned.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page(width=100, height=100)
        pdf.new_page(width=100, height=100)
        pdf.save(path)

    for language in ("ara", "eng"):
        (tmp_path / f"{language}.traineddata").touch()
    pdf_runtime_config(ocr={"tessdataDirectory": str(tmp_path), "revision": "test-ocr"})
    monkeypatch.setattr(
        recovery,
        "_analyze",
        lambda *_: (
            [{"page_idx": 1, "type": "text", "text": "Source line", "bbox": [100, 300, 900, 600]}],
            {"local": "test"},
        ),
    )
    monkeypatch.setattr(
        recovery,
        "_tesseract_lines",
        lambda *_: [
            ("مدة حفظ سجلات المختبر 186", pymupdf.Rect(27, 32, 86, 41)),
            ("Ls", pymupdf.Rect(13, fragment_y, 24, fragment_y + 9)),
        ],
    )
    corrected = "مدة حفظ سجلات المختبر 186 يوما."
    reads = iter(f"مدة حفظ سجلات المختبر {days} يوما." for days in (first_days, second_days))
    monkeypatch.setattr(recovery, "_read_scan_crop", lambda *_: next(reads))

    result = recovery.extract_local(path, [2])

    (unit,) = result["units"]
    assert unit["locator"] == "page:2:local:0"
    assert unit["locatorJson"] == {"page": 2, "bbox": [10.0, 30.0, 90.0, 60.0]}
    assert unit["textContent"] == (corrected if repaired else "مدة حفظ سجلات المختبر 186\nLs")
