from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from subprocess import TimeoutExpired
from typing import Never

import pymupdf
import pytest

from s3dyeh import extract
from s3dyeh.ligatures import _order_arabic_words


def test_stalled_native_ocr_is_bounded_and_leaves_page_unresolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_runtime_config: Callable[..., Path]
) -> None:
    import subprocess

    source = tmp_path / "scan.pdf"
    with pymupdf.open() as raster, pymupdf.open() as document:
        image = raster.new_page(width=100, height=100)
        image.insert_text((10, 40), "Scanned evidence")
        page = document.new_page(width=100, height=100)
        page.insert_image(page.rect, pixmap=image.get_pixmap())
        document.save(source)
    pdf_runtime_config(ocr={"tessdataDirectory": str(tmp_path), "revision": "test"})
    calls = []

    def timeout(command: list[str], **kwargs: object) -> Never:
        calls.append(command)
        assert 0 < kwargs["timeout"] <= 30
        raise TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)
    monkeypatch.setattr(pymupdf.Page, "get_textpage_ocr", lambda *_a, **_k: pytest.fail("OCR ran in the caller"))
    result = extract.extract_pdf(source)
    assert len(calls) == 1
    assert result["needsVlmPages"] == [1]
    assert "ocr_timeout" in result["pageProcessing"][0]["issues"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("شهر حسب الجديدة التراخيص 2023", "التراخيص الجديدة حسب شهر 2023"),
        ("والولايات المحافظات", "المحافظات والولايات"),
        ("يناير 12 فبراير 20", "يناير 12 فبراير 20"),
        ("يُوم ١٢٫٥ شهر ٢٠", "يُوم ١٢٫٥ شهر ٢٠"),
        ("شهر حسب ISO 9001 سنة حسب", "حسب شهر ISO 9001 حسب سنة"),
        ("فبراير 2025-01-12 يناير", "فبراير 2025-01-12 يناير"),
    ],
)
def test_arabic_words_follow_geometry_between_fixed_anchors(text: str, expected: str) -> None:
    chars = [{"bbox": (x, 0, x + 1, 8), "synthetic": False} for x in range(len(text))]
    assert _order_arabic_words(text, chars) == expected
    assert _order_arabic_words(text, chars[::-1]) == text
    assert _order_arabic_words(text, [chars[0]] * len(text)) == text


def test_arabic_range_preserves_empty_pages(tmp_path: Path) -> None:
    path = tmp_path / "range.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((30, 30), "Outside the range")
        doc.new_page()
        page = doc.new_page()
        page.insert_htmlbox(pymupdf.Rect(35, 45, 460, 110), '<p dir="rtl" lang="ar">مدة حفظ</p>')
        page = doc.new_page()
        # This renderer omits the mappings for several connected letters.
        page.insert_htmlbox(pymupdf.Rect(35, 45, 460, 110), '<p dir="rtl" lang="ar">المحافظات والولايات</p>')
        doc.save(path)
    result = extract.extract_pdf(path, start_page=2, max_pages=2)
    assert result["needsVlmPages"] == [2]
    assert [u["textContent"] for u in result["units"]] == ["مدة حفظ"]
    unresolved = extract.extract_pdf(path, start_page=4)
    assert unresolved["needsVlmPages"] == [4]
    assert not unresolved["units"]


def test_pdf_evidence_normalizes_arabic_glyph_forms_without_reordering_numbers() -> None:
    unit = extract._unit(
        "mixed",
        "page:1",
        "ﻻ ١٢٨ ABC-128",
        extraction_method="pymupdf",
        page=1,
    )
    assert unit["textContent"] == "لا ١٢٨ ABC-128"


def test_pdf_table_restores_arabic_cells_without_reversing_table_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    import pdfplumber

    path = tmp_path / "arabic-contents.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.save(path)

    visual_words = [
        [["ك", "\u0627", "سم", "لأ", "\u0627"], list("تارشؤم")],
        [list("2024"), list("ISO"), list("9001"), list(")نطلاب("), [*"جاتن", "لإ", "\u0627"]],
    ]
    glyphs = []
    for index, words in enumerate(visual_words):
        y = 14 + 20 * index
        x = 66
        for word in words:
            for text in word:
                glyphs.append(
                    {
                        "text": text,
                        "x0": x,
                        "x1": x + 4,
                        "top": y,
                        "bottom": y + 9,
                        "doctop": y,
                        "size": 10,
                        "upright": True,
                    }
                )
                x += 4
            x += 3
    raw_cells = [
        ["131", "كاسملأا تارشؤم", "6 - 1"],
        ["133", "2024 ISO 9001 )نطلاب( جاتنلإا", "6 - 2"],
    ]
    geometry = [(10, 10, 280, 30), (10, 30, 280, 50)]
    table = SimpleNamespace(
        bbox=(10, 10, 280, 50),
        page=SimpleNamespace(chars=glyphs),
        rows=[
            SimpleNamespace(
                bbox=box,
                cells=[
                    (10, box[1], 60, box[3]),
                    (60, box[1], 220, box[3]),
                    (220, box[1], 280, box[3]),
                ],
            )
            for box in geometry
        ],
        extract=lambda: raw_cells,
    )
    monkeypatch.setattr(pdfplumber.page.Page, "find_tables", lambda _page: [table])

    unit = extract.extract_pdf(path)["units"][0]

    assert unit["locator"] == "page:1:table:0"
    assert unit["locatorJson"]["bbox"] == [10, 10, 280, 50]
    assert unit["locatorJson"]["headerRowCount"] == 1
    assert unit["locatorJson"]["cells"] == [
        ["131", "مؤشرات الأسماك", "6 - 1"],
        ["133", "الإنتاج (بالطن) 2024 ISO 9001", "6 - 2"],
    ]
    assert unit["textContent"].splitlines() == [
        "131 | مؤشرات الأسماك | 6 - 1",
        "133 | الإنتاج (بالطن) 2024 ISO 9001 | 6 - 2",
    ]


def test_pdf_keeps_readable_lines_and_requests_ocr_for_broken_font_maps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "broken-font-map.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.save(path)

    get_textpage = pymupdf.Page.get_textpage

    def strict_textpage(page: pymupdf.Page, *, flags: int) -> pymupdf.TextPage:
        assert not flags & pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE
        return get_textpage(page, flags=flags)

    def broken_font_text(
        _page: pymupdf.Page, _format: str, *, sort: bool, textpage: pymupdf.TextPage
    ) -> list[tuple[int, int, int, int, str, int, int]]:
        assert sort
        assert textpage is not None
        return [
            (10, 10, 200, 60, "Published\t2025\n\u0627\x13حص\u0627ئي\nIssue 53", 0, 0),
            (10, 80, 200, 90, "lost \ufffd character", 1, 0),
            (10, 100, 200, 120, "\x03Transport\x91", 2, 0),
        ]

    monkeypatch.setattr(pymupdf.Page, "get_text", broken_font_text)
    monkeypatch.setattr(pymupdf.Page, "get_textpage", strict_textpage)

    result = extract.extract_pdf(path)

    assert result["needsVlmPages"] == [1]
    assert result["coverage"]["pages"] == [{"page": 1, "status": "needs_ocr"}]
    assert [(unit["locator"], unit["textContent"]) for unit in result["units"]] == [
        ("page:1:block:0", "Published\t2025\n\nIssue 53"),
    ]


@pytest.mark.parametrize("profile", ["standard", "layout"])
def test_pdf_reports_unmapped_cid_without_dropping_valid_native_text(tmp_path: Path, profile: str) -> None:
    path = tmp_path / "unmapped-glyph.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        # The pinned HTML renderer embeds an unmapped connected lam in the first heading.
        page.insert_htmlbox(pymupdf.Rect(60, 60, 525, 92), '<p dir="rtl" lang="ar">طلب دعم</p>')
        page.insert_htmlbox(pymupdf.Rect(60, 108, 525, 140), '<p dir="rtl" lang="ar">مدة حفظ</p>')
        page.insert_htmlbox(pymupdf.Rect(60, 156, 525, 188), '<p lang="en">Phonetic click ǁ</p>')
        document.save(path)

    result = extract.extract_pdf(path, profile=profile)

    assert result["needsVlmPages"] == [1]
    assert result["coverage"]["pages"] == [{"page": 1, "status": "needs_ocr"}]
    assert [(unit["locator"], unit["textContent"]) for unit in result["units"]] == [
        ("page:1:block:1", "مدة حفظ"),
        ("page:1:block:2", "Phonetic click ǁ"),
    ]


def test_pdf_withholds_tables_with_undecodable_cells(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import pdfplumber

    path = tmp_path / "broken-table.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((50, 50), "Publication metadata")
        document.save(path)

    def broken_table(_page: pdfplumber.page.Page) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                bbox=(50, 70, 350, 115),
                rows=[SimpleNamespace(bbox=(50, 70, 350, 90), cells=[])],
                extract=lambda: [["Year", "Population"], ["2025", "1\x035"]],
            )
        ]

    monkeypatch.setattr(pdfplumber.page.Page, "find_tables", broken_table)

    result = extract.extract_pdf(path)

    assert result["needsVlmPages"] == [1]
    assert [unit["textContent"] for unit in result["units"]] == ["Publication metadata"]


@pytest.mark.parametrize("bad_number", [False, True])
def test_pdf_recovers_detached_annual_headers_and_collapsed_values(tmp_path: Path, bad_number: bool) -> None:
    from itertools import pairwise

    path = tmp_path / "annual-indicators.pdf"
    rows = [
        ["Inbound visitors (000)", "3,897", "3,992", "2,982", "652", "Total visitors"],
        ["Tourism GDP share (%)", "2.7", "2.5", "2.0", "1.6", "GDP share"],
        ["Average stay (days)", "0", "4.1", "-", "...", "Duration"],
    ]
    header = ["Item", "2024", "2023", "2022", "2021", "Definition"]
    x = [40, 192, 242, 292, 342, 392, 535]

    with pymupdf.open() as document:
        page = document.new_page(width=570, height=350)
        page.insert_text((43, 78), "Tourism indicators")
        for left, right in pairwise(x):
            page.draw_rect((left, 90, right, 107), width=0.5)
        # The printed report places a note between the header and data grids.
        page.insert_text((43, 118), "2024 figures provisional", fontsize=8)
        for left, right in pairwise([40, 192, 392, 535]):
            for row in range(len(rows)):
                top = 125 + row * 20
                page.draw_rect((left, top, right, top + 20), width=0.5)
        for column, title in enumerate(header):
            center = (x[column] + x[column + 1]) / 2
            width = pymupdf.get_text_length(title, fontsize=9)
            page.insert_text((center - width / 2, 101), title, fontsize=9)
        for index, row in enumerate(rows):
            for column, value in enumerate(row):
                text = "unclear" if bad_number and index == 1 and column == 2 else value
                center = (x[column] + x[column + 1]) / 2
                width = pymupdf.get_text_length(text, fontsize=9)
                page.insert_text((center - width / 2, 139 + index * 20), text, fontsize=9)
        document.save(path)

    result = extract.extract_pdf(path)
    tables = [unit for unit in result["units"] if "cells" in unit["locatorJson"]]
    assert any("2024 figures provisional" in unit["textContent"] for unit in result["units"])
    if bad_number:
        assert len(tables) == 2
        assert all(unit["extractionMethod"] == "pdfplumber" for unit in tables)
        return
    assert len(tables) == 1
    table = tables[0]
    assert table["locator"] == "page:1:table:0"
    assert table["locatorJson"]["headerRowCount"] == 1
    assert table["locatorJson"]["cells"] == [header, *rows]
    assert table["textContent"] == "\n".join(" | ".join(row) for row in [header, *rows])


@pytest.mark.parametrize("inconsistent_years", [False, True])
def test_pdf_recovers_grouped_year_measures_and_detached_row_labels(inconsistent_years: bool) -> None:
    from s3dyeh.tables import PdfGrid, repair_statistical_grids

    with pymupdf.open() as document:
        page = document.new_page(width=620, height=300)
        # The first visual group is density and the second is population. The raw
        # table detector has merged all numeric columns and detached the far label.
        for x, text in [
            (60, "Governorate"),
            (175, "Area"),
            (235, "Density"),
            (405, "Population"),
            (550, "Region"),
        ]:
            page.insert_text((x, 113), text, fontsize=9)
        years = ["2024", "2023", "2022", "2024", "2023", "2021" if inconsistent_years else "2022"]
        for x, text in zip([215, 270, 325, 375, 430, 485], years, strict=True):
            page.insert_text((x, 133), text, fontsize=9)
        for y, rows in [
            (
                158,
                [
                    "Muscat",
                    "4,000",
                    "374.6",
                    "363.9",
                    "350.4",
                    "1,498,521",
                    "1,455,680",
                    "1,401,456",
                    "Capital",
                ],
            ),
            (
                178,
                ["Dhofar", "99,062", "5.3", "5.3", "4.9", "529,574", "521,266", "486,369", "South"],
            ),
            (
                198,
                [
                    "Total",
                    "309,980",
                    "17.0",
                    "16.7",
                    "15.9",
                    "5,268,072",
                    "5,165,602",
                    "4,933,850",
                    "All",
                ],
            ),
        ]:
            for x, text in zip([60, 163, 215, 270, 325, 375, 430, 485, 550], rows, strict=True):
                page.insert_text((x, y), text, fontsize=9)
        main = PdfGrid(
            (40, 100, 540, 204),
            (100, 120, 144, 164, 184),
            [
                ["Governorate", "Area", "Density", "Population"],
                years,
                ["Muscat", "4,000 374.6 363.9 350.4 1,498,521 1,455,680 1,401,456"],
                ["Dhofar"],
                ["Total"],
            ],
            ((40, 100, 160, 144), (160, 100, 200, 144), (200, 100, 360, 120), (360, 100, 540, 120)),
        )
        side = PdfGrid((544, 144, 590, 204), (144, 164, 184), [["Capital"], ["South"], ["All"]])
        repairs = repair_statistical_grids(page, (0, 0), [main, side])

    if inconsistent_years:
        assert repairs == []
        return
    assert len(repairs) == 1
    result = repairs[0]
    assert result.grid_indices == (0, 1)
    assert result.header_rows == 2
    assert result.cells[0] == [
        "Governorate",
        "Area",
        *(["Density"] * 3),
        *(["Population"] * 3),
        "Region",
    ]
    assert result.cells[1] == ["", "", *years, ""]
    assert result.cells[-1] == [
        "Total",
        "309,980",
        "17.0",
        "16.7",
        "15.9",
        "5,268,072",
        "5,165,602",
        "4,933,850",
        "All",
    ]


def test_pdf_recovers_grouped_demographic_counts_with_right_hand_age_labels() -> None:
    from s3dyeh.tables import PdfGrid, repair_statistical_grids

    with pymupdf.open() as document:
        page = document.new_page(width=570, height=300)
        for x, text in [(58, "Grand Total"), (253, "Omani"), (449, "Age Group")]:
            page.insert_text((x, 111), text, fontsize=9)
        for x, text in zip([65, 126, 187, 254, 316, 379], ["Total", "Female", "Male"] * 2, strict=True):
            page.insert_text((x, 130), text, fontsize=9)
        rows = [
            ["563", "259", "304", "510", "232", "278", "<1"],
            ["4,572", "2,071", "2,501", "4,262", "1,943", "2,319", "65+"],
            ["9,201", "3,381", "5,820", "7,419", "3,031", "4,388", "Total"],
        ]
        for index, row in enumerate(rows):
            for x, value in zip([65, 126, 187, 254, 316, 379, 450], row, strict=True):
                page.insert_text((x, 161 + index * 20), value, fontsize=9)
        header = PdfGrid(
            (40, 100, 430, 136),
            (100, 117),
            [["Grand Total", "", "", "Omani", "", ""], ["Total", "Female", "Male"] * 2],
            ((40, 100, 228, 117), (228, 100, 430, 117)),
        )
        body = PdfGrid(
            (40, 147, 430, 207),
            (147, 167, 187),
            [[" ".join(row[:-1])] for row in rows],
        )
        age = PdfGrid((434, 147, 510, 207), (147, 167, 187), [[row[-1]] for row in rows])
        repairs = repair_statistical_grids(page, (0, 0), [header, body, age])

    assert len(repairs) == 1
    table = repairs[0]
    assert table.grid_indices == (0, 1, 2)
    assert table.header_rows == 2
    assert table.cells == [
        ["", *(["Grand Total"] * 3), *(["Omani"] * 3), "Age Group"],
        ["", *(["Total", "Female", "Male"] * 2), ""],
        *[["", *row] for row in rows],
    ]


@pytest.mark.parametrize("overlapping_years", [False, True])
def test_pdf_splits_merged_period_panels_and_preserves_shared_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overlapping_years: bool
) -> None:
    from types import SimpleNamespace

    import pdfplumber

    path = tmp_path / "climate-panels.pdf"
    left, right = 40, 500
    starts = list(range(40, 239, 18))
    rows = []
    cells = []
    first_years = ["2019", "2018", "2017"]
    second_years = first_years if overlapping_years else ["2024", "2023", "2022"]
    with pymupdf.open() as document:
        page = document.new_page(width=540, height=320)
        for panel, years in enumerate((first_years, second_years)):
            first = panel * 5
            caption = starts[first]
            heading = starts[first + 1]
            max_row, min_row, rain = starts[first + 2 : first + 5]
            end = starts[first + 5]
            geometry = [
                [(left, caption, right, heading)],
                [(left, heading, right, max_row)],
                [(left, max_row, 140, rain), (140, max_row, right, min_row)],
                [None, (140, min_row, right, rain)],
                [(left, rain, right, end)],
            ]
            rows.extend(
                SimpleNamespace(bbox=(left, y, right, y + 18), cells=parts)
                for y, parts in zip(starts[first : first + 5], geometry, strict=True)
            )
            cells.extend(
                [
                    ["Climate Indicators"],
                    ["Item", *years, "Measure"],
                    ["Mean atmospheric pressure (hPa)", "Max.", "1,024.0 1,026.0 1,025.5"],
                    ["", "Min.", "990.0 993.0 992.0"],
                    ["Rainfall (mm)", "94.3 80.8 74.7" if panel == 0 else "80.4 15.4 30.6"],
                ]
            )
            page.insert_text((225, caption + 12), "Climate Indicators", fontsize=9)
            page.insert_text((50, heading + 12), "Item", fontsize=9)
            page.insert_text((420, heading + 12), "Measure", fontsize=9)
            for x, year in zip([220, 280, 340], years, strict=True):
                page.insert_text((x, heading + 12), year, fontsize=9)
            for top, label, values in [
                (max_row, "Max.", ["1,024.0", "1,026.0", "1,025.5"]),
                (min_row, "Min.", ["990.0", "993.0", "992.0"]),
                (
                    rain,
                    "Rainfall (mm)",
                    ["94.3", "80.8", "74.7"] if panel == 0 else ["80.4", "15.4", "30.6"],
                ),
            ]:
                page.insert_text((150, top + 12), label, fontsize=9)
                for x, value in zip([220, 280, 340], values, strict=True):
                    page.insert_text((x, top + 12), value, fontsize=9)
            page.insert_text((50, max_row + 12), "Mean atmospheric", fontsize=9)
            page.insert_text((50, min_row + 12), "pressure (hPa)", fontsize=9)
        note = "Note: Airport station for 2022 to 2024 only."
        note_top = starts[-1]
        page.insert_text((50, note_top + 12), note, fontsize=9)
        rows.append(
            SimpleNamespace(
                bbox=(left, note_top, right, note_top + 18),
                cells=[(left, note_top, right, note_top + 18)],
            )
        )
        cells.append([note])
        document.save(path)

    joined = SimpleNamespace(bbox=(left, starts[0], right, note_top + 18), rows=rows, extract=lambda: cells)
    other_bounds = (left, 264, right, 282)
    other = SimpleNamespace(
        bbox=other_bounds,
        rows=[SimpleNamespace(bbox=other_bounds, cells=[other_bounds])],
        extract=lambda: [["An unrelated table"]],
    )
    monkeypatch.setattr(pdfplumber.page.Page, "find_tables", lambda _: [joined, other])
    result = extract.extract_pdf(path)
    tables = {unit["locator"]: unit for unit in result["units"] if "cells" in unit["locatorJson"]}
    if overlapping_years:
        assert set(tables) == {"page:1:table:0", "page:1:table:1"}
        assert tables["page:1:table:0"]["extractionMethod"] == "pdfplumber"
        return

    assert set(tables) == {"page:1:table:0", "page:1:table:1", "page:1:table:2"}
    older = tables["page:1:table:0"]
    newer = tables["page:1:table:2"]
    assert older["locatorJson"]["cells"][1][1:-1] == first_years
    assert newer["locatorJson"]["cells"][1][1:-1] == second_years
    assert newer["locatorJson"]["cells"][3][:2] == ["Mean atmospheric pressure (hPa) Min.", "990.0"]
    assert newer["locatorJson"]["cells"][-1][1:-1] == ["80.4", "15.4", "30.6"]
    assert newer["locatorJson"]["bbox"][3] == note_top
    assert any(unit["textContent"] == note and "cells" not in unit["locatorJson"] for unit in result["units"])


def test_pdf_native_parser_failure_is_explicit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "native-error.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((50, 50), "Policy evidence")
        document.save(path)

    def broken_text(*_args: object, **_kwargs: object) -> Never:
        raise RuntimeError("parser failure")

    monkeypatch.setattr(pymupdf.Page, "get_text", broken_text)
    with pytest.raises(RuntimeError, match="pdfNativeExtractionFailed"):
        extract.extract_pdf(path)


@pytest.mark.parametrize("recovers_image_text", [False, True])
def test_hybrid_pdf_ocr_adds_only_new_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_runtime_config: Callable[..., Path], recovers_image_text: bool
) -> None:
    source = tmp_path / "hybrid.pdf"
    with pymupdf.open() as raster, pymupdf.open() as document:
        image = raster.new_page(width=100, height=80)
        image.insert_text((10, 20), "Image text")
        page = document.new_page(width=100, height=100)
        page.insert_image(pymupdf.Rect(0, 0, 100, 80), pixmap=image.get_pixmap())
        page.insert_text((10, 96), "Page 1")
        document.save(source)

    resolutions = []

    def ocr_blocks(
        _page: pymupdf.Page, number: int, _tessdata: str, *, native_bounds: list[list[float]], dpi: int
    ) -> list[dict[str, object]]:
        assert len(native_bounds) == 1
        resolutions.append(dpi)
        return [
            extract._unit(
                f"ocr-{index}",
                f"page:{number}:ocr:{index}",
                text,
                extraction_method="tesseract",
                page=number,
                bounds=bounds,
            )
            for index, (text, bounds) in enumerate(
                [("Page   1", [9, 83, 42, 98]), ("Image text", [9, 9, 63, 24])]
                if recovers_image_text
                else [("Page   1", [9, 83, 42, 98])]
            )
        ]

    pdf_runtime_config(ocr={"tessdataDirectory": str(tmp_path), "revision": "synthetic-test-revision"})
    monkeypatch.setattr(extract, "_ocr_blocks", ocr_blocks)

    result = extract.extract_pdf(source)

    if recovers_image_text:
        assert resolutions == [200]
        assert result["needsVlmPages"] == []
        assert result["coverage"]["pages"] == [{"page": 1, "status": "ocr_extracted"}]
        assert [unit["textContent"] for unit in result["units"]] == ["Image text", "Page 1"]
    else:
        assert resolutions == [200, 280]
        assert result["needsVlmPages"] == [1]
        assert result["coverage"]["pages"] == [{"page": 1, "status": "needs_ocr"}]
        assert [unit["textContent"] for unit in result["units"]] == ["Page 1"]


@pytest.mark.parametrize(("case", "rotation"), [("scan", 0), ("hybrid", 0), ("hybrid", 90), ("pending-redaction", 0)])
def test_pdf_ocr_preserves_visible_raster_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, rotation: int
) -> None:
    has_heading = case != "scan"
    pending_redaction = case == "pending-redaction"
    uses_copy = has_heading and not pending_redaction
    source = tmp_path / "overlay.pdf"
    with pymupdf.open() as raster, pymupdf.open() as document:
        image = raster.new_page(width=100, height=100)
        image.insert_text((10, 40), "Scanned evidence")
        page = document.new_page(width=100, height=100)
        page.insert_image(page.rect, pixmap=image.get_pixmap())
        if has_heading:
            page.insert_text((15, 26), "Native heading")
        page.draw_line((15, 65), (75, 65))
        page.set_cropbox(pymupdf.Rect(5, 5, 95, 95))
        page.set_rotation(rotation)
        if pending_redaction:
            page.add_redact_annot(pymupdf.Rect(10, 40, 28, 55), fill=(1, 0, 0))
        document.save(source)

    calls = []

    def read_scan(
        scan: pymupdf.Page, tessdata: str, dpi: int, *, flags: int, mode: str
    ) -> list:
        calls.append((mode, dpi, tessdata))
        assert (scan is page) == (not uses_copy)
        assert not flags & pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE
        assert not flags & pymupdf.TEXT_USE_GID_FOR_UNKNOWN_UNICODE
        assert scan.get_text().strip() == ("Native heading" if pending_redaction else "")
        assert scan.cropbox == pymupdf.Rect(5, 5, 95, 95)
        assert scan.rotation == rotation
        assert len(scan.get_image_info()) == 1
        for actual, original in zip(scan.get_drawings(), drawings, strict=True):
            assert (actual["items"], actual["color"]) == (original["items"], original["color"])
        assert bool(list(scan.annots(types=[pymupdf.PDF_ANNOT_REDACT]))) == pending_redaction
        return []

    monkeypatch.setattr(extract, "read_page", read_scan)
    with pymupdf.open(source) as document:
        page = document[0]
        drawings = page.get_drawings()
        native_bounds = [list(block[:4]) for block in page.get_text("blocks") if block[6] == 0]
        assert extract._ocr_blocks(page, 1, "local-assets", native_bounds=native_bounds) == []
        assert page.get_text().strip() == ("Native heading" if has_heading else "")
    assert calls == [("blocks", 200, "local-assets")]


def test_pdf_renderer_retries_at_lower_resolution_to_fit_the_png_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "input.bin"
    with pymupdf.open() as document:
        page = document.new_page(width=600, height=800)
        page.insert_text((72, 72), "PDF fixture")
        reduced = page.get_pixmap(matrix=pymupdf.Matrix(0.75, 0.75)).tobytes("png")
        original = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).tobytes("png")
        document.save(source)
    assert len(reduced) < len(original)
    monkeypatch.setattr(extract, "MAX_RENDERED_PAGE_BYTES", len(reduced))

    result = extract.render_pdf_pages(source, [1], tmp_path)

    assert result == {"ok": True, "pages": [{"page": 1, "path": str(tmp_path / "page-1.png")}]}
    assert (tmp_path / "page-1.png").read_bytes() == reduced
