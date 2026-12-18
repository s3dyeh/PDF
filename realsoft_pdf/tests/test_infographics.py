from pathlib import Path

import pymupdf

from realsoft_pdf import parse
from realsoft_pdf.infographics import printed_comparisons
from realsoft_pdf.tables import PdfGrid, _nested_statistical_header, _PositionedWord, restore_native_numbers


def test_native_words_restore_omitted_digits_without_changing_conflicts() -> None:
    boxes = tuple(tuple((x, y, x + 50, y + 20) for x in (0, 50, 100)) for y in (0, 20, 40))
    grid = PdfGrid((0, 0, 150, 60), (0, 20, 40), [
        ["Item", "2025", "2024"], ["A", "0,926.5", "29,020.9"], ["B", "5, 59.", "-75.9"],
    ], row_cells=boxes)
    words = [
        _PositionedWord(75, 27, "30,926.5", (55, 18, 90, 36)),
        _PositionedWord(125, 30, "29,020.9", (108, 24, 142, 35)),
        _PositionedWord(75, 50, "25,459.1", (55, 44, 90, 56)),
        _PositionedWord(125, 50, "175.9", (108, 44, 142, 56)),
    ]
    assert restore_native_numbers(grid, 1, words) == [
        ["Item", "2025", "2024"], ["A", "30,926.5", "29,020.9"], ["B", "25,459.1", "-75.9"],
    ]
    assert restore_native_numbers(grid, 1, [*words, _PositionedWord(80, 31, "37,926.5", (58, 26, 99, 36))]) is None


def test_nested_header_requires_all_printed_values_in_order() -> None:
    header_labels = ["Item", "2025", "2024", "2023", "Series"]
    boxes = tuple((x, 10, x + 40, 30) for x in range(0, 200, 40))
    header = PdfGrid((0, 10, 200, 30), (10,), [header_labels], row_cells=(boxes,))
    body = PdfGrid((0, 0, 200, 110), (0, 35, 55, 75, 95), [
        ["Investment total", "", ""], ["A", "10.5 6.2 4.0", "X"],
        ["B", "11.5 -1.2 2.0", "Y"], ["C", "5.0 2.0 0.0", "Z"], ["Source: official report", "", ""],
    ])
    words = [_PositionedWord(x, 20, year) for x, year in zip((60, 100, 140), header_labels[1:4], strict=True)]
    for y, row in zip((40, 60, 80), body.cells[1:4], strict=True):
        words.extend(_PositionedWord(x, y, value) for x, value in zip((60, 100, 140), row[1].split(), strict=True))
    recovered = _nested_statistical_header(0, [body, header], words)
    assert recovered is not None
    assert recovered.cells[2] == ["B", "11.5", "-1.2", "2.0", "Y"]
    assert recovered.coverage_bounds == ((0, 10, 200, 30), (0, 35, 200, 95))
    words[-1] = _PositionedWord(140, 80, "0.3")
    assert _nested_statistical_header(0, [body, header], words) is None


def _poster(path: Path, printed_change: str) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=400)
        teal, blue = (0, 0.6, 0.5), (0.2, 0.3, 0.7)
        for x, year, color in ((173, "2026", teal), (253, "2025", blue)):
            page.insert_text((x, 56), year, color=color)
            page.draw_rect((x - 12, 48, x - 4, 56), color=None, fill=color)
        page.insert_text((145, 88), "Hotel activity through September (2025-2026)")
        for top, title, values in ((110, "Guests", ("1,200", "1,000")), (200, "Guest nights", ("480", "400"))):
            for i, (amount, color) in enumerate(zip(values, (teal, blue), strict=True)):
                y = top + i * 21
                page.draw_rect((180 + i * 25, y, 310, y + 20), color=None, fill=color)
                page.insert_text((255, y + 15), amount, color=(1, 1, 1))
            page.insert_text((325, top + 25), printed_change)
            page.insert_text((386, top + 25), title)
        pdf.save(path)


def test_printed_bars_bind_year_category_and_exact_count(tmp_path: Path) -> None:
    path = tmp_path / "poster.pdf"
    _poster(path, "20.0%")
    result = parse(path, ocr_mode="txt", image_analysis=False)
    facts = result.pre_ingest(build_index=False, build_graph=False).table_facts
    guests = [fact for fact in facts if fact.get("numeric_value") == "1200"]
    assert len(guests) == 1
    assert guests[0]["year"] == 2026
    assert "Guests" in guests[0]["embedding_text"] and "through September" in guests[0]["embedding_text"]


def test_printed_bars_reject_a_conflicting_change(tmp_path: Path) -> None:
    path = tmp_path / "unreliable-poster.pdf"
    _poster(path, "99.0%")
    with pymupdf.open(path) as pdf:
        assert printed_comparisons(pdf[0]) == []


def test_neighboring_columns_do_not_interleave_their_comparisons() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=580,height=310)
        teal, blue = (0, 0.6, 0.5), (0.2, 0.3, 0.7)
        for x,year,color in ((250,"2026",teal),(315,"2025",blue)):
            page.insert_text((x, 55), year, color=color)
            page.draw_rect((x-12,47,x-4,55), color=None, fill=color)
        for x, title, values, rate in ((40,"Guests",("1,200","1,000"),"20.0%"),
                                       (305,"Nights",("150","200"),"25.0%")):
            for i, (value, color) in enumerate(zip(values, (teal, blue), strict=True)):
                y=128+i*21
                page.draw_rect((x,y,x+92,y+20),color=None,fill=color)
                page.insert_text((x+23,y+14),value,color=(1,1,1))
            page.insert_text((x+103,153),rate)
            page.insert_text((x+155,153),title)
        found={row.label:(row.years,row.values) for row in printed_comparisons(page)}
        assert found=={"Guests":(("2026","2025"),("1,200","1,000")),
                       "Nights":(("2026","2025"),("150","200"))}
