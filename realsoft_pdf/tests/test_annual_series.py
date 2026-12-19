"""Generated PDFs for annual tables without strokes or fixed publisher geometry."""

from dataclasses import replace
from pathlib import Path

import pymupdf
import pytest
from fontTools.ttLib import TTFont

from realsoft_pdf import Page, ParseResult, Table
from realsoft_pdf import annual_series as series


def _sample(native: pymupdf.Page, duplicate: bool = False) -> Page:
    def put(x: float, y: float, text: str, *, bold: bool = False) -> None:
        font = "hebo" if bold else "helv"
        native.insert_text(
            (x - pymupdf.get_text_length(text, fontname=font, fontsize=9), y), text, fontname=font, fontsize=9
        )

    for j, date in enumerate(["2018", "2020", "2024"]):
        put(220 + j * 80, 30, date, bold=True)
        put(220 + j * 80, 45, "Actual" if j < 2 else "Estimate")
    for i, (name, nums) in enumerate(
        [
            ("North", []),
            ("Rate", ["10", "na", "(1.5)"]),
            ("Net", ["7", "6", "7"]),
            ("South", []),
            ("Rate", ["20", "20", "20"]),
            ("Net", ["8", "7", "6"]),
        ]
    ):
        y = 65 + i * 18
        native.insert_text((32 if not nums else 60, y), name, fontname="helv" if nums else "hebo", fontsize=9)
        for j, v in enumerate(nums):
            put(220 + j * 80, y, v)
    if duplicate:
        put(220, 83, "55")
    t = Table(1, "old", (10, 12, 405, 200), "collapsed", [["packed"]], 1, [], "old.csv", requires_review=True)
    return Page(
        0,
        "collapsed",
        "extracted",
        [t],
        processing={"route": "table", "table_completeness": {"old": {"status": "collapsed_columns"}}},
    )


def test_unruled_year_series_round_trip() -> None:
    with pymupdf.open() as d:
        p = d.new_page(width=440, height=250)
        old = _sample(p)
        new = series.recover_series(p, old)
        (t,) = new.tables
        assert t.column_header_paths[-1] == ["2024", "Estimate"]
        assert t.cells[2] == ["Rate", "10", "na", "-1.5"]
        assert len(t.value_boxes) == 11
        doc = ParseResult([new], 1, "basic", "auto")
        result = ParseResult.from_zip(doc.render("zip")).pre_ingest().to_dict()
        facts = [f for f in result["table_facts"] if "numeric_value" in f]
        assert len(facts) == 11
        assert [f["section_labels"][0]["value"] for f in facts if f["column"] == 3] == [
            "North",
            "North",
            "South",
            "South",
        ]
        assert all(f.get("value_bbox") for f in facts)


def test_no_overwrite_and_no_conflicting_assignment() -> None:
    with pymupdf.open() as d:
        p = d.new_page(width=440, height=250)
        old = _sample(p)
        assert series.recover_series(p, old, frozenset({"old"})) is old
        clean = replace(old, processing={"route": "table"})
        assert series.recover_series(p, clean) is clean
        forced = replace(old, processing={**old.processing, "route": "forced_ocr"})
        assert series.recover_series(p, forced) is forced
        damaged = replace(old, blocks=[], processing={"route": "damaged_text"}, status="needs_ocr")
        assert len(series.recover_series(p, damaged).tables) == 1
        p = d.new_page(width=440, height=250)
        old = _sample(p, True)
        assert series.recover_series(p, old) is old


def test_number_boundaries_and_shape_identity() -> None:
    assert series._number("(12,340.6)") == "-12,340.6"
    for invalid in ("1 23", "1.2.3", "--", "(na)", "1,23", "(12"):
        assert series._number(invalid) is None
    path = Path(series.__file__).parent / "Amiri-Regular.ttf"
    if not path.exists():
        pytest.skip("Bundled TrueType font unavailable")
    with TTFont(path) as font:
        cmap = font.getBestCmap()
        shapes = [series._outline(font, cmap[ord(n)]) for n in "0123456789"]
        assert None not in shapes and len(set(shapes)) == 10
