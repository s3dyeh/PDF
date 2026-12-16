from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import pytest

from realsoft_pdf import ParseResult, parse
from realsoft_pdf.arabic_copy import _cid_widths, _matching_map
from realsoft_pdf.charts import Plot, detect_plots


def test_internal_cmap_is_independent_of_host_fonts(monkeypatch: pytest.MonkeyPatch) -> None:
    font = pymupdf.Font(ordering=0)
    digit = font.has_glyph(ord("7"))
    assert digit > 0

    def reject(*args: object) -> None:
        pytest.fail("The engine searched for host fonts")

    monkeypatch.setattr(Path, "glob", reject)
    monkeypatch.setattr(Path, "read_bytes", reject)
    assert _matching_map(font.buffer, f"[{digit}[510]]") == [f"<{digit:04X}> <0037>"]
    assert _matching_map(b"broken", f"[{digit}[510]]") == []
    assert _cid_widths("[1[400 450]4 6 550]") == {1: 400, 2: 450, 4: 550, 5: 550, 6: 550}
    assert _cid_widths("[1 90000 50]") == {}


def _axes(page: pymupdf.Page) -> None:
    for v in range(0, 101, 20):
        page.insert_text((16, 225 - 2 * v), str(v), fontsize=10)
    for i in range(5):
        x = 85 + 68 * i
        page.insert_text((x - 11, 240), str(2019 + i), fontsize=10)


def test_grouped_bars_are_exported_with_separate_numeric_evidence(tmp_path: Path) -> None:
    source = tmp_path / "chart.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=450, height=300)
        _axes(page)
        for i in range(5):
            x = 85 + 68 * i
            left = 25 + i * 10
            page.draw_rect((x - 16, 221 - 2 * left, x, 221), fill=(0.2, 0.3, 0.7))
            page.draw_rect((x, 221 - 2 * (left + 10), x + 16, 221), fill=(0.1, 0.7, 0.1))
            page.insert_text((x - 13, 219 - 2 * left), str(left), fontsize=8)
        doc.new_page()
        doc.save(source)
    result = parse(source, ocr_mode="txt")
    (chart,) = result.charts
    assert chart.requires_review and chart.chart_data["kind"] == "bar"
    assert chart.visual_rows[-1] == ["2023", "65"]
    assert abs(float(chart.estimated_rows[-1][1]) - 75) < 1
    folder = tmp_path / "output"
    result.save(folder)
    assert len(list((folder / "charts").glob("*.csv"))) == 2
    assert "estimate" in next((folder / "charts").glob("*-estimates.csv")).read_text("utf-8-sig")
    loaded = ParseResult.load(folder)
    assert loaded.charts[0].visual_rows == chart.visual_rows
    assert loaded.charts[0].data == chart.data
    assert loaded.content_list()[-1] == []
    target = loaded.annotate_pdf(source, tmp_path / "layout.pdf")
    with pymupdf.open(target) as doc:
        p = doc[0]
        assert len(doc) == 2
        assert any(chart.locator in a.info["content"] for a in p.annots())
    with pytest.raises(FileExistsError):
        loaded.annotate_pdf(source, target)
    data = json.loads((folder / "blocks.json").read_text("utf8"))
    next(b for b in data if b["kind"] == "image")["path"] = "../private.png"
    (folder / "blocks.json").write_text(json.dumps(data), "utf8")
    with pytest.raises(ValueError, match="asset path"):
        ParseResult.load(folder)


@pytest.mark.parametrize("duplicate", [False, True])
def test_line_legend_uses_stroke_color_not_order(tmp_path: Path, duplicate: bool) -> None:
    source = tmp_path / "trade.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=450, height=310)
        _axes(page)
        colors = [(0.2, 0.63, 0.61), (0.2, 0.18, 0.46)]
        for j, color in enumerate(colors):
            page.draw_polyline([(85 + i * 68, 180 - 50 * j - i * 12) for i in range(5)], color=color)
        for x, j in [(94, 1), (235, 0)]:
            page.draw_line((x, 266), (x + 17, 266), color=colors[j])
            page.draw_circle((x + 8, 266), 2, color=colors[j], fill=colors[j])
            page.insert_text((x + 21, 269), ["Merchandise Imports", "Merchandise Exports"][j], fontsize=9)
        if duplicate:
            page.draw_line((102, 279), (119, 279), color=colors[0])
            page.insert_text((121, 282), "Other", fontsize=9)
        doc.save(source)
    result = parse(source, ocr_mode="txt")
    chart = result.charts[0]
    imports, exports = chart.chart_data["series"]
    assert exports["label"] == "Merchandise Exports"
    assert imports["points"][0][1] > exports["points"][0][1]
    if duplicate:
        assert "legend" not in imports
    else:
        assert imports["label"] == "Merchandise Imports"
        assert imports["legend"]["swatch_bbox"][0] == pytest.approx(235)
        assert "Merchandise Imports (تقديري / estimate)" in result.markdown()
        assert "خط 1" not in result.markdown()
    assert chart.requires_review and not chart.visual_rows
    assert all(not p.get("figure_id") for p in result.pre_ingest().retrieval_passages())


def test_stack_uses_segment_height_not_cumulative_value() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=450, height=300)
        _axes(page)
        for i in range(5):
            x = 85 + 68 * i
            page.draw_rect((x - 9, 161, x + 9, 221), fill=(0.4, 0.2, 0.5))
            page.draw_rect((x - 9, 121, x + 9, 161), fill=(0.2, 0.6, 0.2))
        (chart,) = detect_plots(page)
        chart.reconcile([])
        assert sorted(round(s["estimates"][0]) for s in chart.series) == [20, 30]
        assert not chart.exact


def test_signed_line_with_visible_labels() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=450, height=300)
        for value in range(-20, 41, 10):
            page.insert_text((16, 125 - value * 2), str(value), fontsize=10)
        pts = []
        for i, v in enumerate([-12, 25, 14, -8, 6]):
            x = 85 + 68 * i
            page.insert_text((x - 11, 140), str(2019 + i), fontsize=10)
            page.insert_text((x - 5, 117 - 2 * v), str(v), fontsize=8)
            pts.append((x, 121 - 2 * v))
        page.draw_polyline(pts, color=(0, 0.7, 0))
        (plot,) = detect_plots(page)
        assert isinstance(plot, Plot)
        plot.reconcile([])
        assert [row[1] for row in plot.exact[1:]] == ["-12", "25", "14", "-8", "6"]


@pytest.mark.parametrize("rotation", [0, 90, 270])
def test_pie_discrepancy_does_not_replace_printed_share(rotation: int) -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=300, height=300)
        for i, origin in enumerate([(150, 70), (70, 150), (150, 230), (230, 150)]):
            page.draw_sector((150, 150), origin, 90, fill=(0.1 + i * 0.2, 0.3, 0.7))
        for (x, y), value in zip(
            [(45, 70), (45, 240), (215, 240), (215, 70)], ["A 18%", "B 25%", "C 25%", "D 25%"], strict=True
        ):
            page.insert_text((x, y), value, fontsize=10)
        page.set_rotation(rotation)
        (plot,) = detect_plots(page)
        (series,) = plot.series
        assert series["printed_sum"] == 93
        assert series["requires_review"]
        assert dict(plot.exact[1:])["A"] == "18"
        assert series["discrepancies"] == [{"category": "A", "printed": "18", "estimate": 25.0}]


def test_ingestion_exposes_values_and_keeps_estimates_out_of_text(tmp_path: Path) -> None:
    from realsoft_pdf import extract_pdf_document

    path = tmp_path / "vector.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=450, height=300)
        _axes(page)
        for i in range(5):
            x = 85 + 68 * i
            page.draw_rect((x - 8, 221 - 2 * (35 + i * 5), x + 8, 221), fill=(0.4, 0.2, 0.5))
        doc.save(path)
    result = extract_pdf_document(path)
    (unit,) = [u for u in result["units"] if u["locatorJson"].get("kind") == "chart"]
    assert unit["locatorJson"]["requiresReview"]
    assert unit["locatorJson"]["chartData"]["series"][0]["method"] == "geometry"
    assert "35" not in unit["textContent"]
