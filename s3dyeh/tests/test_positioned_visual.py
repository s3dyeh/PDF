from dataclasses import replace
from pathlib import Path

import pymupdf
import pytest

from s3dyeh import ParseResult, engine, parse
from s3dyeh.layout import Region
from s3dyeh.pdf import Page
from s3dyeh.vision import RegionReader


def test_printed_month_values_survive_chart_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file = tmp_path / "bars.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=420, height=280)
        page.insert_text((55, 40), "Properties issued", fontsize=15)
        for x, month, amount, top in zip((90, 190, 290), ("Mar", "Apr", "May"), ("1,150", "2,000", "1,450"), (116, 85, 105), strict=True):
            page.draw_rect(pymupdf.Rect(x - 18, top, x + 18, 174), color=None, fill=(0.1, 0.3, 0.7))
            for label, y in ((amount, top - 5), (month, 196), ("2026", 211)):
                page.insert_text((x - pymupdf.get_text_length(label, fontsize=10) / 2, y), label, fontsize=10)
        doc.save(file)

    # Supply the layout region without loading model weights. Exercise the
    # normal public parser, including the fallback after native plot detection.
    class ChartLayout:
        def __init__(self, directory: Path) -> None:
            pass

        def regions(self, page: pymupdf.Page) -> list[Region]:
            return [Region("chart", pymupdf.Rect(30, 22, 375, 226), 1)]

    monkeypatch.setattr(engine, "Layout", ChartLayout)
    monkeypatch.setattr(engine, "detect_plots", lambda page: [])
    for name in ("layout.onnx", "layout.yml"):
        (tmp_path / name).touch()
    config = tmp_path / "config.json"
    config.write_text('{"version":1,"local":{"modelDirectory":"."}}', encoding="utf-8")

    parsed = parse(file, config=config)
    chart, = parsed.charts
    assert not chart.requires_review
    assert chart.visual_rows[1:] == [["2026-03", "1150"], ["2026-04", "2000"], ["2026-05", "1450"]]
    series, = chart.chart_data["series"]
    assert series["method"] == "printed_labels"
    assert series["observations"][0]["printed"] == "1,150"
    assert series["observations"][0]["bbox"][1] < series["observations"][0]["category_bbox"][1]
    assert ParseResult.from_zip(parsed.render("zip")).charts[0].chart_data == chart.chart_data

    # Two plausible numbers at one bar must keep the chart in review.
    ambiguous = tmp_path / "ambiguous.pdf"
    with pymupdf.open(file) as doc:
        doc[0].insert_text((75, 91), "2,200", fontsize=10)
        doc.save(ambiguous)
    assert parse(ambiguous, config=config).charts[0].requires_review


def test_card_facts_are_linked_to_their_own_frame_and_year(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    file = tmp_path / "cards.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=420, height=280)
        for x, title, current, prior, rate in ((30, "Domestic passengers", "1,620", "1,251", "29.5%"),
                                                (220, "International passengers", "5,013", "5,129", "2.3%")):
            page.draw_rect(pymupdf.Rect(x, 30, x + 160, 152), color=(0, 0, 0), fill=(1, 1, 1))
            page.insert_text((x + 10, 47), title, fontsize=11)
            for year, value, y in (("2026", current, 85), ("2025", prior, 111)):
                page.insert_text((x + (50 if x==30 else 92), y), value, fontsize=15)
                page.insert_text((x + (105 if x==30 else 50), y), year, fontsize=10)
            page.insert_text((x + 8, 97), rate, fontsize=10)
        doc.save(file)

    enrich = engine._enrich_visual_regions

    def enrich_with_overlapping_chart(
        pdf: pymupdf.Document, pages: list[Page], *, native_text: bool, vision: RegionReader | None,
    ) -> None:
        page, = pages
        native = pdf[page.page_idx]
        image = engine._figure(native, pymupdf.Rect(22, 23, 195, 160), 99)
        page.blocks.append(replace(image, role="chart"))
        enrich(pdf, pages, native_text=native_text, vision=vision)

    monkeypatch.setattr(engine, "_enrich_visual_regions", enrich_with_overlapping_chart)
    parsed = parse(file)
    assert len(parsed.charts) == 1
    cards = [image for image in parsed.images if image.role == "infographic"]
    assert len(cards) == 2
    actual = {(fact["label"], fact["period"], fact["value"]) for card in cards for fact in card.visual_facts
              if fact.get("kind") != "reported_change"}
    assert actual == {("Domestic passengers", "2026", "1620"), ("Domestic passengers", "2025", "1251"),
                      ("International passengers", "2026", "5013"), ("International passengers", "2025", "5129")}
    changes = {f["label"]: f["value"] for card in cards for f in card.visual_facts if f.get("kind") == "reported_change"}
    assert changes == {"Domestic passengers": "29.5", "International passengers": "-2.3"}
    assert all(card.data and card.locator.startswith("page:1:infographic:") for card in cards)
    restored = ParseResult.from_zip(parsed.render("zip"))
    assert [card.visual_facts for card in restored.images if card.role == "infographic"] == [c.visual_facts for c in cards]
    evidence = restored.pre_ingest()
    assert len([figure for figure in evidence.figures if figure.get("visual_facts")]) == 2
    assert not any(image.role == "infographic" for image in parse(file, image_analysis=False).images)


def test_unresolved_page_keeps_a_full_source_image(tmp_path: Path) -> None:
    file = tmp_path / "scan.pdf"
    with pymupdf.open() as raster, pymupdf.open() as doc:
        original = raster.new_page(width=420, height=280)
        original.insert_text((45, 45), "Unresolved scanned evidence")
        page = doc.new_page(width=420, height=280)
        page.insert_image((25, 25, 400, 255), pixmap=original.get_pixmap())
        page.draw_line((10, 270), (410, 270))
        doc.save(file)

    parsed = ParseResult.from_zip(parse(file, ocr_mode="txt").render("zip"))
    page, = parsed.pages
    assert page.status == "needs_ocr"
    source, = [image for image in page.images if image.role == "source_page"]
    assert source.bbox == (0, 0, 420, 280)
    assert source.data and source.requires_review


@pytest.mark.parametrize("subject", ["Visitors", "Subscriptions"])
def test_rounded_totals_keep_separate_units(tmp_path: Path, subject: str) -> None:
    file = tmp_path / "visitors.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=420, height=780)
        green, blue = (0, 0.6, 0.5), (0.1, 0.3, 0.6)
        for x, year, shade in ((140, "2026", green), (225, "2025", blue)):
            page.draw_rect((x - 12, 42, x - 4, 50), color=None, fill=shade)
            page.insert_text((x, 50), year, fontsize=12, color=shade)
        title = "Total Number of Visitors Arriving (2025-2026)" if subject == "Visitors" else f"Total Number of {subject} (2025-2026)"
        page.insert_text((65, 84), title, fontsize=13)
        right = 306 if subject == "Visitors" else 285
        for x, value, unit, shade in ((63, "1.04", f"Million {subject}", green), (right, "976", f"Thousand {subject}", blue)):
            page.insert_text((x, 132), value, fontsize=21, color=shade)
            page.insert_text((x - 9, 151), unit, fontsize=11, color=shade)
        page.insert_text((190, 141), "7.0%", fontsize=16)
        doc.save(file)

    card, = [image for image in parse(file).images if image.role == "infographic"]
    assert {fact["period"]: (fact["value"], fact["unit"], fact.get("scale")) for fact in card.visual_facts} == {
        "2026": ("1.04", f"Million {subject}", 1_000_000),
        "2025": ("976", f"Thousand {subject}", 1_000),
        "2026/2025": ("7.0", "%", None),
    }
    assert {row[1] for row in card.visual_rows[1:]} == {f"1.04 Million {subject}", f"976 Thousand {subject}", "7.0%"}


@pytest.mark.parametrize(("metric", "dimension"), [("Occupancy", "Governorate"), ("Completion", "Service")])
def test_rate_links_each_printed_percentage_to_the_label(tmp_path: Path, metric: str, dimension: str) -> None:
    file = tmp_path / "occupancy.pdf"
    districts = ("Muscat", "Dhofar", "North", "South", "Ad Dakhiliyah", "Al Wusta", "Musandam", "Al Buraimi")
    rates = ("44.8", "84.3", "0.0", "37.5", "42.8", "45.9", "11.7", "3.7")
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        page.insert_text((230, 60), "2026", fontsize=12)
        page.insert_text((80, 90), f"{metric} Rate by {dimension} in August 2026", fontsize=14)
        for i, (name, rate) in enumerate(zip(districts, rates, strict=True)):
            y = 135 + i * 48
            page.draw_rect((200, y - 19, 300, y + 8), color=None, fill=(0, 0.75, 0.5))
            page.insert_text((50, y), f"{name} {dimension}", fontsize=12)
            page.insert_text((225, y), f"{rate}%", fontsize=16)
            if name == "North":
                page.insert_text((43, y), "*", fontsize=8)
        page.insert_text((355, 135 + 48 * 4), "34.2%", fontsize=16, color=(1, 1, 1))
        page.insert_text((50, 540), "* Temporary Closed", fontsize=12)
        doc.save(file)

    card, = [image for image in parse(file).images if image.role == "infographic"]
    assert [(f["label"], f["value"], f["period"]) for f in card.visual_facts] == [
        (f"{name} {dimension}", rate, "2026") for name, rate in zip(districts, rates, strict=True)
    ]
    assert "* Temporary Closed" in card.text
    assert card.visual_facts[2]["note_marker"] == "*"
    assert card.visual_rows[3][0] == f"North {dimension} *"
