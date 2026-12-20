from dataclasses import replace

import pymupdf
import pytest

from s3dyeh import Block, Image, Page, ParseResult, Table
from s3dyeh.visual import verify_panels


def _map_pages(native: pymupdf.Page, subject: str = "Hospitals") -> tuple[Page, Page]:
    header = ["Region", "Government", "Private", "المنطقة"]
    paths = [["Region"], ["حكومي", subject, "Units"], ["خاص", subject, "Units"], ["المنطقة"]]
    rows = [["Alpha", "1", "2", "أ"], ["Beta", "0", "3", "ب"], ["Gamma", "2", "0", "ج"]]
    source = Table(1, "data", None, "", [header, *rows, ["Total", "3", "5", "الإجمالي"]], 1, paths, "data.csv")
    prior = Page(0, "", "extracted", [Block(1, "caption", None, f"{subject}\n2024"), source])
    blocks = [Block(2, "caption2", None, f"{subject} by governorate" if subject == "Hospitals" else f"{subject} by region"), Block(2, "year", None, "2024")]
    colors = [(0.1, 0.2, 0.8), (0.1, 0.7, 0.5)]
    for j, (name, a, b, ar) in enumerate(rows):
        top = 30 + j * 50
        for k, value in enumerate((a, b)):
            y = top + k * 20
            native.draw_rect((20, y, 70, y + 20), fill=colors[k], color=None)
            native.insert_text((42, y + 14), value, fontsize=9, color=(1, 1, 1))
        blocks.append(Table(2, f"t{j}", (20, top, 140, top + 40), "", [[a, ar], [b, name]], 1, [], f"{j}.csv"))
        blocks.append(Image(2, f"im{j}", (140, top, 155, top + 20), "", f"{j}.png", 1, 1, b""))
    for k, color in enumerate(colors):
        native.draw_rect((20, 200 + k * 40, 140, 240 + k * 40), fill=color, color=None)
    blocks.append(
        Table(
            2,
            "key",
            (20, 200, 140, 280),
            "",
            [["حكومي"], ["Government Sector"], ["خاص"], ["Private Sector"]],
            1,
            [],
            "legend.csv",
        )
    )
    blocks.append(Block(2, "duplicate", (20, 30, 90, 70), "Alpha\n1\n2"))
    return prior, Page(1, "", "extracted", blocks)


@pytest.mark.parametrize("subject", ["Hospitals", "Libraries"])
def test_color_key_must_match_table_and_map_labels(subject: str) -> None:
    with pymupdf.open() as pdf:
        pdf.new_page()
        native = pdf.new_page(width=240, height=320)
        previous, page = _map_pages(native, subject)
        verify_panels(native, page, previous)
        assert not page.tables and page.images[0].role == "map"
        assert page.images[0].visual_rows[2] == ["Beta", "0", "3", "ب"]
        evidence = ParseResult([previous, page]).pre_ingest()
        assert evidence.figures[0]["verification"]["source_values_checked"] == 6
        assert not evidence.figures[0]["requires_review"]
        assert all(p["locator"] != "duplicate" for p in evidence.retrieval_passages())
        previous.tables[0].cells[1][1] = "9"
        changed = ParseResult([previous, page]).pre_ingest()
        assert changed.figures[0]["requires_review"]
        assert all(not p.get("figure_id") for p in changed.retrieval_passages())
        previous.tables[0].cells[1][1] = "1"
        page.images[0].visual_rows[1][1] = "999"
        changed = ParseResult([previous, page]).pre_ingest()
        assert "map_display_conflict" in changed.figures[0]["verification"]["reasons"]
        assert all(not p.get("figure_id") for p in changed.retrieval_passages())


def test_mismatched_map_is_not_indexed_as_independent_numbers() -> None:
    with pymupdf.open() as pdf:
        pdf.new_page()
        native = pdf.new_page(width=240, height=320)
        previous, page = _map_pages(native)
        page.tables[0].cells[0][0] = "8"
        verify_panels(native, page, previous)
        assert len(page.tables) == 4
        evidence = ParseResult([previous, page]).pre_ingest()
        assert all(p["locator"] != "duplicate" for p in evidence.retrieval_passages())


def test_derived_series_cannot_bypass_held_table() -> None:
    t = Table(1, "bad", None, "", [["Item", "2024"], ["A", "10"]], 1, [], "a.csv", requires_review=True)
    chart = Image(
        1,
        "line",
        None,
        "Amount",
        "line.png",
        1,
        1,
        b"",
        role="chart",
        source_tables=["bad"],
        chart_data={
            "categories": ["2024"],
            "series": [{"method": "source_table", "values": ["10"], "sources": [{"locator": "bad", "row": 2}]}],
        },
    )
    doc = ParseResult([Page(0, "", "extracted", [chart, t])])
    assert not list(doc.pre_ingest().retrieval_passages())
    doc.pages[0].blocks[1] = replace(t, requires_review=False)
    assert not doc.pre_ingest().figures[0]["requires_review"]
