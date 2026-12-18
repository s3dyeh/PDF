"""Page context and independent source checks must precede table acceptance."""

from collections.abc import Iterator
from unittest.mock import Mock

import pymupdf
import pytest

from realsoft_pdf.table_review import review_table

Sample = tuple[pymupdf.Page, dict, dict, dict]


@pytest.fixture()
def sample() -> Iterator[Sample]:
    with pymupdf.open() as document:
        page = document.new_page(width=400, height=300)
        page.insert_text((85, 55), "2026")
        page.insert_text((210, 55), "2025")
        rows = []
        for i, label in enumerate(("Local", "East", "West", "Other")):
            y = 82 + i * 26
            row = [str(300 + i), label, str(200 + i)]
            for x, text in zip((85, 139, 210), row, strict=True):
                page.insert_text((x, y), text)
            rows.append(row)
        page.insert_text((280, 100), "Other panel 5,000")
        target = dict(requires_review=True, role="table", page=1, locator="page:1:table:1", bbox=[133, 94, 176, 169])
        layout = dict(
            is_table=True,
            bbox_xyxy_1000=[190, 120, 615, 570],
            headers_left_to_right=["2026", "", "2025"],
            body_row_count=4,
            first_label="Local",
            last_label="Other",
        )
        data = dict(headers_left_to_right=["2026", "", "2025"], rows_top_to_bottom=rows, uncertain_cells=[])
        yield page, target, layout, data


def test_separate_page_and_crop(sample: Sample) -> None:
    page, target, layout, data = sample
    locate = Mock(return_value=layout)
    transcribe = Mock(return_value=data)
    result = review_table(page, target, locate=locate, transcribe=transcribe)
    assert result["requires_review"] and result["source_match"] == "positioned_rows"
    assert locate.call_args.args[1] == (386, 438)
    assert transcribe.call_args.args[1] == layout
    assert locate.call_args.args[0] != transcribe.call_args.args[0]
    text = page.get_textbox(pymupdf.Rect(result["image_bbox"]))
    assert all(s in text for s in ("2025", "2026", "Local", "Other", "303", "203"))
    assert "5,000" not in text


@pytest.mark.parametrize("fault", ["chart", "wrong_region", "missing_header", "reversed", "zero_width"])
def test_no_transcription_on_wrong_plan(sample: Sample, fault: str) -> None:
    page, target, layout, _ = sample
    if fault == "chart":
        layout["is_table"] = False
    elif fault == "wrong_region":
        layout["bbox_xyxy_1000"] = [650, 40, 1000, 580]
    elif fault == "zero_width":
        layout["bbox_xyxy_1000"] = [50, 40, 50, 580]
    elif fault == "reversed":
        layout["headers_left_to_right"].reverse()
    else:
        layout["headers_left_to_right"] = []
    transcribe = Mock()
    result = review_table(page, target, locate=lambda *_: layout, transcribe=transcribe)
    assert result["status"] == "rejected"
    transcribe.assert_not_called()


@pytest.mark.parametrize("fault", ["digit", "swapped", "label", "missing", "unit", "wrong_width", "sign"])
def test_inexact_reads_stay_blocked(sample: Sample, fault: str) -> None:
    page, target, layout, data = sample
    rows = data["rows_top_to_bottom"]
    if fault == "digit":
        rows[1][0] = "309"
    elif fault == "swapped":
        rows[1], rows[2] = rows[2], rows[1]
    elif fault == "label":
        rows[1][1] = "West"
    elif fault == "missing":
        rows.pop()
    elif fault == "unit":
        data["uncertain_cells"] = ["Unit"]
    elif fault == "wrong_width":
        rows[1].pop()
    else:
        rows[2][0] = "-302"
    result = review_table(page, target, locate=lambda *_: layout, transcribe=lambda *_: data)
    assert result["status"] == "rejected" and "source_match" not in result


def test_unflagged_table_never_leaves_parser(sample: Sample) -> None:
    page, target, _, _ = sample
    locate = Mock()
    target["requires_review"] = False
    with pytest.raises(ValueError):
        review_table(page, target, locate=locate, transcribe=Mock())
    locate.assert_not_called()
