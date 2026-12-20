from __future__ import annotations

import json

import pymupdf
import pytest

from s3dyeh import nuqta_page_reader, nuqta_primary
from s3dyeh.layout import Region
from s3dyeh.runtime import PdfRuntime


@pytest.mark.parametrize("finish", ["stop", "length"])
def test_nuqta_stream_uses_documented_markdown_mode_and_keeps_partial_output(monkeypatch: pytest.MonkeyPatch, finish: str) -> None:
    sent = []
    runtime = PdfRuntime(arabic_book_api_base="http://nuqta:8080/v1", arabic_book_model_id="nuqta-arabic-ocr-4b",
                         arabic_book_timeout=90)

    class Response:
        status = 200

        def __init__(self) -> None:
            self.events = iter([{"choices": [{"delta": {"content": "<table>"}, "finish_reason": None}]},
                                {"choices": [{"delta": {"content": "<tr><td>12</td></tr></table>"}, "finish_reason": finish}]}])

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def readline(self, limit: int) -> bytes:
            return b"data: " + json.dumps(next(self.events)).encode() + b"\n"

    class Connection:
        sock = None

        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def request(self, method: str, path: str, *, body: bytes, headers: dict) -> None:
            sent.append(json.loads(body))

        def getresponse(self) -> Response:
            return Response()

        def close(self) -> None:
            pass

    monkeypatch.setattr(nuqta_page_reader.http.client, "HTTPConnection", Connection)
    result = nuqta_page_reader._server_read(b"image", runtime, 512)
    assert result.text == "<table><tr><td>12</td></tr></table>"
    assert result.complete is (finish == "stop") and result.reason == finish
    assert len(sent) == 1 and sent[0]["stream"] and sent[0]["max_tokens"] == 512
    assert sent[0]["messages"][0]["content"][1]["text"] == nuqta_page_reader.MARKDOWN_PROMPT
    assert sent[0]["temperature"] == 0 and sent[0]["repeat_penalty"] == 1


def test_sparse_page_has_a_smaller_bounded_request_and_skips_table_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    class Layout:
        def regions(self, page: pymupdf.Page) -> list[Region]:
            return [Region("text", pymupdf.Rect(20, 25, 160, 55), .9), Region("image", pymupdf.Rect(0, 100, 350, 400), .9)]

    monkeypatch.setattr(nuqta_primary, "_layout", lambda _: Layout())
    monkeypatch.setattr(nuqta_primary, "_structure", lambda _: pytest.fail("unnecessary table inference"))

    def reading(image: bytes, runtime: PdfRuntime, tokens: int, callback: object) -> nuqta_page_reader.Reading:
        assert tokens == 512 and runtime.arabic_book_timeout == 90
        with pymupdf.open("png", image) as document:
            assert document[0].rect.get_area() < 1_100_000
        return nuqta_page_reader.Reading("# Cover title", True, "stop")

    monkeypatch.setattr(nuqta_primary, "read_page", reading)
    runtime = PdfRuntime(arabic_book_api_base="http://nuqta:8080/v1", arabic_book_model_id="nuqta-arabic-ocr-4b")
    with pymupdf.open() as document:
        page = document.new_page(width=360, height=504)
        units, plan, complete = nuqta_primary.read_scan_page(page, runtime)
    assert complete and plan["sparse_page"] and plan["input_pixels"] <= 1_000_000
    assert units[0]["textContent"] == "Cover title"


def test_native_html_output_retains_merged_cells_and_partial_tables() -> None:
    raw = ("Introduction\n<table><tr><th colspan='2'>Years</th></tr>"
           "<tr><td rowspan='2'>A</td><td>10</td></tr><tr><td>20</td></tr></table>\n"
           "<table><tr><td>truncated")
    items, valid = nuqta_primary._markdown_elements(raw)
    assert not valid and items[0] == "Introduction"
    assert items[1].rows == [["Years", ""], ["A", "10"], ["", "20"]]
    assert items[1].spans == [[0, 0, 1, 2], [1, 0, 2, 1]]


def test_rtl_merged_header_keeps_the_physical_leftmost_owner() -> None:
    table = nuqta_primary.ReadingTable([["Years", "", "Item"], ["2025", "2024", "Value"]], [[0, 0, 1, 2]], 1, "rtl")
    grid = nuqta_primary.Grid([0, 20, 40, 60], [0, 20, 40], 1, [], {1, 2}, {}, "raster")
    oriented, aligned, direction = nuqta_primary._orient(table, grid)
    assert aligned and direction == "rtl"
    assert oriented.rows == [["Item", "Years", ""], ["Value", "2024", "2025"]]
    assert oriented.spans == [[0, 1, 1, 2]]


def test_html_row_labels_do_not_become_column_headers() -> None:
    elements, valid = nuqta_primary._markdown_elements(
        "<table><tr><th>Item</th><th>2025</th></tr><tr><th scope='row'>A</th><td>10</td></tr>"
        "<tr><th scope='row'>B</th><td>20</td></tr></table>")
    assert valid and elements[0].headers == 1


def test_stream_deadline_preserves_partial_text_and_closes_request(monkeypatch: pytest.MonkeyPatch) -> None:
    times = iter([0.0, 1.0, 91.0])
    closed = []

    class Response:
        status = 200

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def readline(self, limit: int) -> bytes:
            return b'data: {"choices":[{"delta":{"content":"partial text"},"finish_reason":null}]}\n'

    class Connection:
        sock = None

        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def request(self, *args: object, **kwargs: object) -> None:
            pass

        def getresponse(self) -> Response:
            return Response()

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(nuqta_page_reader, "monotonic", lambda: next(times))
    monkeypatch.setattr(nuqta_page_reader.http.client, "HTTPConnection", Connection)
    runtime = PdfRuntime(arabic_book_api_base="http://nuqta:8080/v1", arabic_book_model_id="nuqta-arabic-ocr-4b",
                         arabic_book_timeout=90)
    result = nuqta_page_reader._server_read(b"image", runtime, 512)
    assert result == nuqta_page_reader.Reading("partial text", False, "timeout")
    assert closed == [True]


def test_loop_guard_does_not_treat_repeated_numeric_cells_as_text_loops() -> None:
    phrase = "The model is repeating the same paragraph again without encountering new text from the source document. "
    assert nuqta_page_reader._repeated_tail(phrase * 4) == phrase
    assert nuqta_page_reader._repeated_tail("<td>0</td>" * 100) is None
