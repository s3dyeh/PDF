from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import pytest

from s3dyeh import nuqta_page_reader, nuqta_primary
from s3dyeh.layout import Region
from s3dyeh.runtime import PdfRuntime


def test_busy_slot_is_checked_before_uploading_image(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = []

    class Response:
        status = 503

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    class Connection:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def request(self, method: str, path: str, *, headers: dict) -> None:
            requests.append((method, path))

        def getresponse(self) -> Response:
            return Response()

        def close(self) -> None:
            pass

    monkeypatch.setattr(nuqta_page_reader.http.client, "HTTPConnection", Connection)
    monkeypatch.setattr(nuqta_page_reader, "_SLOT_WAIT_SECONDS", 0)
    runtime = PdfRuntime(arabic_book_api_base="http://nuqta:8080/v1")
    result = nuqta_page_reader._server_read(b"image", runtime, 512)
    assert result == nuqta_page_reader.Reading("", False, "server_busy", 0)
    assert requests == [("GET", "/props"), ("GET", "/slots?fail_on_no_slot=1")]


def test_sleeping_nuqta_wakes_through_ocr_with_full_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = []

    class Response:
        status = 200

        def __init__(self, payload: dict) -> None:
            self.payload = payload

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def getheader(self, name: str) -> str:
            return "application/json"

        def read(self, limit: int) -> bytes:
            return json.dumps(self.payload).encode()

    class Connection:
        sock = None

        def __init__(self, host: str, port: int | None, *, timeout: int) -> None:
            self.timeout = timeout

        def request(self, method: str, path: str, **kwargs: object) -> None:
            requests.append((method, path, self.timeout))

        def getresponse(self) -> Response:
            if requests[-1][1] == "/props":
                return Response({"is_sleeping": True})
            return Response({"choices": [{"message": {"content": "OCR text"}, "finish_reason": "stop"}]})

        def close(self) -> None:
            pass

    monkeypatch.setattr(nuqta_page_reader.http.client, "HTTPConnection", Connection)
    runtime = PdfRuntime(arabic_book_api_base="http://nuqta:8080/v1", arabic_book_timeout=600)
    result = nuqta_page_reader._server_read(b"image", runtime, 512)
    assert result == nuqta_page_reader.Reading("OCR text", True, "stop")
    assert requests == [("GET", "/props", 5), ("POST", "/v1/chat/completions", 600)]


def test_trying_a_second_image_recovers_an_empty_model_response(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def model(image: bytes, *args: object, **kwargs: object) -> nuqta_page_reader.Reading:
        calls.append(len(image))
        if len(calls) == 1:
            return nuqta_page_reader.Reading("", False, "empty_response")
        return nuqta_page_reader.Reading("Recovered text", True, "stop")

    monkeypatch.setattr(nuqta_page_reader, "_server_read", model)
    runtime = PdfRuntime(arabic_book_api_base="http://nuqta:8080/v1")
    with pymupdf.open() as document:
        page = document.new_page(width=360, height=504)
        page.insert_text((30, 50), "Recovered text")
        units, plan, complete = nuqta_primary.read_scan_page(page, runtime)
    assert complete and plan["calls"] == 2 and plan["first_attempt"]["reading_status"] == "empty_response"
    assert units[0]["textContent"] == "Recovered text" and calls[0] != calls[1]


def test_completed_cached_page_survives_a_blocked_service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runtime = PdfRuntime(arabic_book_api_base="http://nuqta:8080/v1", arabic_book_revision="test",
                         arabic_book_cache_dir=str(tmp_path))
    monkeypatch.setattr(nuqta_page_reader, "_server_read", lambda *a, **k: nuqta_page_reader.Reading("Cached text", True, "stop"))
    with pymupdf.open() as document:
        document.new_page(width=360, height=504).insert_text((40, 55), "Cached text")
        document.new_page(width=360, height=504).insert_text((40, 55), "Uncached text")
        nuqta_primary.read_scan_page(document[0], runtime)
        blocked = nuqta_page_reader.NuqtaRun("server_busy")
        monkeypatch.setattr(nuqta_page_reader, "_server_read", lambda *a, **k: pytest.fail("blocked service was called"))
        units, plan, complete = nuqta_primary.read_scan_page(document[0], runtime, run=blocked)
        assert complete and plan["cache_hit"] and plan["calls"] == 0 and units[0]["textContent"] == "Cached text"
        units, plan, complete = nuqta_primary.read_scan_page(document[1], runtime, run=blocked)
        assert not units and not complete and not plan["layout_inferred"] and plan["reading_status"] == "server_busy"


@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("dialect", ["llama.cpp", "vllm"])
def test_nuqta_stream_preserves_partial_output(monkeypatch: pytest.MonkeyPatch, finish: str, structured: bool,
                                              dialect: str) -> None:
    sent = []
    runtime = PdfRuntime(arabic_book_api_base="https://ocr.example.test/nuqta/v1", arabic_book_model_id="nuqta-arabic-ocr-4b",
                         arabic_book_timeout=90, arabic_book_api_dialect=dialect, arabic_book_check_slots=False,
                         arabic_book_api_key_env="NUQTA_TEST_KEY")
    monkeypatch.setenv("NUQTA_TEST_KEY", "test-token")

    class Response:
        status = 200

        def getheader(self, name: str) -> str:
            return "text/event-stream"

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
            assert (method, path) == ("POST", "/nuqta/v1/chat/completions")
            assert headers["Authorization"] == "Bearer test-token"
            sent.append(json.loads(body))

        def getresponse(self) -> Response:
            return Response()

        def close(self) -> None:
            pass

    monkeypatch.setattr(nuqta_page_reader.http.client, "HTTPSConnection", Connection)
    schema = {"type": "object", "properties": {"R001": {"type": "array", "items": {"type": "string"},
                                                          "minItems": 1, "maxItems": 1}},
              "required": ["R001"], "additionalProperties": False}
    prompt = "Read the boxes" if structured else nuqta_page_reader.MARKDOWN_PROMPT
    result = nuqta_page_reader._server_read(b"image", runtime, 512, prompt=prompt,
                                            response_schema=schema if structured else None)
    assert result.text == "<table><tr><td>12</td></tr></table>"
    assert result.complete is (finish == "stop") and result.reason == finish
    assert len(sent) == 1 and sent[0]["stream"] and sent[0]["max_tokens"] == 512
    assert sent[0]["messages"][0]["content"][1]["text"] == prompt
    if structured:
        expected = ({"type": "json_schema", "schema": schema} if dialect == "llama.cpp" else
                    {"type": "json_schema", "json_schema": {"name": "nuqta_rows", "schema": schema, "strict": True}})
        assert sent[0]["response_format"] == expected
    else:
        assert "response_format" not in sent[0]
    assert sent[0]["temperature"] == 0 and sent[0]["chat_template_kwargs"] == {"enable_thinking": False}
    if dialect == "llama.cpp":
        assert sent[0]["repeat_penalty"] == 1
        assert sent[0]["reasoning_effort"] == sent[0]["reasoning_format"] == "none"
    else:
        assert "reasoning_format" not in sent[0] and "reasoning_effort" not in sent[0]
    assert sent[0]["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_external_missing_key_blocks_the_document_without_uploading(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = PdfRuntime(arabic_book_api_base="https://ocr.example.test/v1", arabic_book_model_id="nuqta",
                         arabic_book_api_key_env="NUQTA_TEST_KEY")
    monkeypatch.delenv("NUQTA_TEST_KEY", raising=False)
    monkeypatch.setattr(nuqta_page_reader.http.client, "HTTPSConnection", lambda *a, **k: pytest.fail("unexpected upload"))
    run = nuqta_page_reader.NuqtaRun()
    result = nuqta_page_reader.read_page(b"image", runtime, 512, run=run)
    assert result == nuqta_page_reader.Reading("", False, "missing_api_key", 0)
    assert run.blocked_reason == "missing_api_key"


def test_external_rate_limit_stops_additional_uploads_for_the_document(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = []

    class Response:
        status = 429

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    class Connection:
        sock = None

        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def request(self, method: str, path: str, **kwargs: object) -> None:
            requests.append((method, path))

        def getresponse(self) -> Response:
            return Response()

        def close(self) -> None:
            pass

    monkeypatch.setattr(nuqta_page_reader.http.client, "HTTPSConnection", Connection)
    runtime = PdfRuntime(arabic_book_api_base="https://ocr.example.test/v1", arabic_book_model_id="nuqta",
                         arabic_book_api_dialect="vllm", arabic_book_check_slots=False)
    run = nuqta_page_reader.NuqtaRun()
    first = nuqta_page_reader.read_page(b"first", runtime, 512, run=run)
    second = nuqta_page_reader.read_page(b"second", runtime, 512, run=run)
    assert first.reason == second.reason == "server_busy"
    assert first.calls == 1 and second.calls == 0
    assert requests == [("POST", "/v1/chat/completions")]


def test_sparse_page_has_a_smaller_bounded_request_and_skips_table_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    class Layout:
        def regions(self, page: pymupdf.Page) -> list[Region]:
            return [Region("text", pymupdf.Rect(20, 25, 160, 55), .9), Region("image", pymupdf.Rect(0, 100, 350, 400), .9)]

    monkeypatch.setattr(nuqta_primary, "_layout", lambda _: Layout())
    monkeypatch.setattr(nuqta_primary, "_structure", lambda _: pytest.fail("unnecessary table inference"))

    def reading(image: bytes, runtime: PdfRuntime, tokens: int, callback: object, run: object) -> nuqta_page_reader.Reading:
        assert tokens == 512 and runtime.arabic_book_timeout == 600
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


def test_partial_html_retains_all_complete_rows() -> None:
    elements, valid = nuqta_primary._markdown_elements(
        "# Results\n<table><tr><th>Item</th><th>1978</th></tr>"
        "<tr><td>Water</td><td>1365</td></tr><tr><td>Incomplete")
    assert not valid
    assert elements[0] == "# Results"
    assert elements[1].rows == [["Item", "1978"], ["Water", "1365"]]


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


def test_html_superscript_does_not_turn_year_or_data_marker_into_an_extra_digit() -> None:
    elements, valid = nuqta_primary._markdown_elements(
        "<table><tr><th>Item</th><th>2025<sup>(1)</sup></th></tr>"
        "<tr><td>A</td><td>39<sup>2</sup></td></tr></table>")
    assert valid and elements[0].rows == [["Item", "2025⁽¹⁾"], ["A", "39²"]]
    assert nuqta_primary._numeric_note("39²") == ("39", "²")
    assert nuqta_primary._numeric_note("**36") == ("36", "**")
    assert nuqta_primary._numeric_note("1.25") is None


def test_stream_deadline_preserves_partial_text_and_closes_request(monkeypatch: pytest.MonkeyPatch) -> None:
    times = iter([0.0, 1.0, 2.0, 93.0])
    closed = []

    class Response:
        status = 200

        def getheader(self, name: str) -> str:
            return "text/event-stream"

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
    monkeypatch.setattr(nuqta_page_reader, "_wait_for_slot", lambda *a: None)
    monkeypatch.setattr(nuqta_page_reader.http.client, "HTTPConnection", Connection)
    runtime = PdfRuntime(arabic_book_api_base="http://nuqta:8080/v1", arabic_book_model_id="nuqta-arabic-ocr-4b",
                         arabic_book_timeout=90)
    result = nuqta_page_reader._server_read(b"image", runtime, 512)
    assert result == nuqta_page_reader.Reading("partial text", False, "timeout")
    assert closed == [True]


def test_active_stream_can_exceed_initial_deadline_even_with_closed_connection_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    class ClosedSocket:
        def settimeout(self, value: float) -> None:
            raise OSError("connection socket was closed after opening its response")

    class Response:
        chunks = iter([b'data: {"choices":[{"delta":{"content":"first "},"finish_reason":null}]}\n',
                       b'data: {"choices":[{"delta":{"content":"second"},"finish_reason":"stop"}]}\n'])

        def readline(self, limit: int) -> bytes:
            return next(self.chunks)

    times = iter([60., 61., 120., 121.])
    monkeypatch.setattr(nuqta_page_reader, "monotonic", lambda: next(times))
    text, reason = nuqta_page_reader._read_events(Response(), ClosedSocket(), 90, 90., None)
    assert text == "first second" and reason == "stop"


def test_loop_guard_does_not_treat_repeated_numeric_cells_as_text_loops() -> None:
    phrase = "The model is repeating the same paragraph again without encountering new text from the source document. "
    assert nuqta_page_reader._repeated_tail(phrase * 4) == phrase
    assert nuqta_page_reader._repeated_tail("<td>0</td>" * 100) is None
