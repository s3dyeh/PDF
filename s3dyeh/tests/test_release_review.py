"""Compatibility of evidence, package data and the two binary Office readers."""

import hashlib
import re
import struct
from pathlib import Path

import onnxruntime as ort
import pymupdf
import pytest

from s3dyeh import ParseResult, charts, resources, runtime
from s3dyeh.arabic_copy import outline_fingerprint
from s3dyeh.chart_review import _paired_rows
from s3dyeh.documents import _Builder, _slide_records, _word_piece_text
from s3dyeh.evidence_chunks import _AMOUNT
from s3dyeh.semantic_facts import _MIXED_CURRENCY, _unit


def test_chart_index_is_independent_of_reader_language(monkeypatch: pytest.MonkeyPatch) -> None:
    results = []
    with pymupdf.open() as doc:
        page = doc.new_page()
        for language in ("ar", "en"):
            monkeypatch.setattr(resources, "UI_LANGUAGE", language)
            series = [{"label": charts._series_label(kind, i)} for i, kind in enumerate(("line", "bar"), 1)]
            plot = charts.Plot(pymupdf.Rect(20, 20, 80, 80), "pie", [], series=series)
            monkeypatch.setattr(charts, "detect_plots", lambda _: [plot])
            _, evidence = charts.chart_evidence(page, {})
            results.append((evidence[0]["textContent"], evidence[0]["locatorJson"]["chartData"]))
    assert results[0] == results[1]
    assert results[0][0] == "رسم بياني · خط 1، أعمدة 2"


def test_package_vocabulary_is_complete() -> None:
    for currency in resources.UNIT_RULES["currencies"]:
        assert _unit(currency).code == currency
        assert _MIXED_CURRENCY.search(f"{currency} / unit")
        assert _AMOUNT.fullmatch(f"10 {currency}")
    for lang in ("ar", "en"):
        for status in resources.UNIT_RULES["status_patterns"]:
            assert resources.catalog(lang)[f"evidence.status_{status}"]
    fingerprints = resources.rules("glyphs")
    for digest in [*fingerprints["outlines"], *fingerprints["split_hamza"]]:
        assert len(digest) == len(outline_fingerprint(b"test"))
        assert re.fullmatch("[a-f0-9]+", digest)
    assert _unit("(000) OMR").scale == 1000


def test_movements_require_named_operands_in_one_airport() -> None:
    rows = [
        ["A Airport"],
        ["Arrivals", "3"],
        ["Departures", "7"],
        [],
        ["Passengers"],
        ["Arrivals", "20"],
        ["Departures", "40"],
    ]
    pair = ("arrival", "departure")
    assert _paired_rows(rows, 0, "", pair) == (1, 2)
    assert _paired_rows(rows, 0, "passengers", pair) == (5, 6)
    assert _paired_rows(rows + rows[4:], 0, "passengers", pair) is None
    assert _paired_rows(rows[:-1], 0, "passengers", pair) is None
    assert _paired_rows(rows[:4] + [["B Airport"]] + rows[4:], 0, "passengers", pair) is None
    assert _paired_rows([["A Airport"], [], ["Arrivals", "12"]], 0, "passengers", pair) is None


def test_word_piece_table_preserves_order_and_skips_property_records() -> None:
    word = "أب".encode("utf-16le") + b"CD"
    positions = struct.pack("<III", 0, 2, 4)
    descriptors = struct.pack("<HIHHIH", 0, 0x40000008, 0, 0, 0, 0)
    clx = b"\x01\x02\x00ab" + struct.pack("<BI", 2, len(positions + descriptors)) + positions + descriptors
    assert _word_piece_text(word, clx) == "CDأب"
    for broken in (clx[:-1], b"\x01", b"\x02", b"\x02\x01\x00\x00\x00"):
        with pytest.raises(ValueError):
            _word_piece_text(word, broken)


def test_nested_powerpoint_records_preserve_text() -> None:
    text = "سلام".encode("utf-16le")
    inner = struct.pack("<HHI", 0, 4000, len(text)) + text
    slide = struct.pack("<HHI", 15, 1006, len(inner)) + inner
    builder = _Builder(False)
    _slide_records(slide, builder, 0, len(slide))
    assert builder.pages[0].blocks[0].text == "سلام"
    with pytest.raises(ValueError):
        _slide_records(slide, builder, 0, len(slide) - 1)


def test_directml_session_policy_is_shared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    providers = [runtime.DIRECTML_PROVIDER, runtime.CPU_PROVIDER]
    monkeypatch.setattr(runtime, "onnx_providers", lambda: providers)
    monkeypatch.setattr(ort, "InferenceSession", lambda path, options, providers: (path, options, providers))
    first, second = runtime.inference_sessions(tmp_path, "one", "two")
    assert first[1] is second[1] and first[2] == second[2] == providers
    assert first[1].execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    assert not first[1].enable_mem_pattern


def test_source_verification_handles_missing_identity_and_changed_file(tmp_path: Path) -> None:
    path = tmp_path / "source.pdf"
    path.write_bytes(b"first")
    result = ParseResult([], document_id=hashlib.sha256(b"first").hexdigest())
    result.verify_source(path)
    path.write_bytes(b"second")
    with pytest.raises(ValueError):
        result.verify_source(path)
    ParseResult([]).verify_source(path)
