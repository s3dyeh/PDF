"""QR values should survive extraction, navigation, and evidence exports."""

from base64 import b64decode
from io import BytesIO
from pathlib import Path

import numpy as np
import pymupdf
import pytest
import zxingcpp
from PIL import Image

from realsoft_pdf import ParseResult, QRCode, extract_pdf_document, parse


def _image(value: str | bytes) -> bytes:
    code = zxingcpp.create_barcode(value, zxingcpp.BarcodeFormat.QRCode)
    buffer = BytesIO()
    pixels = np.asarray(zxingcpp.write_barcode_to_image(code, scale=6))
    Image.fromarray(pixels).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.mark.parametrize("tier", ["basic", "flash"])
def test_qr_roundtrip_and_search(tmp_path: Path, tier: str) -> None:
    value = "https://example.org/a_b?ref=001&lang=ar"
    data = "\r" + value + "\r"
    path = tmp_path / "source.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((24, 50), "Only text")
        page = pdf.new_page(width=320, height=450)
        page.insert_text((24, 50), "See the code")
        rect = pymupdf.Rect(180, 315, 285, 420)
        page.insert_image(rect, stream=_image(data))
        page.set_rotation(90)
        visible = rect * page.rotation_matrix
        pdf.save(path)
    doc = parse(path, tier=tier, page_range="r1")
    (code,) = doc.qr_codes
    assert isinstance(code, QRCode)
    assert code.page_number == 2 and code.original_text == data and code.value == value
    assert visible.contains(pymupdf.Rect(code.bbox))
    assert code in doc.pages[0].qr_codes and value in doc.pages[0].text
    assert doc.search(value) == [code] and doc.read(code.locator) == code
    assert ParseResult.from_zip(doc.render("zip")).qr_codes == [code]
    assert value in doc.markdown()
    (block,) = [b for b in doc.structured_content()["pages"][0]["blocks"] if b["type"] == "qr_code"]
    assert block["value"] == value and block["original_text"] == data
    ev = doc.pre_ingest()
    (p,) = ev.search("QR code")
    assert p in ev.search("رمز الاستجابة السريعة")
    assert p["qr_code"] == code.payload() and p["source_page"] == 2
    (chunk,) = [c for c in ev.chunks if c["chunk_type"] == "qr_code"]
    assert chunk["text"] == value and value in chunk["embedding_text"]
    assert ev.quality_report["dangling_edges"] == 0
    for detailed in (False, True):
        rag = ev.rag_markdown(detailed=detailed)
        assert rag.count(value) == 1 and "PDF 2" in rag
    low = extract_pdf_document(path, start_page=2)
    (unit,) = [u for u in low["units"] if u["locatorJson"].get("kind") == "qr_code"]
    assert unit["textContent"] == value and unit["locator"] == code.locator
    assert rect.contains(pymupdf.Rect(unit["locatorJson"]["bbox"]))
    assert not parse(path, page_range="1").qr_codes
    assert not parse(path, image_analysis=False).qr_codes


def test_arabic_binary_and_repeated_placements() -> None:
    arabic = "بيانات ٠١٢٣٤٥٦٧٨٩"
    binary = b"\x00test\xff"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=550, height=220)
        page.insert_text((15, 22), "Sample")
        for i, value in enumerate((arabic, binary, arabic)):
            left = 20 + i * 170
            page.insert_image((left, 40, left + 130, 170), stream=_image(value))
        doc = parse(pdf.tobytes())
    codes = doc.qr_codes
    assert len({c.locator for c in codes}) == 3
    assert [c.value for c in codes if c.encoding == "text"] == [arabic, arabic]
    (encoded,) = [c.value for c in codes if c.encoding == "base64"]
    assert b64decode(encoded) == binary
    assert doc.markdown().count(arabic) == doc.render("rag_md").count(arabic) == 2


def test_vector_symbol_is_read_without_embedded_images() -> None:
    value = "reference/12345"
    code = zxingcpp.create_barcode(value, zxingcpp.BarcodeFormat.QRCode)
    pixels = np.asarray(zxingcpp.write_barcode_to_image(code))
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=300, height=310)
        page.insert_text((20, 20), "Vector")
        shape = page.new_shape()
        for row, col in zip(*np.where(pixels == 0), strict=True):
            x, y = 25 + int(col) * 4, 40 + int(row) * 4
            shape.draw_rect((x, y, x + 4, y + 4))
        shape.finish(color=None, fill=(0, 0, 0))
        shape.commit()
        assert not page.get_images()
        result = parse(pdf.tobytes())
    assert [c.value for c in result.qr_codes] == [value]


def test_bad_symbol_does_not_erase_text(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("bad image")

    monkeypatch.setattr(zxingcpp, "read_barcodes", fail)
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((15, 28), "Original content")
        page.draw_rect((44, 60, 280, 150))
        doc = parse(pdf.tobytes())
    assert not doc.qr_codes and doc.search("Original content")
    assert doc.pages[0].processing["qr_error"] == "RuntimeError"


def test_qr_content_is_quoted_as_data() -> None:
    payload = "a\n![image](https://example.org) `value`"
    code = QRCode(1, "id", None, payload)
    assert "\n" not in code.markdown()
    assert code.markdown().endswith("``")
