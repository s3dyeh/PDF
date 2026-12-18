from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pymupdf
import pypdfium2
import pytest

import realsoft_pdf
from realsoft_pdf.arabic_copy import _empty_glyph, _named_mapping, _recover_spacing_font, _repair_cmap


def test_spacing_maps_only_a_verified_blank_in_a_single_width_font() -> None:
    font = pymupdf.Font(ordering=0)
    data = font.buffer
    blank, letter = font.has_glyph(32), font.has_glyph(65)
    assert _empty_glyph(data, blank)
    assert not _empty_glyph(data, letter)
    assert not _empty_glyph(data[:120], blank)
    assert not _empty_glyph(data, 65535)
    with pymupdf.open() as doc:
        page = doc.new_page()
        xref = page.insert_font(fontname="Subset", fontbuffer=data)
        child = int(doc.xref_get_key(xref, "DescendantFonts")[1].strip("[]").split()[0])
        doc.xref_set_key(xref, "ToUnicode", "null")
        doc.xref_set_key(child, "CIDToGIDMap", "/Identity")
        for widths in (f"[{letter} [220]]", f"[{blank} [220 400]]", f"[{blank} [900]]"):
            doc.xref_set_key(child, "W", widths)
            assert _recover_spacing_font(doc, xref) == 0
        doc.xref_set_key(child, "W", f"[{blank} [220]]")
        assert _recover_spacing_font(doc, xref) == 1
        stream = int(doc.xref_get_key(xref, "ToUnicode")[1].split()[0])
        assert f"<{blank:04X}> <0020>".encode() in doc.xref_stream(stream)


def fixture_pdf(path: Path, labels: list[str] | None = None) -> None:
    # Physical, left-to-right glyph order. Two of the glyphs carry two letters each.
    labels = labels or [*"تاي", "لا", *"ولاو تاظفاح", "لم", "ا"]  # noqa: RUF001
    codes = "".join(chr(65 + i) for i in range(len(labels)))
    pairs = "\n".join(
        f"<{ord(code):02X}> <{label.encode('utf-16-be').hex()}>" for code, label in zip(codes, labels, strict=True)
    )
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((45, 45), codes)
        page.insert_text((45, 85), "2025")
        font = page.get_fonts()[0][0]
        cmap = doc.get_new_xref()
        doc.update_object(cmap, "<<>>")
        doc.update_stream(
            cmap,
            f"""/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /Adobe-Identity-UCS def
/CMapType 2 def
1 begincodespacerange
<00> <ff>
endcodespacerange
{len(labels)} beginbfchar
{pairs}
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end end
""".encode(),
        )
        doc.xref_set_key(font, "ToUnicode", f"{cmap} 0 R")
        doc.save(path)


def copy_text(path: Path) -> str:
    with pypdfium2.PdfDocument(path) as doc:
        page = doc[0]
        return page.get_textpage().get_text_range()


def test_arabic_copy_and_ingestion_agree_without_modifying_original(tmp_path: Path) -> None:
    source = tmp_path / "original.pdf"
    target = tmp_path / "corrected.pdf"
    fixture_pdf(source)
    original = source.read_bytes()
    assert "املحافظات والواليات" in copy_text(source)
    assert realsoft_pdf.repair_arabic_pdf(source, target) == 2
    assert "المحافظات والولايات" in copy_text(target)
    assert "2025" in copy_text(target)
    with pymupdf.open(source) as before, pymupdf.open(target) as after:
        assert before[0].get_pixmap().digest == after[0].get_pixmap().digest
    for path in (source, target):
        parsed = realsoft_pdf.extract_pdf_document(path)
        assert parsed["units"][0]["textContent"] == "المحافظات والولايات"
        assert parsed["needsVlmPages"] == []
    again = tmp_path / "again.pdf"
    assert realsoft_pdf.repair_arabic_pdf(target, again) == 0
    assert target.read_bytes() == again.read_bytes()
    assert source.read_bytes() == original


def test_local_parse_repairs_arabic_without_changing_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "arabic.pdf"
    fixture_pdf(source)
    original = source.read_bytes()
    parsed = realsoft_pdf.parse(source, tier="basic", ocr_mode="txt", image_analysis=False)
    assert "المحافظات والولايات" in parsed.markdown()
    restored = realsoft_pdf.ParseResult.from_json(parsed.to_json())
    (block,) = restored.search("المحافظات والولايات")
    assert block.original_text and block.original_text.strip() == "املحافظات والواليات"
    assert block.repaired_text == block.text == "المحافظات والولايات"
    assert block.normalized_text == "المحافظات والولايات"
    assert "املحافظات" not in restored.pre_ingest().to_json()
    assert source.read_bytes() == original


def test_existing_output_is_never_overwritten(tmp_path: Path) -> None:
    source = tmp_path / "source.pdf"
    fixture_pdf(source)
    with pytest.raises(FileExistsError):
        realsoft_pdf.repair_arabic_pdf(source, source)
    target = tmp_path / "target.pdf"
    target.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        realsoft_pdf.repair_arabic_pdf(source, target)
    assert target.read_bytes() == b"existing"


def test_long_glyphs_keep_all_letters_on_copy_and_reingestion(tmp_path: Path) -> None:
    source = tmp_path / "long-glyphs.pdf"
    target = tmp_path / "reader.pdf"
    fixture_pdf(source, ["ريال", " ", "لله", "ا"])  # noqa: RUF001
    assert "اهلل لاير" in copy_text(source)
    assert realsoft_pdf.repair_arabic_pdf(source, target) == 2
    assert "الله ريال" in copy_text(target)
    for path in (source, target):
        units = realsoft_pdf.extract_pdf_document(path)["units"]
        assert units[0]["textContent"] == "الله ريال"
    assert realsoft_pdf.repair_arabic_pdf(target, tmp_path / "again.pdf") == 0


def test_missing_tesseract_data_does_not_reject_pdf(tmp_path: Path, pdf_runtime_config: Callable[..., Path]) -> None:
    source = tmp_path / "scan.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.save(source)
    pdf_runtime_config(ocr={"tessdataDirectory": "missing", "revision": "test"})
    parsed = realsoft_pdf.extract_pdf_document(source)
    assert parsed["ok"]
    assert parsed["needsVlmPages"] == [1]
    assert parsed["units"] == []


def test_maps_only_exact_arabic_destinations_and_preserves_ranges_and_comments() -> None:
    original = b"""3 beginbfrange
<01> <02> [<06440627> <00310032>]
<03> <04> <06440627>
<05> <05> <06440627>
endbfrange
2 beginbfchar
% <01> <06440627>
<06440627> <0031>
<06> <00660069>
endbfchar"""
    result, count = _repair_cmap(original)
    assert count == 2
    assert b"[<FEFB> <00310032>]" in result
    assert b"<05> <05> <FEFB>" in result
    assert b"<03> <04> <06440627>" in result
    assert result.split(b"endbfrange")[1] == original.split(b"endbfrange")[1]
    assert _repair_cmap(result) == (result, 0)


def test_reconstructs_only_unambiguous_named_arabic_encodings() -> None:
    mapping = _named_mapping("[12/uni06440625/space/uni0628.init]", 12, 14)
    assert mapping
    converted, count = _repair_cmap(mapping)
    assert count == 1
    assert b"<0C> <FEF9>" in converted
    assert b"<0D> <0020>" in converted
    assert b"<0E> <0628>" in converted
    for names in ("[12/uni0628]", "[12/uni0628/unknown]", "[12/uni0628/uni0031]"):
        assert _named_mapping(names, 12, 13) is None


def test_encrypted_documents_are_not_exported(tmp_path: Path) -> None:
    source = tmp_path / "secure.pdf"
    output = tmp_path / "copy.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.save(source, encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="example")
    with pytest.raises(ValueError, match="encrypted"):
        realsoft_pdf.repair_arabic_pdf(source, output)
    assert not output.exists()
