from pathlib import Path

import pymupdf
import pytest

from s3dyeh import enrich_metadata, parse
from s3dyeh.extract import extract_pdf
from s3dyeh.tables import _display_words

_UNICODE_MAP = b"""+/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo <</Registry(Adobe)/Ordering(UCS)/Supplement 0>> def
/CMapName /Adobe-Identity-UCS def
/CMapType 2 def
1 begincodespacerange
<00> <FF>
endcodespacerange
10 beginbfchar
<41> <0639>
<42> <06440627>
<43> <0642>
<45> <0631>
<46> <0647>
<47> <0634>
<48> <06440623>
<49> <0627>
<4B> <0644>
<4C> <0627>
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end
end
"""


def _apply_unicode_map(document: pymupdf.Document, page: pymupdf.Page) -> None:
    (font,) = page.get_fonts()
    mapping = document.get_new_xref()
    document.update_object(mapping, "<<>>")
    document.update_stream(mapping, _UNICODE_MAP)
    document.xref_set_key(font[0], "ToUnicode", f"{mapping} 0 R")


@pytest.mark.parametrize("rotation", [0, 90, 270])
def test_extract_pdf_restores_source_ligatures_without_changing_separate_letters(tmp_path: Path, rotation: int) -> None:
    path = tmp_path / "native-arabic-ligatures.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        # The PDF maps one glyph to multiple Unicode characters for each
        # ligature. The same letters on the third line use individual glyphs.
        for index, text in enumerate(("ABC", "EFGHI", "AKLC", "2023")):
            page.insert_text((200 + index * 30, 200 + index * 30), text, rotate=rotation)
        _apply_unicode_map(document, page)
        native_blocks = page.get_text("blocks", sort=True)
        assert [block[4].strip() for block in native_blocks] == ["قالع", "األشهر", "قالع", "2023"]
        assert [word.text for word in _display_words(page, (0, 0))] == [
            "قلاع",
            "الأشهر",
            "قالع",
            "2023",
        ]
        document.save(path)

    units = extract_pdf(path)["units"]

    assert [unit["textContent"] for unit in units] == ["قلاع", "الأشهر", "قالع", "2023"]
    assert [unit["locatorJson"]["bbox"] for unit in units] == [list(block[:4]) for block in native_blocks]


def test_cover_metadata_restores_real_ligatures_and_keeps_independent_letters() -> None:
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((80, 200), "EFGHI ABC", fontsize=30)
        page.insert_text((80, 240), "AKLC", fontsize=25)
        page.insert_text((80, 300), "2023")
        _apply_unicode_map(document, page)
        data = document.tobytes()

    extraction = parse(data, tier="flash", ocr_mode="txt", auto_models=False)
    enriched = enrich_metadata(extraction, data, nodes=("identity",), ocr=False)
    title = enriched.metadata()["publication"]["title"]
    assert title["value"] == "قلاع الأشهر قالع"
    assert title["source_page"] == 1
    assert enriched.metadata_markdown().splitlines()[0] == "# قلاع الأشهر قالع"
