from __future__ import annotations

import base64
import io
import json
import sys
import time
from email.message import EmailMessage
from pathlib import Path
from zipfile import ZipFile

import pymupdf
import pytest
from PIL import Image

from s3dyeh import ParseResult, parse, parse_many
from s3dyeh.__main__ import main

TITLE = "المحافظات والولايات"


def _archive(**parts: str) -> bytes:
    stream = io.BytesIO()
    with ZipFile(stream, "w") as z:
        for name, value in parts.items():
            z.writestr(name, value)
    return stream.getvalue()


def _img() -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (40, 26), "navy").save(stream, "PNG")
    return stream.getvalue()


def _html() -> bytes:
    return f"""<h1>{TITLE}</h1><script>alert(1)</script><p>عمان <em>٢٠٢٥</em></p>
    <img src="data:image/png;base64,{base64.b64encode(_img()).decode()}">
    <img src="https://invalid.example/data.jpg"><table><tr><th colspan="2">السنة</th></tr>
    <tr><td>2024</td><td>2025</td></tr></table>""".encode()


def test_formats_and_archive_roundtrips(tmp_path: Path) -> None:
    d = parse(io.BytesIO(_html()), file_suffix=".html")
    assert len(d.images) == 1 and d.tables[0].cell_spans == [[0, 0, 1, 2]]
    assert "alert" not in d.markdown()
    assert "data:image/png;base64" in d.render("html")
    for fmt in ("docx", "epub"):
        x = d.render(fmt)
        with ZipFile(io.BytesIO(x)) as z:
            assert not z.testzip()
            if fmt == "docx":
                assert b"w:bidi" in z.read("word/document.xml")
            else:
                assert z.namelist()[0] == "mimetype"
        copy = parse(x, file_suffix=fmt)
        assert TITLE in copy.markdown() and copy.tables[0].cells == d.tables[0].cells
        assert copy.tables[0].cell_spans == [[0, 0, 1, 2]]
        assert len(copy.images) == 1
    with pymupdf.open(stream=d.render("pdf"), filetype="pdf") as file:
        assert TITLE in file[0].get_text()
        assert file[0].get_images()
    assert d.render("content_list") == d.render("content_list_v2")[0]
    assert d.render("structured_content")["metadata"]["file_suffix"] == "html"
    assert TITLE in d.render("latex")
    assert "book.tex" in ZipFile(io.BytesIO(d.render("latex_zip"))).namelist()
    with pytest.raises(ValueError, match="Missing image"):
        ParseResult.from_dict(d.to_dict())
    assert d == ParseResult.from_dict(json.loads(d.to_json()), {"images/" + d.images[0].filename: d.images[0].data})
    assert d == ParseResult.from_zip(d.render("zip"))
    tmp_path = tmp_path / "saved"
    d.save(tmp_path)
    assert ParseResult.load(tmp_path) == d


def test_local_mime_and_internal_images() -> None:
    msg = EmailMessage()
    msg.set_content(f'<p>{TITLE}</p><img src="cid:figure">', subtype="html")
    msg.add_related(_img(), maintype="image", subtype="png", cid="<figure>")
    d = parse(msg.as_bytes(), file_suffix="mht")
    assert d.pages[0].text == TITLE and len(d.images) == 1


def test_sheets_and_slides() -> None:
    from openpyxl import Workbook
    from pptx import Presentation
    from pptx.util import Inches

    book = Workbook()
    sheet = book.active
    sheet.title = TITLE
    sheet.append(["أ", "ب"])
    sheet.append([1, "=1+1"])
    sheet.merge_cells("A1:B1")
    book.create_sheet("ملحق").append(["العام"])
    stream = io.BytesIO()
    book.save(stream)
    d = parse(stream.getvalue(), file_suffix="xlsx")
    assert d.pages[0].outline == (TITLE,) and d.tables[0].cell_spans == [[0, 0, 1, 2]]
    assert d.tables[0].cells[1] == ["1", "=1+1"]
    deck = Presentation()
    for i in range(2):
        slide = deck.slides.add_slide(deck.slide_layouts[5])
        slide.shapes.title.text = TITLE + str(i)
        table = slide.shapes.add_table(2, 2, 0, Inches(2), Inches(5), Inches(2)).table
        table.cell(0, 0).text = "بيان"
    stream = io.BytesIO()
    deck.save(stream)
    d = parse(stream.getvalue(), file_suffix="pptx", page_range="r1")
    assert d.pages[0].page_idx == 1 and d.pages[0].text.startswith(TITLE + "1") and len(d.tables) == 1


def test_office_archives_logical_order() -> None:
    for suffix in ["odt", "ods", "odp"]:
        xml = f'<doc><page name="A"><p>{TITLE}</p><table name="B"><table-row><table-cell><p>{TITLE}</p></table-cell></table-row></table></page></doc>'
        d = parse(_archive(**{"content.xml": xml}), file_suffix=suffix)
        assert d.tables[0].cells == [[TITLE]]
    ofd = {
        "OFD.xml": "<OFD><DocRoot>Doc/Document.xml</DocRoot></OFD>",
        "Doc/Document.xml": '<Document><Pages><Page BaseLoc="p.xml"/></Pages></Document>',
        "Doc/p.xml": f"<Page><TextObject><TextCode>{TITLE}</TextCode></TextObject></Page>",
    }
    assert parse(_archive(**ofd), file_suffix="ofd").markdown() == TITLE


def test_text_inputs_and_limits() -> None:
    for fmt, delimiter in [("csv", ","), ("tsv", "\t")]:
        for codec in ["utf-8-sig", "cp1256", "utf-16"]:
            d = parse((TITLE + delimiter + "عام\nعمان" + delimiter + "2025").encode(codec), file_suffix=fmt)
            assert d.tables[0].cells[0] == [TITLE, "عام"]
    with pytest.raises(ValueError):
        parse(b'<table><tr><td colspan="999999999">x</td></tr></table>', file_suffix="html")
    with pytest.raises(ValueError):
        parse(b"invalid", file_suffix="../pdf")
    d = parse((TITLE + "\fنهاية").encode(), file_suffix="txt")
    item = d.window(query=TITLE, limit=5)
    first = item["blocks"][0]
    rest = d.window(query=TITLE, offset=item["next_offset"])
    assert first["text"] + rest["blocks"][0]["text"] == TITLE
    assert d.window(locator=first["citation"])["blocks"][0]["text"] == TITLE
    assert len(d.window(page=1, context=1)["blocks"]) == 2
    with pytest.raises(ValueError):
        parse(b"other", file_suffix="txt").window(locator=first["citation"])


def test_physical_splits_and_crops(tmp_path: Path) -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=230, height=1500)
        for i in range(14):
            page.insert_text((10, i * 100 + 20), f"part {i:02}")
        source = tmp_path / "long.pdf"
        doc.save(source)
    normal = parse(source, ocr_mode="txt")
    assert len(normal.pages) == 1
    with pymupdf.open(stream=normal.render("pdf", layout="original", source=source), filetype="pdf") as original:
        assert original[0].rect.height == 1500
    result = parse(source.read_bytes(), split_long_pages=True, ocr_mode="txt")
    assert len(result.pages) == 4 and len(result.page_sources) == 4
    for i in range(14):
        assert result.markdown().count(f"part {i:02}") == 1
    assert result.window(page=3)["blocks"][0]["source_page"] == 1
    assert result.crop(source, result.window(page=3)["blocks"][0]["citation"]).startswith(b"\x89PNG")
    assert result.crop(source, "page:3").startswith(b"\x89PNG")
    other = tmp_path / "diff.pdf"
    other.write_bytes(b"other")
    with pytest.raises(ValueError, match="differs"):
        result.crop(other, "page:3")


def test_jobs_cli_and_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = tmp_path / "1.csv", tmp_path / "2.docx"
    a.write_text(TITLE, "utf8")
    b.write_bytes(b"invalid")
    results = list(parse_many([b, a]))
    assert isinstance(results[0][1], Exception) and isinstance(results[1][1], ParseResult)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["s3dyeh", "parse", str(a), str(b), str(out)])
    with pytest.raises(SystemExit):
        main()
    report = json.loads(capsys.readouterr().out)
    assert [d["ok"] for d in report["documents"]] == [True, False]
    target = tmp_path / "book.epub"
    monkeypatch.setattr(sys, "argv", ["s3dyeh", "convert", report["documents"][0]["output"], str(target)])
    main()
    assert TITLE in parse(target).markdown()


def test_loopback_service() -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from s3dyeh.server import create_app

    with TestClient(create_app(max_bytes=1024)) as client:
        headers = {"Content-Type": "application/octet-stream"}
        html = client.get("/").text
        assert 'dir="rtl"' in html and "<title>S3dyeh PDF | قارئ المستندات</title>" in html
        assert client.app.title == "S3dyeh PDF"
        assert client.post("/parse?suffix=csv", content=b"a" * 1025, headers=headers).status_code == 413
        assert client.post("/parse?suffix=csv", content=b"a").status_code == 415
        response = client.post("/parse?suffix=csv", headers=headers, content=TITLE.encode())
        assert ParseResult.from_zip(response.content).tables[0].cells == [[TITLE]]
        key = client.post("/tasks?suffix=txt", headers=headers, content=TITLE.encode()).json()["id"]
        url = "/tasks/" + key
        for _ in range(100):
            if client.get(url).json()["state"] == "ready":
                break
            time.sleep(0.01)
        assert client.get(url + "/read").json()["blocks"][0]["text"] == TITLE
        assert client.get(url + "/result?format=markdown").text == TITLE
        assert client.delete(url).status_code == 200 and client.get(url).status_code == 404


def test_loopback_reports_progress_before_extraction_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from threading import Event
    from typing import Any

    from fastapi.testclient import TestClient

    from s3dyeh.server import DocumentParser, create_app

    reported, finish = Event(), Event()
    original = DocumentParser.parse

    def paused(parser: DocumentParser, source: bytes, **options: Any) -> ParseResult:
        options["on_progress"](1, 2)
        reported.set()
        assert finish.wait(5)
        return original(parser, source, **options)

    monkeypatch.setattr(DocumentParser, "parse", paused)
    with TestClient(create_app()) as client:
        headers = {"Content-Type": "application/octet-stream"}

        def submit() -> str:
            return "/tasks/" + client.post("/tasks?suffix=txt", headers=headers, content=b"report").json()["id"]

        try:
            running = submit()
            assert reported.wait(5)
            queued = submit()
            assert client.get(running).json() == {"state": "running", "progress": {"completed": 1, "total": 2}}
            assert client.get(queued).json() == {"state": "queued", "progress": {"completed": 0, "total": None}}
            assert client.delete(queued).is_success
        finally:
            finish.set()
        for _ in range(100):
            status = client.get(running).json()
            if status["state"] == "ready":
                break
            time.sleep(0.01)
        assert status["state"] == "ready"
        assert status["progress"] == {"completed": status["pages"], "total": status["pages"]}


def test_legacy() -> None:
    pytest.importorskip("striprtf")
    xlwt = pytest.importorskip("xlwt")
    d = parse(rb"{\rtf1\ansi\ansicpg1256 \u1605?\u1589?\u1585?}", file_suffix="rtf")
    assert "مصر" in d.markdown()
    stream = io.BytesIO()
    wb = xlwt.Workbook()
    sheet = wb.add_sheet("sheet")
    sheet.write(0, 0, TITLE)
    wb.save(stream)
    assert parse(stream.getvalue(), file_suffix="xls").tables[0].cells == [[TITLE]]


def test_index_watch_search_and_forget(tmp_path: Path) -> None:
    from s3dyeh import Library

    directory = tmp_path / "input"
    directory.mkdir()
    src = directory / "book.txt"
    src.write_text("المُحافظات والولايات ٢٠٢٥", "utf8")
    library = Library(tmp_path / "books.sqlite")
    scan = list(library.scan(directory))
    assert scan[0]["ok"] and not scan[0]["cached"]
    assert library.index(src)["cached"]
    item = library.search("المحافظات والولايات 2025")[0]
    result = library.get(item["citation"])
    assert result.window(locator=item["citation"])["blocks"][0]["text"] == src.read_text("utf8")
    assert library.forget(scan[0]["ref"])
    assert src.exists() and not library.search("المحافظات") and not library.documents()


def test_multi_frame_images_and_optional_layout(tmp_path: Path) -> None:
    stream = io.BytesIO()
    Image.new("RGB", (120, 80), "orange").save(
        stream, format="TIFF", save_all=True, append_images=[Image.new("RGB", (120, 80), "blue")]
    )
    result = parse(stream.getvalue(), file_suffix="tiff", ocr_mode="txt")
    assert len(result.pages) == 2
    from unittest.mock import Mock

    from s3dyeh.layout import Layout, Region

    model = object.__new__(Layout)
    part = Region("chart", pymupdf.Rect(10, 10, 90, 90), 0.9)
    model.regions = Mock(side_effect=[[], [part], [part], [], []])
    with pymupdf.open() as pdf:
        assert model.detailed(pdf.new_page()) == [part]
    assert model.regions.call_count == 5


def test_session_and_json() -> None:
    from s3dyeh import DocumentParser

    with DocumentParser(file_suffix="txt") as parser:
        a, b = parser.parse_batch([TITLE.encode(), b"second"])
        assert ParseResult.from_json(a.to_json()) == a
        assert b.markdown() == "second"
    with pytest.raises(RuntimeError):
        parser.parse(b"closed")


def test_binary_record_decoders(monkeypatch: pytest.MonkeyPatch) -> None:
    olefile = pytest.importorskip("olefile")
    import struct
    from unittest.mock import MagicMock

    def stream(name: str) -> io.BytesIO:
        return io.BytesIO(streams[name])

    ole = MagicMock()
    ole.return_value.__enter__.return_value.openstream.side_effect = stream
    monkeypatch.setattr(olefile, "OleFileIO", ole)
    raw = TITLE.encode("utf-16le")
    record = struct.pack("<HHI", 0, 4000, len(raw)) + raw
    streams = {"PowerPoint Document": struct.pack("<HHI", 15, 1006, len(record)) + record}
    assert parse(b"payload", file_suffix="ppt").markdown() == TITLE
    pieces = struct.pack("<BIIIHIH", 2, 16, 0, len(TITLE), 0, 512, 0)
    word = bytearray(512)
    struct.pack_into("<I", word, 76, len(TITLE))
    struct.pack_into("<II", word, 418, 0, len(pieces))
    streams = {"WordDocument": bytes(word) + raw, "0Table": pieces}
    assert parse(b"payload", file_suffix="doc").markdown() == TITLE


def test_accelerators_are_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime

    from s3dyeh.runtime import diagnostics

    cfg = tmp_path / "config.json"
    monkeypatch.setattr(
        onnxruntime, "get_available_providers", lambda: ["CPUExecutionProvider", "CUDAExecutionProvider"]
    )
    assert diagnostics()["onnx_selected"] == ["CPUExecutionProvider"]
    cfg.write_text(json.dumps({"version": 1, "local": {"onnxProvider": "auto"}}))
    assert diagnostics(cfg)["onnx_selected"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    cfg.write_text(json.dumps({"version": 1, "local": {"onnxProvider": "DmlExecutionProvider"}}))
    with pytest.raises(ValueError, match="Unavailable"):
        diagnostics(cfg)


def test_client_contract_and_source_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from typing import Any

    from fastapi.testclient import TestClient

    from s3dyeh import Client
    from s3dyeh.server import create_app

    with pytest.raises(ValueError):
        Client("http://example.org")
    with pytest.raises(ValueError):
        Client().status("../doc")
    with pymupdf.open() as pdf:
        pdf.new_page(width=400, height=500).insert_text((30, 40), "Sample content\nPublished: October 2025")
        data = pdf.tobytes()
    sdk = Client()
    with TestClient(create_app()) as transport:

        def call(method: str, path: str, body: bytes | None = None, **params: Any) -> bytes:
            response = transport.request(
                method, path, params={key: value for key, value in params.items() if value is not None},
                content=body, headers={"Content-Type": "application/octet-stream"},
            )
            assert response.is_success, response.text[:200]
            return response.content

        monkeypatch.setattr(sdk, "_request", call)
        key = sdk.submit(data, file_name="تقرير.pdf", ocr_mode="txt")
        assert sdk.wait(key, interval=0.01)["pages"] == 1
        entry = sdk.read(key, page=1)["blocks"][0]
        assert sdk.image(key, entry["citation"]).startswith(b"\x89PNG")
        result = sdk.result(key)
        assert "Sample" in result.pages[0].text
        assert result.metadata()["file_name"] == "تقرير.pdf"
        assert result.metadata()["file_size_bytes"] == len(data)
        assert sdk.download(key, "metadata_md").decode("utf-8") == result.metadata_markdown()
        assert "publication_date" not in result.metadata()["publication"]
        assert sdk.metadata(key, nodes=("dates",), ocr=False)["publication"]["publication_date"]["source_page"] == 1
        assert "**Published** October 2025 · source p. 1" in sdk.metadata(key, ocr=False, markdown=True)
        assert "publication_date" not in sdk.result(key).metadata()["publication"]
        assert transport.post(f"/tasks/{key}/metadata?nodes=unknown").status_code == 422
        with pymupdf.open(stream=sdk.download(key, "pdf", layout="original"), filetype="pdf") as original:
            assert original[0].rect.width == 400
        sdk.remove(key)
        assert transport.get("/tasks/" + key + "/image?locator=page:1").status_code == 404


def test_client_query_and_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from unittest.mock import Mock

    from s3dyeh import Client

    request = Mock()
    reply = request.return_value.getresponse.return_value
    reply.status = 200
    reply.read.return_value = b'{"id":"ok"}'
    monkeypatch.setattr(http.client, "HTTPSConnection", request)
    client = Client("https://example.org/api", token="abc")
    assert client.submit(b"test", suffix="txt") == "ok"
    verb, path, data, headers = request.return_value.request.call_args.args
    assert verb == "POST" and path.startswith("/api/tasks?") and data == b"test"
    assert headers["Authorization"] == "Bearer abc"
    reply.status = 307
    with pytest.raises(RuntimeError, match="307"):
        client.status("ok")


def test_epub_links_and_inline_styles() -> None:
    files = {
        "META-INF/container.xml": '<container><rootfile full-path="OPS/pkg.opf"/></container>',
        "OPS/pkg.opf": '<package><manifest><item id="a" href="chapters/a.xhtml"/><item id="b" href="b.xhtml"/></manifest><spine><itemref idref="a"/><itemref idref="b"/></spine></package>',
        "OPS/chapters/a.xhtml": '<p>  <a href="../b.xhtml#x"><strong>الفهرس</strong></a> <a href="javascript:bad()">إغلاق</a> </p>',
        "OPS/b.xhtml": '<h2 id="x"><em>الفصل الأول</em></h2>',
    }
    d = parse(_archive(**files), file_suffix="epub")
    link = d.pages[0].blocks[0].runs[0]
    assert link.bold and link.text == "الفهرس"
    assert d.pages[1].blocks[0].runs[0].italic
    assert d.pages[1].blocks[0].anchors == (link.target,)
    assert 'href="#' + link.target + '"' in d.html()
    assert "javascript:" not in d.html()
    copy = parse(d.render("epub"), file_suffix="epub")
    assert copy.pages[0].blocks[0].runs[0].target in copy.pages[1].blocks[0].anchors
    assert ParseResult.from_zip(d.render("zip")) == d
    docx = parse(d.render("docx"), file_suffix="docx")
    assert docx.pages[0].blocks[0].runs[0].bold
    assert docx.pages[1].blocks[0].runs[0].italic


def test_native_style_runs_and_adaptive_layout() -> None:
    from s3dyeh import Page, Table
    from s3dyeh.book import native_styles
    from s3dyeh.engine import _needs_layout

    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((100, 100), "Bold", fontname="hebo")
        page.insert_text((100, 200), "Italic", fontname="heit")
        data = doc.tobytes()
        units = [{"locatorJson": {"bbox": [90, 80, 160, 104]}, "textContent": "Bold"}]
        assert not _needs_layout(page, "extracted", units)
        assert _needs_layout(page, "ocr_extracted", units)
        assert _needs_layout(
            page, "extracted", units + [{"locatorJson": {"bbox": [200, 80, 300, 105]}, "textContent": "Column"}]
        )
        table = Table(1, "tbl", (90, 80, 180, 230), "Bold | Italic", [["Bold", "Italic"]], 1, [], "table.csv")
        styled = native_styles(page, Page(0, "", "extracted", [table])).tables[0]
        assert styled.cell_styles == {"0,0": "b", "0,1": "i"}
        assert "<strong>Bold</strong>" in styled.html()
    result = parse(data, ocr_mode="txt", preserve_styles=True, layout_pages="auto")
    runs = [r for b in result.pages[0].blocks for r in b.runs]
    assert any(r.bold and r.text == "Bold" for r in runs)
    assert any(r.italic and r.text == "Italic" for r in runs)
    assert result.markdown() == parse(data, ocr_mode="txt").markdown()
    assert ParseResult.from_zip(result.render("zip")).to_dict() == result.to_dict()


def test_embedded_fonts_are_recoverable() -> None:
    from importlib.resources import files
    from uuid import UUID

    from lxml import etree as et

    d = parse(TITLE.encode(), file_suffix="txt")
    page = d.render("html")
    for weight in ("Regular", "Bold"):
        name = "Amiri-" + weight + ".ttf"
        font = files("s3dyeh").joinpath(name).read_bytes()
        assert base64.b64encode(font).decode() in page
        for fmt in ("epub", "latex_zip"):
            with ZipFile(io.BytesIO(d.render(fmt))) as z:
                assert z.read("fonts/" + name) == font
        with ZipFile(io.BytesIO(d.render("docx"))) as z:
            table = et.fromstring(z.read("word/fontTable.xml"))
            entry = table.find(".//{*}embed" + weight)
            assert entry is not None
            key = UUID(next(v for k, v in entry.attrib.items() if k.endswith("}fontKey"))).bytes[::-1]
            buf = bytearray(z.read("word/fonts/" + name.replace(".ttf", ".odttf")))
            for i in range(32):
                buf[i] ^= key[i % 16]
            assert bytes(buf) == font
            assert b"Amiri" in z.read("word/fonts/OFL.txt")
            assert b'cs="Amiri"' in z.read("word/document.xml")


def test_native_headings_and_blank_pages() -> None:
    from s3dyeh.engine import _page_result
    from s3dyeh.layout import Region

    with pymupdf.open() as doc:
        page = doc.new_page()
        rect = pymupdf.Rect(10, 20, 440, 260)
        assert _page_result(page, [], "needs_ocr", True, []).status == "blank"
        assert _page_result(page, [], "needs_ocr", True, [Region("text", page.rect, 0.51)]).status == "blank"
        unit = {
            "locatorJson": {"bbox": list(rect)},
            "locator": "section",
            "extractionMethod": "native",
            "textContent": "الفصـل الثاني المناخ",
        }
        chapter = _page_result(page, [unit], "extracted", True, [Region("chart", rect, 0.94)])
        assert len(chapter.images) == 1 and chapter.images[0].role != "chart"
        assert "المناخ" in chapter.markdown()
        for label in ["إنتاج وصادرات النفط الخام", "(2018=100)"]:
            title = _page_result(
                page, [dict(unit, textContent=label)], "extracted", True, [Region("display_formula", rect, 0.93)]
            )
            assert title.blocks[0].kind == "text" and title.text == label
        page.insert_text((30, 90), "Nonempty")
        assert _page_result(page, [], "needs_ocr", True, []).status == "needs_ocr"
