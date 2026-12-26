"""Offline rendering of extracted pages, without re-running recognition."""

from __future__ import annotations

import base64
import hashlib
import io
import re
import unicodedata
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any, Iterator
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import pymupdf

from .arabic_copy import _repair, _unicode_map
from .formats import RAG_FORMATS, normalize_format
from .pdf import Block, Formula, Image, Page, ParseResult, Table
from .resources import message, ui

_REFLOW_HORIZONTAL_MARGIN = 36
_REFLOW_VERTICAL_MARGIN = 42
_MAX_REFLOW_PAGES_PER_SOURCE = 1000
_REGULAR_FONT_WEIGHT = 400
_BOLD_FONT_WEIGHT = 700
_OBFUSCATED_FONT_BYTES = 32
_ALT_TEXT_LIMIT = 500


def _blocks(page: Page) -> Iterator[Block]:
    for b in page.blocks:
        if b.role not in {"header", "footer", "page_number"}:
            yield b
    if not page.blocks and page.text:
        yield Block(page.page_idx + 1, "", None, page.text)


def _media(b: Block) -> bytes:
    return b.data if isinstance(b, (Image, Formula)) else b.preview if isinstance(b, Table) else b""


def _png(data: bytes) -> bytes:
    if data.startswith(b"\x89PNG"):
        return data
    from PIL import Image as Raster

    stream = io.BytesIO()
    with Raster.open(io.BytesIO(data)) as source:
        source.convert("RGB").save(stream, "PNG")
    return stream.getvalue()


def _pic(i: int, j: int) -> str:
    return f"images/p{i}-{j}.png"


def _semantic(page: Page, assets: dict[str, bytes], *, printing: bool = False) -> str:
    parts = []
    for j, b in enumerate(_blocks(page)):
        if isinstance(b, Table) and not (printing and b.preview):
            parts.append(b.html().replace("<br>", "<br/>"))
        elif _media(b):
            name = _pic(page.page_idx, j)
            assets[name] = _png(_media(b))
            parts.append(f'<p><img alt="{escape(b.kind)}" src="{name}"/></p>')
        else:
            tag = {"doc_title": "h1", "paragraph_title": "h2", "caption": "strong", "footnote": "small"}.get(
                b.role, "p"
            )
            direction = "rtl" if re.search(r"[\u0600-\u06ff]", b.text) else "ltr"
            content = b.inline_html(epub=not printing)
            parts.append(f'<{tag} dir="{direction}">{content}</{tag}>')
    return "".join(parts)


def _copy_map(pdf: pymupdf.Document) -> None:
    """Map the built-in Naskh shaping alternates back to their logical Unicode."""
    fonts = {row[0] for page in pdf for row in page.get_fonts() if "Naskh" in row[3]}
    for ref in fonts:
        font = pymupdf.Font(fontbuffer=pdf.extract_font(ref)[3])
        pairs = []
        for glyph in range(font.glyph_count):
            name = pymupdf.mupdf.fz_get_glyph_name2(font.this, glyph)
            codes = re.findall(r"uni([0-9A-Fa-f]{4})", name)
            if codes:
                value = unicodedata.normalize("NFKC", "".join(chr(int(c, 16)) for c in codes))
                pairs.append(f"<{glyph:04X}> <{value.encode('utf-16be').hex()}>")
        if pairs:
            cmap = pdf.get_new_xref()
            pdf.update_object(cmap, "<<>>")
            pdf.update_stream(cmap, _unicode_map(pairs, 4))
            pdf.xref_set_key(ref, "ToUnicode", f"{cmap} 0 R")


def _pdf(result: ParseResult, layout: str = "auto", source: str | Path | None = None) -> bytes:
    if layout not in {"auto", "original", "reflow"}:
        raise ValueError(message("error.invalid_pdf_layout"))
    if layout == "original" or (
        layout == "auto" and source and result.file_suffix == "pdf" and not result.page_sources
    ):
        if source is None or result.file_suffix != "pdf" or result.page_sources:
            raise ValueError(message("error.original_layout_needs_an_unsplit_pdf"))
        result.verify_source(source)
        with pymupdf.open(source) as pdf:
            if not pdf.is_pdf or pdf.needs_pass or len(pdf) != result.total_pages:
                raise ValueError(message("error.invalid_original_pdf"))
            if [p.page_idx for p in result.pages] != list(range(len(pdf))):
                pdf.select([p.page_idx for p in result.pages])
            _repair(pdf, 1, None, for_reader=True)
            return pdf.tobytes(garbage=3, deflate=True)
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    bounds = pymupdf.paper_rect("a4")
    frame = bounds + (_REFLOW_HORIZONTAL_MARGIN, _REFLOW_VERTICAL_MARGIN, -_REFLOW_HORIZONTAL_MARGIN, -_REFLOW_VERTICAL_MARGIN)
    css = "body{font-size:12pt;line-height:1.5}p{margin:0 0 10pt}img{max-width:500pt;max-height:720pt}table{border-collapse:collapse;width:100%;font-size:9pt}td{border:0.5pt solid #789;padding:3pt}"
    for page in result.pages:
        assets: dict[str, bytes] = {}
        content = _semantic(page, assets, printing=True)
        archive = pymupdf.Archive()
        for name, payload in assets.items():
            archive.add((payload, name))
        story = pymupdf.Story(
            html='<body dir="rtl">' + (content or "<p> </p>") + "</body>", user_css=css, archive=archive
        )
        for _ in range(_MAX_REFLOW_PAGES_PER_SOURCE):
            more, area = story.place(frame)
            if more and area[3] <= frame.y0:
                raise ValueError(message("error.content_exceeds_the_reflow_page_size"))
            device = writer.begin_page(bounds)
            story.draw(device)
            writer.end_page()
            if not more:
                break
        else:
            raise ValueError(message("error.reflow_exceeds_the_per_page_safety"))
    writer.close()
    with pymupdf.open(stream=buf.getvalue(), filetype="pdf") as pdf:
        _copy_map(pdf)
        return pdf.tobytes(garbage=4, deflate=True)


_FONT_FILES = ("Amiri-Regular.ttf", "Amiri-Bold.ttf")


def _font_data(name: str) -> bytes:
    from importlib.resources import files

    return files("s3dyeh").joinpath(name).read_bytes()


def _font_css(embedded: bool) -> str:
    rules = []
    for name, weight in zip(_FONT_FILES, (_REGULAR_FONT_WEIGHT, _BOLD_FONT_WEIGHT), strict=True):
        url = ("data:font/ttf;base64," + base64.b64encode(_font_data(name)).decode()) if embedded else "fonts/" + name
        rules.append(
            f'@font-face{{font-family:Amiri;src:url("{url}") format("truetype");font-weight:{weight};font-style:normal}}'
        )
    if embedded:
        rules.append("/*" + _font_data("OFL.txt").decode("utf8") + "*/")
    return "\n".join(rules)


def _word_fonts(doc: Any) -> None:
    from uuid import uuid4

    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.opc.packuri import PackURI
    from docx.opc.part import Part
    from docx.oxml.ns import qn
    from lxml import etree as xml

    part = doc.part.part_related_by(RT.FONT_TABLE)
    root = xml.fromstring(part.blob)
    font = xml.SubElement(root, qn("w:font"), {qn("w:name"): "Amiri"})
    xml.SubElement(font, qn("w:family"), {qn("w:val"): "roman"})
    for name, weight in zip(_FONT_FILES, ("Regular", "Bold"), strict=True):
        guid = uuid4()
        raw = bytearray(_font_data(name))
        for i in range(_OBFUSCATED_FONT_BYTES):
            raw[i] ^= guid.bytes[-1 - i % len(guid.bytes)]
        resource = Part(
            PackURI("/word/fonts/" + name.replace(".ttf", ".odttf")),
            "application/vnd.openxmlformats-officedocument.obfuscatedFont",
            bytes(raw),
            doc.part.package,
        )
        rid = part.relate_to(resource, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/font")
        xml.SubElement(
            font,
            qn("w:embed" + weight),
            {qn("r:id"): rid, qn("w:fontKey"): "{" + str(guid).upper() + "}", qn("w:subsetted"): "false"},
        )
    license_part = Part(PackURI("/word/fonts/OFL.txt"), "text/plain", _font_data("OFL.txt"), doc.part.package)
    part.relate_to(license_part, "urn:s3dyeh:font-license")
    part._blob = xml.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)
    fonts = doc.styles["Normal"].element.get_or_add_rPr().get_or_add_rFonts()
    for attr in ("ascii", "hAnsi", "cs"):
        fonts.set(qn("w:" + attr), "Amiri")
    xml.SubElement(doc.settings.element, qn("w:embedTrueTypeFonts"))


def _word(result: ParseResult) -> bytes:
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches

    def paragraph(p: Any, text: str, bold: bool = False, italic: bool = False) -> None:
        if re.search(r"[\u0600-\u06ff]", text):
            p._p.get_or_add_pPr().append(OxmlElement("w:bidi"))
        for snippet in re.split(r"([\u0600-\u06ff ]+)", text):
            if snippet:
                run = p.add_run(snippet)
                run.font.name = "Amiri"
                run._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:cs"), "Amiri")
                if bold:
                    run.bold = True
                    run.font.cs_bold = True
                if italic:
                    run.italic = True
                    run.font.cs_italic = True
                if re.search(r"[\u0600-\u06ff]", snippet):
                    run.font.rtl = True

    doc = Document()
    for i, page in enumerate(result.pages):
        if i:
            doc.add_page_break()
        for b in _blocks(page):
            if isinstance(b, Table) and b.cells:
                width = max(map(len, b.cells))
                table = doc.add_table(rows=len(b.cells), cols=width)
                table.style = "Table Grid"
                table._tbl.tblPr.append(OxmlElement("w:bidiVisual"))
                cells = table._cells
                for r, row in enumerate(b.cells):
                    if r < b.header_row_count:
                        table.rows[r]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
                    for c, text in enumerate(row):
                        style = b.cell_styles.get(f"{r},{c}", "")
                        paragraph(cells[r * width + c].paragraphs[0], text, "b" in style, "i" in style)
                for r, c, h, w in b.cell_spans:
                    if 0 <= r <= r + h - 1 < len(b.cells) and 0 <= c <= c + w - 1 < width and max(w, h) > 1:
                        cells[r * width + c].merge(cells[(r + h - 1) * width + c + w - 1])
            elif _media(b):
                image = doc.add_picture(io.BytesIO(_png(_media(b))))
                scale = min(1, Inches(6) / image.width, Inches(8) / image.height)
                image.width = int(image.width * scale)
                image.height = int(image.height * scale)
                image._inline.docPr.set("descr", b.text[:_ALT_TEXT_LIMIT] or b.kind)
            else:
                p = doc.add_paragraph(
                    style={"doc_title": "Title", "paragraph_title": "Heading 1", "caption": "Caption"}.get(b.role)
                )
                if b.runs:
                    for r in b.runs:
                        paragraph(p, r.text, r.bold, r.italic)
                else:
                    paragraph(p, b.text)
    doc.core_properties.language = "ar"
    stream = io.BytesIO()
    _word_fonts(doc)
    doc.save(stream)
    return stream.getvalue()


def _epub(result: ParseResult) -> bytes:
    out = io.BytesIO()
    manifest = ['<item id="nav" href="nav.xhtml" properties="nav" media-type="application/xhtml+xml"/>']
    spine = []
    nav = []
    assets: dict[str, bytes] = {}

    def xhtml(title: str, body: str) -> str:
        return f'<?xml version="1.0" encoding="UTF-8"?><html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="ar" dir="rtl"><head><title>{title}</title><style>{_font_css(False)}body{{font-family:Amiri,serif}}img{{max-width:100%}}table{{border-collapse:collapse}}td{{border:1px solid;padding:.3em}}</style></head><body>{body}</body></html>'

    with ZipFile(out, "w", ZIP_DEFLATED) as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=ZIP_STORED)
        for i, name in enumerate(_FONT_FILES):
            z.writestr("fonts/" + name, _font_data(name))
            manifest.append(f'<item id="font{i}" href="fonts/{name}" media-type="font/ttf"/>')
        z.writestr("license.xhtml", xhtml(ui("ui.font_license"), "<pre>" + escape(_font_data("OFL.txt").decode()) + "</pre>"))
        manifest.append('<item id="license" href="license.xhtml" media-type="application/xhtml+xml"/>')
        z.writestr(
            "META-INF/container.xml",
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        for page in result.pages:
            key = f"p{page.page_idx + 1}"
            title = f"{ui('ui.page')} {page.page_idx + 1}"
            manifest.append(f'<item id="{key}" href="{key}.xhtml" media-type="application/xhtml+xml"/>')
            spine.append(f'<itemref idref="{key}"/>')
            nav.append(f'<li><a href="{key}.xhtml">{title}</a></li>')
            z.writestr(key + ".xhtml", xhtml(title, _semantic(page, assets)))
        for i, (name, data) in enumerate(assets.items()):
            manifest.append(f'<item id="img{i}" href="{name}" media-type="image/png"/>')
            z.writestr(name, data)
        z.writestr("nav.xhtml", xhtml(ui("ui.contents"), '<nav epub:type="toc"><ol>' + "".join(nav) + "</ol></nav>"))
        uid = result.document_id or hashlib.sha256(result.markdown().encode()).hexdigest()
        z.writestr(
            "content.opf",
            f"""<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id" xml:lang="ar">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:identifier id="id">urn:sha256:{uid}</dc:identifier><dc:title>{ui('ui.extracted_book')}</dc:title><dc:language>ar</dc:language><meta property="dcterms:modified">{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}</meta></metadata>
<manifest>{"".join(manifest)}</manifest><spine page-progression-direction="rtl">{"".join(spine)}</spine></package>""",
        )
    return out.getvalue()


def _latex(result: ParseResult) -> str:
    def safe(text: str) -> str:
        special = {"\\": r"\textbackslash{}", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"}
        return "".join(special.get(c, "\\" + c if c in "#$%&_{}" else c) for c in text)

    parts = [
        r"""\documentclass{article}
\usepackage{fontspec,graphicx,longtable}
\usepackage{polyglossia}
\setmainlanguage{arabic}
\setotherlanguage{english}
\newfontfamily\arabicfont[Script=Arabic]{Amiri}
\begin{document}"""
    ]
    for i, page in enumerate(result.pages):
        if i:
            parts.append(r"\clearpage")
        for b in _blocks(page):
            if isinstance(b, Table) and b.cells:
                cols = max(map(len, b.cells))
                parts.append(r"\begin{longtable}{" + "r" * cols + "}")
                parts.extend(" & ".join(map(safe, row)) + r" \\" for row in b.cells)
                parts.append(r"\end{longtable}")
            elif _media(b) and re.fullmatch(r"[A-Za-z0-9_.-]+", b.filename):
                parts.append(r"\includegraphics[width=\linewidth,keepaspectratio]{images/" + b.filename + "}")
            elif b.role in {"doc_title", "paragraph_title"}:
                parts.append(r"\section*{" + safe(b.text) + "}")
            else:
                parts.append(safe(b.text))
    return "\n\n".join([*parts, r"\end{document}"])


def _zip(result: ParseResult, latex: bool = False) -> bytes:
    buf = io.BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        referenced = {"images/" + b.filename for b in [*result.images, *result.formulas] if b.data}

        class Writer:
            def write(self, path: str, data: bytes) -> None:
                if not latex or path in referenced:
                    z.writestr(path, data)

        result.save(Writer())
        if latex:
            for name in (*_FONT_FILES, "OFL.txt"):
                z.writestr("fonts/" + name, _font_data(name))
            z.writestr(
                "book.tex",
                _latex(result).replace(
                    "[Script=Arabic]{Amiri}", "[Script=Arabic,Path=fonts/,BoldFont=Amiri-Bold.ttf]{Amiri-Regular.ttf}"
                ),
            )
    return buf.getvalue()


def _html(result: ParseResult) -> str:
    paths = {}

    class Writer:
        def write(self, path: str, data: bytes) -> None:
            if path.startswith(("charts/", "images/", "tables/")):
                mime = (
                    "image/png"
                    if path.endswith(".png")
                    else "image/jpeg"
                    if path.endswith((".jpeg", ".jpg"))
                    else "application/json"
                    if path.endswith(".json")
                    else "text/csv"
                )
                paths[escape(path)] = "data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")

    result.save(Writer())
    return re.sub(r'(src|href)="([^"]+)"', lambda m: m[1] + '="' + paths.get(m[2], m[2]) + '"', result.html())


def render(result: ParseResult, target: str, **options: Any) -> Any:
    """Render a single format. Use zip for a complete portable bundle."""
    key = normalize_format(target)
    if key in {"md", "markdown"}:
        return result.markdown(**options)
    if key == "metadata_md":
        return result.metadata_markdown()
    if key in {"json", "middle_json"}:
        return result.to_dict()
    if key == "structured_content":
        return result.structured_content(**options)
    if key == "pre_ingestion_clean":
        return result.pre_ingest(**options).retrieval_dict()
    if key == "pre_ingestion":
        return result.pre_ingest(**options).to_dict()
    if key in RAG_FORMATS:
        settings = {
            k: options.pop(k)
            for k in ("title", "source_name", "separator", "detailed", "include_review", "chunking") if k in options
        }
        if key == "rag_md_review":
            settings["include_review"] = True
        return result.pre_ingest(**options).rag_markdown(**settings)
    if key == "content_list_v2":
        return result.content_list()
    if key == "content_list":
        return [b.to_dict() for p in result.pages for b in p.blocks]
    if key == "html":
        return _html(result)
    if key == "docx":
        return _word(result)
    if key == "epub":
        return _epub(result)
    if key == "latex":
        return _latex(result)
    if key in {"zip", "latex_zip"}:
        return _zip(result, key == "latex_zip")
    if key == "pdf":
        from .engine import _pdf_lock

        with _pdf_lock:
            return _pdf(result, **options)
    raise ValueError(message("error.unknown_render_target_target", target=target))
