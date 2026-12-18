"""Local structured document readers. No external links or macros are executed."""

from __future__ import annotations

import base64
import csv
import email
import hashlib
import io
import posixpath
import re
import struct
from dataclasses import replace
from email import policy
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urljoin
from zipfile import BadZipFile, ZipFile

from lxml import etree as et
from lxml import html
from PIL import Image as Raster
from PIL import ImageOps

from . import defaults
from .pdf import Block, Image, Page, Table, TextRun
from .resources import VOCABULARY, message

_EMU_PER_POINT = 12700
_FRAGMENT_HASH_LENGTH = 16
_MAX_SLIDE_DEPTH = 60
_SLIDE_RECORD = 1006
_CONTAINER_VERSION_MASK = 15
_UNICODE_TEXT_ATOM = 4000
_BYTE_TEXT_ATOM = 4008
_WORD_FLAGS_OFFSET = 10
_WORD_TABLE_FLAG = 512
_WORD_CLX_OFFSET = 418
_WORD_TEXT_LENGTH_OFFSET = 76

FORMATS = frozenset(
    "doc docx ppt pptx xls xlsx rtf odt ods odp epub ofd html htm shtml mhtml mht csv tsv txt md".split()
)
_MAX_CELLS = 2_000_000


def _decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1256")


def _text(node: Any) -> str:
    return "".join(node.itertext()).strip()


def _tag(node: Any) -> str:
    return node.tag.split("}")[-1] if isinstance(node.tag, str) else ""


def _attr(node: Any, name: str, default: str = "") -> str:
    return next((v for k, v in node.attrib.items() if k.split("}")[-1] == name), default)


def _xml(data: bytes) -> Any:
    return et.fromstring(data, parser=et.XMLParser(resolve_entities=False, no_network=True, load_dtd=False))


def _bound(rows: int, cols: int) -> None:
    if rows < 1 or cols < 1 or rows * cols > _MAX_CELLS:
        raise ValueError(message("error.table_dimensions_outside_the_supported_range"))


class _Builder:
    def __init__(self, images: bool) -> None:
        self.images = images
        self.pages: list[Page] = []

    def page(self, title: str = "", width: float = 0, height: float = 0) -> None:
        self.pages.append(Page(len(self.pages), "", "extracted", [], width, height, outline=(title,) if title else ()))

    def fields(self, text: str) -> tuple[int, str, None, str]:
        n = len(self.pages)
        return n, f"page:{n}:block:{len(self.pages[-1].blocks) + 1}", None, text

    def text(self, text: str, role: str = "") -> None:
        if text.strip():
            self.pages[-1].blocks.append(Block(*self.fields(text.strip()), role=role))

    def rich_text(self, runs: list[TextRun], role: str = "", anchors: tuple[str, ...] = ()) -> bool:
        raw = "".join(item.text for item in runs)
        text = raw.strip()
        if not text:
            return False
        first = len(raw) - len(raw.lstrip())
        last = first + len(text)
        chunks: list[TextRun] = []
        offset = 0
        for item in runs:
            s = item.text[max(0, first - offset) : max(0, last - offset)]
            offset += len(item.text)
            if not s:
                continue
            if chunks and (item.bold, item.italic, item.target) == (
                chunks[-1].bold,
                chunks[-1].italic,
                chunks[-1].target,
            ):
                chunks[-1] = replace(item, text=chunks[-1].text + s)
            else:
                chunks.append(replace(item, text=s))
        formatted = any(r.bold or r.italic or r.target for r in chunks)
        self.pages[-1].blocks.append(
            Block(*self.fields(text), role=role, runs=tuple(chunks) if formatted else (), anchors=anchors)
        )
        return True

    def image(self, data: bytes, alt: str = "") -> None:
        if not self.images or not data:
            return
        try:
            with Raster.open(io.BytesIO(data)) as im:
                if im.width * im.height > defaults.MAX_EMBEDDED_IMAGE_PIXELS:
                    raise ValueError(message("error.oversized_embedded_image"))
                im = ImageOps.exif_transpose(im)
                buf = io.BytesIO()
                im.convert("RGBA" if "A" in im.getbands() or "transparency" in im.info else "RGB").save(buf, "PNG")
                fields = self.fields(alt)
                self.pages[-1].blocks.append(
                    Image(*fields, fields[1].replace(":", "-") + ".png", im.width, im.height, buf.getvalue())
                )
        except (OSError, Raster.DecompressionBombError):
            self.text(alt, "caption")

    def table(self, rows: list[list[Any]], spans: list[list[int]] | None = None, headers: int = 1) -> None:
        width = max(map(len, rows), default=0)
        if not width:
            return
        _bound(len(rows), width)
        cells = [["" if v is None else str(v) for v in row] + [""] * (width - len(row)) for row in rows]
        fields = self.fields("\n".join(" | ".join(r) for r in cells))
        self.pages[-1].blocks.append(
            Table(
                *fields,
                cells,
                min(headers, len(rows)),
                [],
                fields[1].replace(":", "-") + ".csv",
                cell_spans=spans or [],
            )
        )


def _office(path: Path, b: _Builder, kind: str) -> None:
    if kind == "docx":
        from docx import Document
        from docx.oxml.ns import qn
        from docx.table import Table as WordTable

        doc = Document(path)
        b.page()
        for part in doc.iter_inner_content():
            if isinstance(part, WordTable):
                cols = len(part.columns)
                _bound(len(part.rows), cols)
                rows = [[""] * cols for _ in part.rows]
                positions: dict[Any, list[int]] = {}
                for r, row in enumerate(part.rows):
                    for c, cell in enumerate(row.cells, row.grid_cols_before):
                        if cell._tc not in positions:
                            positions[cell._tc] = [r, c, 1, 1]
                            rows[r][c] = cell.text
                        span = positions[cell._tc]
                        span[2:] = [r - span[0] + 1, c - span[1] + 1]
                b.table(rows, [s for s in positions.values() if max(s[2:]) > 1])
                for obj in part._tbl.xpath(".//a:blip"):
                    rid = obj.get(qn("r:embed"))
                    if rid in doc.part.related_parts:
                        b.image(doc.part.related_parts[rid].blob)
                continue
            name = part.style.name if part.style else ""
            role = (
                "doc_title"
                if name in {"Title", "Heading 1"}
                else "paragraph_title"
                if name.startswith("Heading")
                else "caption"
                if name == "Caption"
                else ""
            )
            if part.paragraph_format.page_break_before and b.pages[-1].blocks:
                b.page()
            words = []
            for node in part._p.iter():
                tag = _tag(node)
                if tag == "t":
                    props = node.getparent().find(qn("w:rPr"))

                    def enabled(key: str) -> bool:
                        style = props.find(qn("w:" + key)) if props is not None else None
                        return style is not None and _attr(style, "val", "true") not in {"0", "off", "false"}

                    words.append(
                        TextRun(node.text or "", enabled("b") or enabled("bCs"), enabled("i") or enabled("iCs"))
                    )
                if tag == "tab":
                    words.append(TextRun("\t"))
                if tag == "br" and _attr(node, "type") != "page":
                    words.append(TextRun("\n"))
                if tag == "blip" or (tag == "br" and _attr(node, "type") == "page"):
                    b.rich_text(words, role)
                    words = []
                    if tag == "br":
                        b.page()
                    elif (rid := node.get(qn("r:embed"))) in doc.part.related_parts:
                        b.image(doc.part.related_parts[rid].blob)
            b.rich_text(words, role)
    elif kind == "pptx":
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE

        deck = Presentation(path)

        def shapes(group: Any) -> None:
            for s in sorted(group, key=lambda s: (s.top or 0, -(s.left or 0))):
                if s.shape_type == MSO_SHAPE_TYPE.GROUP:
                    shapes(s.shapes)
                elif s.has_table:
                    t = s.table
                    b.table(
                        [[c.text if not c.is_spanned else "" for c in row.cells] for row in t.rows],
                        [
                            [i, j, c.span_height, c.span_width]
                            for i, row in enumerate(t.rows)
                            for j, c in enumerate(row.cells)
                            if c.is_merge_origin
                        ],
                    )
                elif s.has_chart:
                    for plot in s.chart.plots:
                        data = [list(s.values) for s in plot.series]
                        labels = [v.label for v in plot.categories]
                        b.table(
                            [
                                [VOCABULARY["category_header_ar"], *[s.name for s in plot.series]],
                                *[
                                    [label, *[series[i] if i < len(series) else "" for series in data]]
                                    for i, label in enumerate(labels)
                                ],
                            ]
                        )
                elif s.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    b.image(s.image.blob)
                elif s.has_text_frame:
                    b.text(s.text, "paragraph_title" if s == slide.shapes.title else "")

        for slide in deck.slides:
            b.page(
                slide.shapes.title.text if slide.shapes.title else "",
                deck.slide_width / _EMU_PER_POINT,
                deck.slide_height / _EMU_PER_POINT,
            )
            shapes(slide.shapes)
    else:
        from openpyxl import load_workbook

        book = load_workbook(path, keep_links=False)
        try:
            for sheet in book.worksheets:
                b.page(sheet.title)
                _bound(sheet.max_row, sheet.max_column)
                b.table(
                    [list(row) for row in sheet.values],
                    [
                        [s.min_row - 1, s.min_col - 1, s.size["rows"], s.size["columns"]]
                        for s in sheet.merged_cells.ranges
                    ],
                )
                if b.images:
                    for picture in sheet._images:
                        b.image(picture._data())
        finally:
            book.close()


def _grid(node: Any, b: _Builder) -> None:
    """Expand HTML and OpenDocument grids without duplicating merged cells."""
    rows: list[list[str]] = []
    spans = []
    active: dict[int, int] = {}
    headers = 0
    width = 0
    for tr in node.iterdescendants():
        if (
            _tag(tr) not in {"tr", "table-row"}
            or next((p for p in tr.iterancestors() if _tag(p) == "table"), None) is not node
        ):
            continue
        repeat = int(_attr(tr, "number-rows-repeated", "1"))
        if repeat > _MAX_CELLS or repeat < 1:
            raise ValueError(message("error.invalid_row_repeat"))
        if any(_tag(c) == "th" for c in tr) and headers == len(rows):
            headers += 1
        row = []
        for c in tr:
            if _tag(c) not in {"td", "th", "table-cell"}:
                continue
            h = int(_attr(c, "rowspan", _attr(c, "number-rows-spanned", "1")))
            w = int(_attr(c, "colspan", _attr(c, "number-columns-spanned", "1")))
            n = int(_attr(c, "number-columns-repeated", "1"))
            _bound(h, w)
            _bound(len(rows) + repeat, len(row) + w * n)
            if n <= 0:
                raise ValueError(message("error.invalid_column_repeat"))
            value = _text(c) or _attr(c, "value")
            for _ in range(n):
                while active.get(len(row), 0) > len(rows):
                    row.append("")
                if max(w, h) > 1:
                    spans.append([len(rows), len(row), h, w])
                    for i in range(len(row), len(row) + w):
                        active[i] = len(rows) + h
                row.extend([value] + [""] * (w - 1))
        width = max(width, len(row))
        _bound(len(rows) + repeat, max(1, width))
        rows.extend([row] * repeat)
    for span in spans:
        span[2] = min(span[2], len(rows) - span[0])
    b.table(rows, spans, headers or 1)


def _target(page: int, fragment: str) -> str:
    return f"p{page}" + ("-" + hashlib.sha256(fragment.encode()).hexdigest()[:_FRAGMENT_HASH_LENGTH] if fragment else "")


def _markup(root: Any, b: _Builder, asset: Callable[[str], bytes], links: Callable[[str], str] | None = None) -> None:
    words: list[TextRun] = []
    anchors: list[str] = []

    def flush(role: str = "") -> None:
        if b.rich_text(words, role, tuple(anchors)):
            anchors.clear()
        words.clear()

    def walk(node: Any, role: str = "", bold: bool = False, italic: bool = False, target: str = "") -> None:
        tag = _tag(node)
        if (
            tag in {"script", "style", "head", "template", "noscript", "iframe", "object", "binary-data"}
            or not tag
            or "hidden" in node.attrib
        ):
            return
        if tag == "br":
            words.append(TextRun("\n"))
            return
        if tag == "table":
            flush(role)
            _grid(node, b)
            return
        if tag in {"img", "image"}:
            if b.images:
                src = _attr(node, "src", _attr(node, "href"))
                alt = _attr(node, "alt")
                flush(role)
                if src.lower().startswith("data:image/") and ";base64," in src:
                    data = base64.b64decode(src.split(",", 1)[1])
                else:
                    data = asset(src) if src else b""
                if data:
                    b.image(data, alt)
                else:
                    b.text(alt, "caption")
            return
        block = tag in {
            "body",
            "div",
            "section",
            "p",
            "li",
            "pre",
            "article",
            "blockquote",
            "figcaption",
            "h",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "text-box",
        }
        if block:
            flush(role)
            role = (
                "doc_title"
                if tag == "h1"
                else "paragraph_title"
                if tag.startswith("h")
                else "caption"
                if tag == "figcaption"
                else ""
            )
        anchor = node.get("id") or (node.get("name") if tag == "a" else None)
        if anchor:
            anchors.append(_target(len(b.pages), anchor))
        bold = bold or tag in {"b", "strong"}
        italic = italic or tag in {"i", "em"}
        if tag == "a" and (href := node.get("href")):
            target = links(href) if links else _target(len(b.pages), unquote(href[1:])) if href.startswith("#") else ""
        words.append(TextRun(node.text or "", bold, italic, target))
        for child in node:
            walk(child, role, bold, italic, target)
            words.append(TextRun(child.tail or "", bold, italic, target))
        if block:
            flush(role)

    walk(root)
    flush()


def _web(path: Path, b: _Builder, kind: str) -> None:
    data = path.read_bytes()
    files = {}
    base = ""
    if kind in {"mht", "mhtml"}:
        msg = email.message_from_bytes(data, policy=policy.default)
        body = msg.get_body(preferencelist=("html",))
        if not body:
            raise ValueError(message("error.missing_html_in_archive"))
        markup = body.get_content()
        base = body.get("Content-Location", "")
        for part in msg.walk():
            if part.get_content_maintype() == "image":
                for key in [part.get("Content-Location"), "cid:" + part.get("Content-ID", "").strip("<>")]:
                    if key:
                        files[urljoin(base, key)] = part.get_payload(decode=True)
    else:
        markup = _decode(data)
    b.page()
    _markup(html.document_fromstring(markup), b, lambda name: files.get(urljoin(base, name), b""))


def _archive(z: ZipFile, b: _Builder, kind: str) -> None:
    def read(name: str) -> bytes:
        return z.read(name) if name in z.NameToInfo else b""

    def resolve(base: str, name: str) -> str:
        return posixpath.normpath(posixpath.join(posixpath.dirname(base), unquote(name.split("#")[0])))

    if kind == "epub":
        opf = _attr(next(_xml(z.read("META-INF/container.xml")).iter("{*}rootfile")), "full-path")
        package = _xml(z.read(opf))
        items = {i.get("id"): resolve(opf, i.get("href")) for i in package.iter("{*}item")}
        chapters = [items[ref.get("idref")] for ref in package.iter("{*}itemref")]
        numbers = {name: i for i, name in enumerate(chapters, 1)}
        for name in chapters:
            b.page()

            def link(href: str) -> str:
                part, _, fragment = href.partition("#")
                dest = resolve(name, part) if part else name
                return _target(numbers[dest], unquote(fragment)) if dest in numbers else ""

            _markup(
                html.document_fromstring(z.read(name), parser=html.HTMLParser(encoding="utf-8", no_network=True)),
                b,
                lambda src: read(resolve(name, src)),
                link,
            )
    elif kind == "ofd":
        manifest = _xml(z.read("OFD.xml"))
        for entry in manifest.iter("{*}DocRoot"):
            name = _text(entry)
            doc = _xml(z.read(name))
            images = {}
            for res in [*doc.iter("{*}PublicRes"), *doc.iter("{*}DocumentRes")]:
                loc = resolve(name, _text(res))
                root = _xml(z.read(loc))
                for media in root.iter("{*}MultiMedia"):
                    for file in media.iter("{*}MediaFile"):
                        images[media.get("ID")] = resolve(loc, posixpath.join(root.get("BaseLoc", ""), _text(file)))
            for page in doc.iter("{*}Page"):
                content = _xml(z.read(resolve(name, page.get("BaseLoc"))))
                b.page()
                for node in content.iter():
                    if _tag(node) == "TextObject":
                        b.text("".join(_text(t) for t in node.iter("{*}TextCode")))
                    elif _tag(node) == "ImageObject":
                        b.image(read(images.get(node.get("ResourceID"), "")))
    else:
        root = _xml(z.read("content.xml"))
        pages = [root] if kind == "odt" else root.iter("{*}page" if kind == "odp" else "{*}table")
        for page in pages:
            b.page(_attr(page, "name"))
            _markup(page, b, lambda src: read(resolve("", src)))


_SLIDE_HEADER = struct.Struct("<HHI")
_WORD_ENCRYPTED = 0x100
_WORD_COMPRESSED = 0x40000000
_WORD_OFFSET_MASK = 0x3FFFFFFF
_CLX_PROPERTY = struct.Struct("<BH")
_CLX_PIECE_TABLE = struct.Struct("<BI")
_CHAR_POSITION = struct.Struct("<I")
_CHAR_SPAN = struct.Struct("<II")
_PIECE_DESCRIPTOR = struct.Struct("<2xI2x")


def _slide_records(data: bytes, builder: _Builder, start: int, end: int, depth: int = 0) -> None:
    """Walk the bounded PowerPoint record tree in presentation order."""
    if depth > _MAX_SLIDE_DEPTH:
        raise ValueError(message("error.unsupported_slide_nesting"))
    while start + _SLIDE_HEADER.size <= end:
        options, tag, size = _SLIDE_HEADER.unpack_from(data, start)
        start += _SLIDE_HEADER.size
        stop = start + size
        if stop > end:
            raise ValueError(message("error.invalid_slide_record"))
        if tag == _SLIDE_RECORD:
            builder.page()
        if options & _CONTAINER_VERSION_MASK == _CONTAINER_VERSION_MASK:
            _slide_records(data, builder, start, stop, depth + 1)
        elif tag in {_UNICODE_TEXT_ATOM, _BYTE_TEXT_ATOM}:
            if not builder.pages:
                builder.page()
            encoding = "utf-16le" if tag == _UNICODE_TEXT_ATOM else "cp1256"
            builder.text(data[start:stop].decode(encoding, "replace").replace("\r", "\n"))
        start = stop


def _word_piece_text(word: bytes, clx: bytes) -> str:
    """Read compressed and UTF-16 pieces in logical character order."""
    cursor = 0
    while clx[cursor:cursor + 1] == b"\x01":
        if len(clx) - cursor < _CLX_PROPERTY.size:
            raise ValueError(message("error.invalid_word_piece_table"))
        _, length = _CLX_PROPERTY.unpack_from(clx, cursor)
        cursor += _CLX_PROPERTY.size + length
    if clx[cursor:cursor + 1] != b"\x02":
        raise ValueError(message("error.missing_word_piece_table"))
    if len(clx) - cursor < _CLX_PIECE_TABLE.size:
        raise ValueError(message("error.invalid_word_piece_table"))
    _, length = _CLX_PIECE_TABLE.unpack_from(clx, cursor)
    positions = cursor + _CLX_PIECE_TABLE.size
    piece_size = _CHAR_POSITION.size + _PIECE_DESCRIPTOR.size
    count, remainder = divmod(length - _CHAR_POSITION.size, piece_size)
    if count < 0 or remainder or positions + length > len(clx):
        raise ValueError(message("error.invalid_word_piece_table"))
    descriptors = positions + (count + 1) * _CHAR_POSITION.size
    pieces = []
    for index in range(count):
        first, last = _CHAR_SPAN.unpack_from(clx, positions + index * _CHAR_POSITION.size)
        (offset,) = _PIECE_DESCRIPTOR.unpack_from(clx, descriptors + index * _PIECE_DESCRIPTOR.size)
        compressed = bool(offset & _WORD_COMPRESSED)
        start = (offset & _WORD_OFFSET_MASK) // (2 if compressed else 1)
        stop = start + (last - first) * (1 if compressed else 2)
        if stop < start or stop > len(word):
            raise ValueError(message("error.invalid_word_text_range"))
        pieces.append(word[start:stop].decode("cp1256" if compressed else "utf-16le", "replace"))
    return "".join(pieces)


def _legacy(path: Path, b: _Builder, kind: str) -> None:
    try:
        if kind == "rtf":
            from striprtf.striprtf import rtf_to_text

            b.page()
            b.text(rtf_to_text(path.read_bytes().decode("latin1"), encoding="cp1256", errors="replace"))
            return
        if kind == "xls":
            import xlrd

            with xlrd.open_workbook(str(path), formatting_info=True) as workbook:
                for sheet in workbook.sheets():
                    b.page(sheet.name)
                    if sheet.nrows:
                        _bound(sheet.nrows, sheet.ncols)
                        b.table(
                            [sheet.row_values(i) for i in range(sheet.nrows)],
                            [[a, c, d - a, e - c] for a, d, c, e in sheet.merged_cells],
                        )
            return
        import olefile
    except ImportError as exc:
        raise RuntimeError(message("error.install_realsoft_pdf_legacy_for_binary")) from exc
    with olefile.OleFileIO(str(path)) as ole:
        if kind == "ppt":
            data = ole.openstream("PowerPoint Document").read()

            _slide_records(data, b, 0, len(data))
            return
        word = ole.openstream("WordDocument").read()
        flags = struct.unpack_from("<H", word, _WORD_FLAGS_OFFSET)[0]
        if flags & _WORD_ENCRYPTED:
            raise ValueError(message("error.encrypted_word_document"))
        table = ole.openstream("1Table" if flags & _WORD_TABLE_FLAG else "0Table").read()
        offset, size = struct.unpack_from("<II", word, _WORD_CLX_OFFSET)
        text = _word_piece_text(word, table[offset : offset + size])
        (text_length,) = _CHAR_POSITION.unpack_from(word, _WORD_TEXT_LENGTH_OFFSET)
        for page in text[:text_length].split("\f"):
            b.page()
            for line in page.split("\r"):
                b.text(re.sub(r"[\x00-\x1f]", " ", line))


def read_document(path: Path, kind: str, images: bool) -> list[Page]:
    b = _Builder(images)
    try:
        if kind in {"csv", "tsv", "md", "txt"}:
            data = _decode(path.read_bytes())
            if kind in {"csv", "tsv"}:
                b.page()
                b.table(list(csv.reader(io.StringIO(data, newline=""), delimiter="\t" if kind == "tsv" else ",")))
            else:
                for page in data.split("\f"):
                    b.page()
                    for text in page.split("\n\n"):
                        b.text(text)
        elif kind in {"doc", "xls", "ppt", "rtf"}:
            _legacy(path, b, kind)
        elif kind in {"html", "htm", "shtml", "mht", "mhtml"}:
            _web(path, b, kind)
        else:
            with ZipFile(path) as z:
                if len(z.filelist) > defaults.MAX_ARCHIVE_ENTRIES or sum(i.file_size for i in z.filelist) > defaults.MAX_OFFICE_ARCHIVE_BYTES:
                    raise ValueError(message("error.archive_exceeds_document_limits"))
                if kind in {"docx", "xlsx", "pptx"}:
                    _office(path, b, kind)
                else:
                    _archive(z, b, kind)
    except (BadZipFile, KeyError, IndexError, StopIteration, et.LxmlError, TypeError) as exc:
        raise ValueError(message("error.invalid_value_document", value=kind.upper())) from exc
    if not b.pages:
        raise ValueError(message("error.no_readable_pages"))

    return [
        replace(
            page,
            text="\n\n".join(s.text for s in page.blocks if s.text),
            status="extracted" if page.blocks else "blank",
        )
        for page in b.pages
    ]
