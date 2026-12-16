"""Keep multi-letter Arabic glyphs together when PDF readers reorder RTL runs."""

from __future__ import annotations

import hashlib
import re
import shutil
import struct
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import pymupdf

if TYPE_CHECKING:
    from collections.abc import Iterator


def _presentation_forms() -> dict[bytes, bytes]:
    # A replacement is safe only if compatibility decomposition recovers the
    # exact sequence. In particular, never swap Arabic and Persian letters.
    forms: dict[bytes, bytes] = {}
    for code in (*range(0xFB50, 0xFE00), *range(0xFE70, 0xFEFD)):
        glyph = chr(code)
        letters = unicodedata.normalize("NFKC", glyph)
        if len(letters) > 1 and all(unicodedata.bidirectional(c) == "AL" for c in letters):
            key = letters.encode("utf-16-be").hex().upper().encode()
            forms.setdefault(key, f"{code:04X}".encode())
    return forms


_FORMS = _presentation_forms()
_SECTIONS = re.compile(rb"\bbegin(bfchar|bfrange)\b(.*?)\bend\1\b", re.DOTALL)
_TOKEN = re.compile(rb"%[^\r\n]*|<([0-9A-Fa-f\s]+)>|\[|\]|\S")
_GLYPH_NAME = re.compile(r"uni((?:[0-9A-Fa-f]{4}){1,4})(?:\.[a-zA-Z]+)?")
_MAX_BYTE = 255
_CMAP_BLOCK = 100
_VISUAL_ORDER = b" % rkh-pdf visual RTL glyph v1\n"
_LONG_GLYPH = re.compile(rb"(?:06[0-9A-F]{2}){3,4}")
# Subsetters may pick a different Unicode name for a shared joining form.
# Only reinterpret contextual forms in an Arabic subset, never nominal letters.
_JOINED_FORMS = {b"FBFE": b"FEF3", b"FBFF": b"FEF4", b"FBAC": b"FEEB", b"FBAD": b"FEEC"}


def _arabic_subset(data: bytes) -> bool:
    if not re.search(rb"<(?:fbf[ef]|fba[cd])>", data, re.I):
        return False
    labels = {
        dst.upper()
        for section in _SECTIONS.finditer(data)
        if section[1] == b"bfchar"
        for dst in re.findall(rb"<[a-fA-F0-9]+>\s*<([a-fA-F0-9]{4})>", section[2])
    }
    # Require alef, lam and ta marbuta. A Persian or Urdu alphabet in the
    # same font makes the shared outlines ambiguous.
    if not ({b"0627", b"FE8D"} & labels and {b"0644", b"FEDF"} & labels and {b"0629", b"FE94"} & labels):
        return False
    return not any(
        0x0679 <= int(code, 16) <= 0x06D3 or 0xFB50 <= int(code, 16) <= 0xFBFD for code in labels - _JOINED_FORMS.keys()
    )


def _repair_section(kind: bytes, body: bytes, *, for_reader: bool, arabic: bool = False) -> tuple[bytes, int]:
    """Change destinations only. A sequential range must retain its starting value."""
    edits: list[tuple[int, int, bytes]] = []
    tokens = iter(t for t in _TOKEN.finditer(body) if not t[0].startswith(b"%"))

    def destination(token: re.Match[bytes]) -> None:
        original = b"".join(token[1].split()).upper()
        value = _FORMS.get(original)
        if arabic and original in _JOINED_FORMS:
            value = _JOINED_FORMS[original]
        if value:
            edits.append((token.start(1), token.end(1), value))
        elif _LONG_GLYPH.fullmatch(original):
            # Some font subsets encode a whole word in a single glyph. A reader
            # reverses its components while positioning the RTL run. Mark only
            # those destinations we put in visual order, so a later extraction
            # can restore the logical mapping before processing the native glyph.
            visual = body.startswith(_VISUAL_ORDER, token.end())
            letters = bytes.fromhex(original.decode()).decode("utf-16-be")
            if visual != for_reader and all(c.isalpha() and unicodedata.bidirectional(c) == "AL" for c in letters):
                flipped = letters[::-1].encode("utf-16-be").hex().upper().encode()
                end = token.end() + (len(_VISUAL_ORDER) if visual else 0)
                suffix = _VISUAL_ORDER if for_reader else b""
                edits.append((token.start(), end, b"<" + flipped + b">" + suffix))

    try:
        for start in tokens:
            if not start[1]:
                return body, 0
            if kind == b"bfchar":
                target = next(tokens)
                if not target[1]:
                    return body, 0
                destination(target)
                continue
            end, target = next(tokens), next(tokens)
            if not end[1]:
                return body, 0
            if target[0] == b"[":
                entry = next(tokens)
                while entry[0] != b"]":
                    if not entry[1]:
                        return body, 0
                    destination(entry)
                    entry = next(tokens)
            elif not target[1]:
                return body, 0
            elif start[1].upper() == end[1].upper():
                destination(target)
    except StopIteration:
        return body, 0
    result = bytearray()
    offset = 0
    for left, right, replacement in edits:
        result.extend(body[offset:left])
        result.extend(replacement)
        offset = right
    result.extend(body[offset:])
    return bytes(result), len(edits)


def _repair_cmap(data: bytes, *, for_reader: bool = False) -> tuple[bytes, int]:
    count = 0
    arabic = not for_reader and _arabic_subset(data)

    def replace(match: re.Match[bytes]) -> bytes:
        nonlocal count
        section, changed = _repair_section(match[1], match[2], for_reader=for_reader, arabic=arabic)
        count += changed
        return data[match.start() : match.start(2)] + section + data[match.end(2) : match.end()]

    return _SECTIONS.sub(replace, data), count


def _named_mapping(names: str, first: int, last: int) -> bytes | None:
    """Recover simple fonts only when every byte has an explicit Unicode glyph name."""
    codes = names.strip("[]").split("/")
    if not 0 <= first <= last <= _MAX_BYTE or codes[0].strip() != str(first) or len(codes) != last - first + 2:
        return None
    pairs = []
    for code, name in enumerate(codes[1:], first):
        if name == "space":
            value = "0020"
        else:
            match = _GLYPH_NAME.fullmatch(name)
            if not match:
                return None
            value = match[1].upper()
            letters = bytes.fromhex(value).decode("utf-16-be", errors="replace")
            if not all(unicodedata.bidirectional(c) == "AL" for c in letters):
                return None
        pairs.append(f"<{code:02X}> <{value}>")
    return _unicode_map(pairs, 2)


def _unicode_map(pairs: list[str], digits: int) -> bytes:
    chunks = [
        "/CIDInit /ProcSet findresource begin",
        "12 dict begin begincmap",
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
        "/CMapName /Adobe-Identity-UCS def /CMapType 2 def",
        f"1 begincodespacerange <{'0' * digits}> <{'F' * digits}> endcodespacerange",
    ]
    for index in range(0, len(pairs), _CMAP_BLOCK):
        batch = pairs[index : index + _CMAP_BLOCK]
        chunks.extend([f"{len(batch)} beginbfchar", *batch, "endbfchar"])
    chunks.append("endcmap CMapName currentdict /CMap defineresource pop end end")
    return "\n".join(chunks).encode("ascii")


def _font_tables(data: bytes) -> dict[bytes, memoryview]:
    """Bound every table to the embedded file, including the first face in a font collection."""
    start = int.from_bytes(data[12:16], "big") if data[:4] == b"ttcf" else 0
    if data[start : start + 4] != b"\x00\x01\x00\x00":
        return {}
    count = int.from_bytes(data[start + 4 : start + 6], "big")
    start += 12
    if not 1 <= count <= 256 or start + 16 * count > len(data):
        return {}
    tables = {}
    for tag, _, pos, size in struct.iter_unpack(">4sIII", data[start : start + 16 * count]):
        if tag in tables or pos + size > len(data):
            return {}
        tables[tag] = memoryview(data)[pos : pos + size]
    return tables


def _outline(tables: dict[bytes, memoryview], glyph: int) -> bytes | None:
    head = tables.get(b"head", b"")
    maxp = tables.get(b"maxp", b"")
    loca = tables.get(b"loca", b"")
    if len(head) < 54 or len(maxp) < 6 or b"glyf" not in tables or glyph < 1:
        return None
    fmt = int.from_bytes(head[50:52], "big")
    total = int.from_bytes(maxp[4:6], "big")
    if fmt not in (0, 1) or glyph >= total:
        return None
    width = 2 if fmt == 0 else 4
    if len(loca) < (total + 1) * width:
        return None
    start, end = struct.unpack_from(">HH" if fmt == 0 else ">II", loca, glyph * width)
    if not fmt:
        start *= 2
        end *= 2
    if not start <= end <= len(tables[b"glyf"]) or end - start > 65536:
        return None
    return bytes(tables[b"glyf"][start:end])


def _empty_glyph(data: bytes, glyph: int) -> bool:
    return _outline(_font_tables(data), glyph) == b""


# Short SHA-256 fingerprints of individually checked simple outlines. No font
# files, names, glyph numbers or document-specific substitutions are needed.
_SHAPES = {
    "755724c697de92917b9bdd0eb21d753d": "%",
    "933641b8242b5a94a3ac95bdc353d219": "&",
    "14437e0aa795b5d2f3d3bf0970713164": ",",
    "be25acf110775f3ea0e081079f240cd8": "-",
    "8c634d761ebe6d73ff5c5a3b0ab0d4b9": ".",
    "ee0bffc84d47fc110f6b49c124bf7681": "0",
    "69ac8b01b5a04875d02969bd1f9d5d3f": "1",
    "e285811b09b43dc9c8fccfe14dfa8f9c": "2",
    "0222bb93eb50897d947493bd344e710e": "3",
    "1a3e11c0a196ec5c02f7aedfd6314a1f": "4",
    "1d8a3dbf41d6db3de1ed2af2d709f149": "5",
    "bbc9c09f62f8b17a5b2049ddd5554f9f": "6",
    "e7f9be4abd817364fd56873d0424c6b0": "7",
    "601419f2741e5f2353048cbef2325273": "8",
    "255afafa99ae0809eefb78a3a63457d5": "9",
    "e1d7522c3b9ed0ec381d9d7ee2e8f2a8": ":",
    "ffd1712223e6dbeb5e8ba3701a66c12b": "A",
    "2b6ca363d57c029eaf21f756b635870e": "C",
    "1162b73c2ac186ecb29901c9900d74ef": "D",
    "b08caef7b348165b505cdf8a61a4ced3": "E",
    "372a7dd453a978be82946c82c7082e11": "F",
    "e919b3ccfc681626ce10c40b55a95628": "G",
    "cc8f5b78e4bfa7df7de113390b8212f5": "H",
    "c0209f8ba6aa7138bcaa2c248fc82a80": "I",
    "d6b6fa811ce76824432ff9cde3899a44": "L",
    "75226764800b9c3522bb7d613fe46dc6": "M",
    "3d303e81ff38d3696b9a78b94e72ebd0": "N",
    "10b5322958aa19c58adaf8332db319da": "O",
    "14d613bc6692654d0e158f85a77bf831": "P",
    "297778cc1d391743f0594ca71838f0f9": "R",
    "7fe18a65c6031d30f1f967b3c373c0d6": "S",
    "b50ad98f97686b6646cf1c6f0baf165f": "T",
    "1341e2620c8237b33774d08a25e994a3": "V",
    "0e919efde1103458a4a18b3b9cc8b5d7": "W",
    "c871075fb40530584474bd35d493af4d": "a",
    "844676bd155ccbd3d78044dfedca0773": "b",
    "bac50a32053967aaa90490965ab2ec3e": "c",
    "edb6ed02bf30b9e250254714228cbb1d": "d",
    "a680d8f10cae01830ce5779fa6c42465": "e",
    "81dfdb392272de15a352652efbbbc8e2": "f",
    "2213576a861733625fbf23301f99c067": "g",
    "f81c0819217657d9cd59c67be82aa6ea": "h",
    "5df4a05a0fcc605ded5d0750ee773294": "i",
    "7db247a58021c7571a2fee30db43198c": "l",
    "52a7dde1d0aa4828c3ac9dfe02ada68e": "m",
    "f4b8dbd17647e19d4899fab84f46ee74": "n",
    "b18f809a888578fa762b3d3c6a41b5ac": "o",
    "c5f50a7324f45cab96354c307ad2f6d4": "p",
    "894305935661a2a7db5c9629f50b5801": "r",
    "a3857331b72aec76b70eb50000637b43": "s",
    "4c6af62efb0b71d1f7508d91009e75cb": "t",
    "77c1bd662a053a0689909fb7b27f0323": "u",
    "1bcbc573013078e11ba7ed9d0c207bf1": "v",
    "72aa665ef80cb91aa2b2bd503f955701": "y",
}


def _cid_widths(raw: str) -> dict[int, float]:
    """Read both compact and explicit CID width arrays, bounding malformed ranges."""
    if len(raw) > 262144:
        return {}
    result = {}
    for match in re.finditer(r"(\d{1,5})\s*(?:\[([^\[\]]*)\]|\s+(\d{1,5})\s+([\d.]+))", raw):
        first = int(match[1])
        if match[2] is not None:
            sizes = match[2].split()
        else:
            count = int(match[3]) - first + 1
            if not 1 <= count <= 65536 - len(result):
                return {}
            sizes = [match[4]] * count
        if first + len(sizes) > 65536 or len(result) + len(sizes) > 65536:
            return {}
        for i, value in enumerate(sizes, first):
            if i in result:
                return {}
            result[i] = float(value)
    return result


def _embedded_labels(doc: pymupdf.Document, fonts: set[tuple[int, str]]) -> dict[str, set[str]]:
    """Collect explicit Unicode evidence from other embedded subsets in this extraction."""
    labels: dict[str, set[str]] = {}
    budget = 100000
    for font, subtype in sorted(fonts):
        if subtype != "Type0" or budget <= 0:
            continue
        kind, ref = doc.xref_get_key(font, "ToUnicode")
        if kind != "xref" or not _identity_child(doc, font):
            continue
        mapping = doc.xref_stream(int(ref.split()[0]))
        if not mapping or len(mapping) > 2_000_000:
            continue
        raw = doc.extract_font(font)[3]
        tables = _font_tables(raw) if raw else {}
        if not tables:
            continue
        for segment in re.findall(rb"beginbfchar(.*?)endbfchar", mapping, re.S):
            for src, dst in re.findall(rb"<([0-9a-fA-F]{4})>\s*<([0-9a-fA-F]{4})>", segment):
                budget -= 1
                if budget < 0:
                    return labels
                char = chr(int(dst, 16))
                if not char.isprintable() or char.isspace():
                    continue
                outline = _outline(tables, int(src, 16))
                if outline and len(outline) >= 10 and not outline[0] & 128:
                    labels.setdefault(hashlib.sha256(outline).hexdigest()[:32], set()).add(char)
    return labels


def _matching_map(data: bytes, widths: str, labels: dict[str, set[str]] | None = None) -> list[str]:
    """Use the embedded font's own Unicode cmap, then verified simple-outline signatures."""
    declared = _cid_widths(widths)
    if not declared:
        return []
    tables = _font_tables(data)
    if not tables:
        return []
    chars: dict[int, set[str]] = {}
    if b"cmap" in tables:
        face = pymupdf.Font(fontbuffer=data)
        for cp in face.valid_codepoints():
            if not 32 <= cp <= 0xFFFF or unicodedata.category(chr(cp)).startswith("C"):
                continue
            gid = face.has_glyph(cp)
            if gid and gid in declared:
                chars.setdefault(gid, set()).add(chr(cp))
    pairs = []
    blanks = []
    for gid, width in declared.items():
        outline = _outline(tables, gid)
        if outline is None:
            continue
        if not outline:
            if 100 <= width <= 500:
                blanks.append(gid)
            continue
        options = chars.get(gid, set()).copy()
        digest = hashlib.sha256(outline).hexdigest()[:32]
        if labels:
            options.update(labels.get(digest, ()))
        if label := _SHAPES.get(digest):
            options.add(label)
        if len(options) == 1:
            pairs.append(f"<{gid:04X}> <{ord(options.pop()):04X}>")
    if len(pairs) >= 3 and len(blanks) == 1:
        pairs.append(f"<{blanks[0]:04X}> <0020>")
    return pairs


def _identity_child(doc: pymupdf.Document, font: int) -> int:
    if doc.xref_get_key(font, "Encoding") != ("name", "/Identity-H"):
        return 0
    kind, array = doc.xref_get_key(font, "DescendantFonts")
    if kind == "xref":
        array = doc.xref_object(int(array.split()[0]))
    match = re.fullmatch(r"\[\s*(\d+)\s+0\s+R\s*\]", array)
    if not match:
        return 0
    child = int(match[1])
    if doc.xref_get_key(child, "CIDToGIDMap") != ("name", "/Identity"):
        return 0
    return child


def _recover_spacing_font(doc: pymupdf.Document, font: int, *, labels: dict[str, set[str]] | None = None) -> int:
    """Recover a certified blank or text matching embedded outlines on identity-mapped subsets."""
    child = _identity_child(doc, font)
    if not child:
        return 0
    widths = doc.xref_get_key(child, "W")[1]
    entry = re.fullmatch(r"\[(\d+)\[(\d+)\]\]", widths)
    data = doc.extract_font(font)[3]
    if not data:
        return 0
    if entry and 100 <= int(entry[2]) <= 500 and _empty_glyph(data, int(entry[1])):
        pairs = [f"<{int(entry[1]):04X}> <0020>"]
    else:
        pairs = _matching_map(data, widths, labels) if labels is not None else []
        if not pairs:
            return 0
    ref = doc.get_new_xref()
    doc.update_object(ref, "<<>>")
    doc.update_stream(ref, _unicode_map(pairs, 4))
    doc.xref_set_key(font, "ToUnicode", f"{ref} 0 R")
    return len(pairs)


def _recover_named_font(doc: pymupdf.Document, font: int, *, for_reader: bool) -> int:
    kind, names = doc.xref_get_key(font, "Encoding/Differences")
    if kind != "array":
        return 0
    first_type, first = doc.xref_get_key(font, "FirstChar")
    last_type, last = doc.xref_get_key(font, "LastChar")
    if first_type != "int" or last_type != "int":
        return 0
    data = _named_mapping(names, int(first), int(last))
    if data is None:
        return 0
    ref = doc.get_new_xref()
    doc.update_object(ref, "<<>>")
    doc.update_stream(ref, _repair_cmap(data, for_reader=for_reader)[0])
    doc.xref_set_key(font, "ToUnicode", f"{ref} 0 R")
    return int(last) - int(first) + 1


def _repair(doc: pymupdf.Document, start_page: int, max_pages: int | None, *, for_reader: bool) -> int:
    first = start_page - 1
    stop = len(doc) if max_pages is None else min(len(doc), first + max_pages)
    fonts = {
        (font, subtype) for number in range(first, stop) for font, _, subtype, *_ in doc.get_page_fonts(number) if font
    }
    refs: set[int] = set()
    labels = None
    count = 0
    for font, subtype in sorted(fonts):
        kind, value = doc.xref_get_key(font, "ToUnicode")
        if kind == "xref":
            refs.add(int(value.split()[0]))
        elif kind == "null" and subtype == "Type1":
            count += _recover_named_font(doc, font, for_reader=for_reader)
        elif kind == "null" and subtype == "Type0":
            try:
                if labels is None:
                    try:
                        labels = _embedded_labels(doc, fonts)
                    except (RuntimeError, ValueError, IndexError):
                        labels = {}
                count += _recover_spacing_font(doc, font, labels=labels)
            except (RuntimeError, ValueError, IndexError, OSError):
                # A malformed font must stay unresolved without blocking other pages.
                continue
    for ref in refs:
        data = doc.xref_stream(ref)
        if not data:
            continue
        updated, changes = _repair_cmap(data, for_reader=for_reader)
        if changes:
            doc.update_stream(ref, updated)
            count += changes
    return count


def prepare_reader_bytes(data: bytes) -> bytes:
    """Normalize only the admitted PDF pages for a PDFium reader."""
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass or doc.xref_get_key(-1, "Encrypt")[0] != "null":
            return data
        if not _repair(doc, 1, None, for_reader=True):
            return data
        return doc.tobytes()


def repair_arabic_pdf(source: Path, output: Path) -> int:
    """Write a separate PDF and return the number of changed ToUnicode entries.

    Never overwrite a file, alter the source, or export encrypted/signed documents.
    Unchanged inputs are copied byte for byte.
    """
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory() as directory:
        scratch = Path(directory) / "copy.pdf"
        shutil.copyfile(source, scratch)
        with pymupdf.open(scratch) as doc:
            if not doc.is_pdf or doc.needs_pass or doc.get_sigflags() > 0:
                raise ValueError("Expected an unsigned, unencrypted PDF")
            if doc.xref_get_key(-1, "Encrypt")[0] != "null":
                raise ValueError("Cannot export encrypted PDF")
            count = _repair(doc, 1, None, for_reader=True)
            if count:
                doc.saveIncr()
        with scratch.open("rb") as reader, output.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
    return count


@contextmanager
def extraction_source(source: Path, start_page: int, max_pages: int | None) -> Iterator[Path]:
    """Give all native parsers the same maps without changing stored source bytes."""
    with TemporaryDirectory() as directory:
        path = source
        with pymupdf.open(source) as doc:
            if (
                doc.is_pdf
                and not doc.needs_pass
                and doc.xref_get_key(-1, "Encrypt")[0] == "null"
                and 1 <= start_page <= len(doc)
                and (max_pages is None or max_pages > 0)
                and _repair(doc, start_page, max_pages, for_reader=False)
            ):
                path = Path(directory) / "normalized.pdf"
                doc.save(path)
        yield path
