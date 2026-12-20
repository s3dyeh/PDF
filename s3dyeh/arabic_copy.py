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

from . import defaults
from .resources import message, rules

# Extraction tolerances and evidence requirements.
_MIN_EXTENDED_ARABIC_LETTER = 0x0679
_MAX_EXTENDED_ARABIC_LETTER = 0x06D3
_MIN_AMBIGUOUS_ARABIC_FORM = 0xFB50
_MAX_AMBIGUOUS_ARABIC_FORM = 0xFBFD
_TRUETYPE_HEAD_MIN_BYTES = 54
_TRUETYPE_MAXP_MIN_BYTES = 6
_MIN_TEXT_CODE_POINT = 32
_MAX_BMP_CODE_POINT = 0xFFFF
_MIN_MAPPED_GLYPH_PAIRS = 3


_MAX_FONT_TABLES = 256
_MAX_OUTLINE_BYTES = 65536
_MAX_WIDTH_MAP_BYTES = 262144
_MAX_CID_COUNT = 65536
_GLYPH_MATCH_BUDGET = 100000
_MAX_CMAP_BYTES = 2_000_000
_MIN_OUTLINE_BYTES = 10
_COMPOSITE_FLAG = 128
_MIN_SPACE_WIDTH = 100
_MAX_SPACE_WIDTH = 500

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
        _MIN_EXTENDED_ARABIC_LETTER <= int(code, 16) <= _MAX_EXTENDED_ARABIC_LETTER or _MIN_AMBIGUOUS_ARABIC_FORM <= int(code, 16) <= _MAX_AMBIGUOUS_ARABIC_FORM for code in labels - _JOINED_FORMS.keys()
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
    if not 0 <= first <= last <= defaults.BYTE_MAX or codes[0].strip() != str(first) or len(codes) != last - first + 2:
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
    if not 1 <= count <= _MAX_FONT_TABLES or start + 16 * count > len(data):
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
    if len(head) < _TRUETYPE_HEAD_MIN_BYTES or len(maxp) < _TRUETYPE_MAXP_MIN_BYTES or b"glyf" not in tables or glyph < 1:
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
    if not start <= end <= len(tables[b"glyf"]) or end - start > _MAX_OUTLINE_BYTES:
        return None
    return bytes(tables[b"glyf"][start:end])


def outline_fingerprint(outline: bytes) -> str:
    """Match the verified prefix length of the shared glyph registry."""
    return hashlib.sha256(outline).hexdigest()[:defaults.GLYPH_HASH_LENGTH]


def _empty_glyph(data: bytes, glyph: int) -> bool:
    return _outline(_font_tables(data), glyph) == b""


# Short SHA-256 fingerprints of individually checked simple outlines. No font
# files, names, glyph numbers or document-specific substitutions are needed.
_SHAPES = rules("glyphs")["outlines"]


def _cid_widths(raw: str) -> dict[int, float]:
    """Read both compact and explicit CID width arrays, bounding malformed ranges."""
    if len(raw) > _MAX_WIDTH_MAP_BYTES:
        return {}
    result = {}
    for match in re.finditer(r"(\d{1,5})\s*(?:\[([^\[\]]*)\]|\s+(\d{1,5})\s+([\d.]+))", raw):
        first = int(match[1])
        if match[2] is not None:
            sizes = match[2].split()
        else:
            count = int(match[3]) - first + 1
            if not 1 <= count <= _MAX_CID_COUNT - len(result):
                return {}
            sizes = [match[4]] * count
        if first + len(sizes) > _MAX_CID_COUNT or len(result) + len(sizes) > _MAX_CID_COUNT:
            return {}
        for i, value in enumerate(sizes, first):
            if i in result:
                return {}
            result[i] = float(value)
    return result


def _embedded_labels(doc: pymupdf.Document, fonts: set[tuple[int, str]]) -> dict[str, set[str]]:
    """Collect explicit Unicode evidence from other embedded subsets in this extraction."""
    labels: dict[str, set[str]] = {}
    budget = _GLYPH_MATCH_BUDGET
    for font, subtype in sorted(fonts):
        if subtype != "Type0" or budget <= 0:
            continue
        kind, ref = doc.xref_get_key(font, "ToUnicode")
        if kind != "xref" or not _identity_child(doc, font):
            continue
        mapping = doc.xref_stream(int(ref.split()[0]))
        if not mapping or len(mapping) > _MAX_CMAP_BYTES:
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
                if outline and len(outline) >= _MIN_OUTLINE_BYTES and not outline[0] & _COMPOSITE_FLAG:
                    labels.setdefault(outline_fingerprint(outline), set()).add(char)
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
            if not _MIN_TEXT_CODE_POINT <= cp <= _MAX_BMP_CODE_POINT or unicodedata.category(chr(cp)).startswith("C"):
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
            if _MIN_SPACE_WIDTH <= width <= _MAX_SPACE_WIDTH:
                blanks.append(gid)
            continue
        options = chars.get(gid, set()).copy()
        digest = outline_fingerprint(outline)
        if labels:
            options.update(labels.get(digest, ()))
        if label := _SHAPES.get(digest):
            options.add(label)
        if len(options) == 1:
            pairs.append(f"<{gid:04X}> <{ord(options.pop()):04X}>")
    if len(pairs) >= _MIN_MAPPED_GLYPH_PAIRS and len(blanks) == 1:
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
    if entry and _MIN_SPACE_WIDTH <= int(entry[2]) <= _MAX_SPACE_WIDTH and _empty_glyph(data, int(entry[1])):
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
                raise ValueError(message("error.expected_an_unsigned_unencrypted_pdf"))
            if doc.xref_get_key(-1, "Encrypt")[0] != "null":
                raise ValueError(message("error.cannot_export_encrypted_pdf"))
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
