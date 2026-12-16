"""Restore multi-letter glyphs and read Arabic words in their physical line positions."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import groupby
from operator import itemgetter
from typing import TYPE_CHECKING

from .arabic_copy import _font_tables, _identity_child, _outline
from .rtl import visual_line

if TYPE_CHECKING:
    from pymupdf import Page, TextPage

GlyphPosition = tuple[str, tuple[float, float]]
TextBlock = tuple[float, float, float, float, str, int, int]
TextWord = tuple[float, float, float, float, str, int, int, int]


def restore_arabic_blocks(page: Page, text_page: TextPage, blocks: list[TextBlock]) -> dict[int, list[str]]:
    originals = {
        block[5]: block[4].strip() for block in blocks if block[6] == 0 and any(_is_arabic(char) for char in block[4])
    }
    if not originals:
        return {}

    corrected = {}
    for number, lines in _restore_lines(page, text_page, order_words=True).items():
        if number not in originals:
            continue
        original = "\n".join(text for text, _ in lines).strip()
        if original != originals[number]:
            continue
        corrected[number] = [text for _, text in lines]
    return corrected


def restore_arabic_word_ligatures(
    page: Page, text_page: TextPage, words: list[TextWord]
) -> dict[tuple[int, int, int], str]:
    if not any(_is_arabic(char) for word in words for char in word[4]):
        return {}
    source_lines: defaultdict[tuple[int, int], list[tuple[int, str]]] = defaultdict(list)
    for _, _, _, _, text, block, line, word_index in words:
        source_lines[(block, line)].append((word_index, text))
    corrected = {}
    for block, lines in _restore_lines(page, text_page).items():
        for line, (original, repaired) in enumerate(lines):
            if original == repaired:
                continue
            numbered_words = source_lines[(block, line)]
            if original.split() != [text for _, text in numbered_words]:
                continue
            for (word_index, source), text in zip(numbered_words, repaired.split(), strict=True):
                if text != source:
                    corrected[(block, line, word_index)] = text
    return corrected


def _restore_lines(page: Page, text_page: TextPage, *, order_words: bool = False) -> dict[int, list[tuple[str, str]]]:
    try:
        glyphs = _ligatures_by_position(page)
        if not glyphs and not order_words:
            return {}
        raw_blocks = text_page.extractRAWDICT()["blocks"]
    except (RuntimeError, ValueError):
        return {}
    corrected = {}
    for block in raw_blocks:
        lines = []
        for line in block.get("lines", ()):
            spans = [span["chars"] for span in line["spans"]]
            original = "".join(char["c"] for chars in spans for char in chars)
            repaired = "".join(_restore_span(chars, glyphs) for chars in spans)
            if order_words and any(map(_is_arabic, repaired)):
                chars = [c for span in spans for c in span]
                repaired = _positioned_line(repaired, chars, line["dir"], glyphs)
            lines.append((original, repaired))
        if order_words and any(_is_arabic(c) for original, _ in lines for c in original):
            _combine_fragments(block["lines"], lines, glyphs)
        if any(original != repaired for original, repaired in lines):
            corrected[block["number"]] = lines
    return corrected


def _order_arabic_words(text: str, chars: list[dict]) -> str:
    """Move whole words only inside unambiguous Arabic runs on one baseline."""
    if len(chars) != len(text):
        return text
    parts = re.split(r"(\s+)", text)
    position = 0
    run: list[tuple[int, float, float]] = []

    def flush() -> None:
        if len(run) > 1:
            ordered = sorted(run, key=lambda item: item[1], reverse=True)
            # A shared x interval can mean overprinting or more than one baseline.
            if all(right[1] >= left[2] - 0.5 for right, left in zip(ordered, ordered[1:])):
                words = [parts[i] for i, _, _ in ordered]
                for (index, _, _), word in zip(run, words, strict=True):
                    parts[index] = word
        run.clear()

    for index, word in enumerate(parts):
        glyphs = chars[position : position + len(word)]
        position += len(word)
        if not word or word.isspace():
            continue
        # Digits, punctuation and other scripts are fixed anchors. Moving a word
        # across one could change which date or quantity belongs to a label.
        if not all(_is_arabic(c) or unicodedata.category(c).startswith("M") for c in word):
            flush()
            continue
        boxes = [c["bbox"] for c in glyphs if not c["synthetic"] and not _has_zero_advance(c)]
        if not boxes:
            flush()
            continue
        run.append((index, min(b[0] for b in boxes), max(b[2] for b in boxes)))
    flush()
    return "".join(parts)


def _is_arabic(char: str) -> bool:
    return unicodedata.bidirectional(char) == "AL"


def _nun_clusters(page: Page, span: dict) -> list[GlyphPosition]:
    """Identify a split noon-yeh cluster with a dot mapped to a space.

    The same undotted body also occurs under a genuine hamza. Verify all
    three embedded outlines before overriding the base at a single position.
    """
    chars = span["chars"]
    matches = []
    for i in range(2, len(chars)):
        if chars[i][0] != ord("ئ") or chars[i - 1][0] != 32 or chars[i - 2][0] != ord("ي"):
            continue
        tail, dot, base = chars[i - 2 : i + 1]
        if max(abs(dot[2][j] - base[2][j]) for j in (0, 1)) > span["size"]:
            continue
        matches.append((tail, dot, base))
    if not matches:
        return []
    result = []
    # SHA-256 prefixes for the two lower dots, upper dot and bare bowl.
    expected = (
        "60d87a7005afc80e052d93153d337c3c",
        "f99a35344e872634e414a07246ae4532",
        "0dda8f4c0bbcfb02fdcf39d4d23f8de3",
    )
    for ref, _, kind, name, *_ in page.get_fonts():
        if kind != "Type0" or name.split("+")[-1] != span["font"] or not _identity_child(page.parent, ref):
            continue
        tables = _font_tables(page.parent.extract_font(ref)[3] or b"")
        for cluster in matches:
            hashes = tuple(hashlib.sha256(_outline(tables, c[1]) or b"").hexdigest()[:32] for c in cluster)
            if hashes == expected:
                result.append(("ئ", cluster[2][2]))
    return result


def _ligatures_by_position(page: Page) -> dict[GlyphPosition, str]:
    candidates: defaultdict[GlyphPosition, set[str]] = defaultdict(set)
    for span in page.get_texttrace():
        for position in _nun_clusters(page, span):
            candidates[position].add("ن")
        for origin, cluster in groupby(span["chars"], key=itemgetter(2)):
            base, *continuations = cluster
            # A negative id marks another Unicode component, not a drawn glyph.
            if base[1] < 0 or not continuations or any(char[1] >= 0 for char in continuations):
                continue
            text = "".join(chr(char[0]) for char in (base, *continuations))
            if all(map(_is_arabic, text)):
                candidates[(text[0], origin)].add(text)
    return {key: next(iter(texts)) for key, texts in candidates.items() if len(texts) == 1}


def _restore_span(chars: list[dict], glyphs: dict[GlyphPosition, str]) -> str:
    original = [char["c"] for char in chars]
    repaired = original.copy()
    for end, char in enumerate(chars, 1):
        text = glyphs.get((char["c"], char["origin"]))
        if not text or char["synthetic"]:
            continue
        if len(text) == 1:
            repaired[end - 1] = text
            continue
        start = end - len(text)
        if start < 0 or original[start:end] != list(reversed(text)):
            continue
        # MuPDF puts the reversed continuations immediately before the visible
        # glyph with zero advance. Keep nearby independent letters untouched.
        if all(_has_zero_advance(part) for part in chars[start : end - 1]):
            repaired[start:end] = text
    return "".join(repaired)


def _has_zero_advance(char: dict) -> bool:
    x0, y0, x1, y1 = char["bbox"]
    return not char["synthetic"] and (x0 == x1 or y0 == y1)


def _positioned_line(text: str, chars: list[dict], direction: tuple[float, float], ligatures: dict) -> str:
    if max(map(abs, direction)) < 0.99 or len(chars) != len(text):
        return text
    # A second paint of the same line must coincide glyph by glyph.
    half = len(chars) // 2
    if (
        half >= 2
        and text[:half] == text[half:]
        and all(a["origin"] == b["origin"] and a["bbox"] == b["bbox"] for a, b in zip(chars[:half], chars[half:]))
    ):
        text, chars = text[:half], chars[:half]
    axis = int(abs(direction[1]) > 0.99)
    scale = 1 if direction[axis] > 0 else -1
    glyphs = []
    sizes = []
    positions = []
    replacements = {}
    for i, char in enumerate(chars):
        if char["synthetic"]:
            continue
        if _has_zero_advance(char):
            # Zero-width components can be independent vowels or final letters.
            # Preserve them unless the following base encodes the same cluster.
            if (
                char["c"].strip()
                and glyphs
                and not any((n["c"], n["origin"]) in ligatures for n in chars[i + 1 : i + 3])
            ):
                low, high, prev = glyphs[-1]
                glyphs[-1] = (low, high, prev + char["c"])
            continue
        bounds = char["bbox"]
        token = ligatures.get((char["c"], char["origin"]), char["c"])
        if len(token) == 1 and token != char["c"]:
            replacements[i] = token
        low, high = sorted([bounds[axis] * scale, bounds[axis + 2] * scale])
        if _is_arabic(token[0]):
            positions.append(low)
        if len(token) > 1 and text.count(token) == 0:
            return text
        glyphs.append((low, high, token))
        sizes.append(bounds[3 - axis] - bounds[1 - axis])
    if not sizes:
        return text
    if replacements:
        # Combined fragments still contain the original code points. Use
        # verified substitutions in the character conservation check too.
        text = "".join(replacements.get(i, c) for i, c in enumerate(text))
    descending = sum(a > b for a, b in zip(positions, positions[1:]))
    # Restore missing word breaks only in an already logical Arabic run.
    # Preserve the source sequence, even if a ligature or vowel is ambiguous.
    if len(glyphs) == len(text) >= 4 and descending == len(text) - 1 and all(c.isalpha() for c in text):
        threshold = max(1.0, max(sizes) * 0.18)
        return text[0] + "".join(
            (" " if prev[0] - cur[1] >= threshold else "") + c for prev, cur, c in zip(glyphs, glyphs[1:], text[1:])
        )
    # A standalone year has only one Arabic suffix, hence no RTL run to measure.
    if len(positions) == 1 and re.fullmatch(r"[.\s\dم]+", text):
        ordered = sorted(glyphs)
        visual = "".join(c for _, _, c in ordered if not c.isspace())
        if re.fullmatch(r"\.?م(?:19|20|١٩|٢٠|۱۹|۲۰)\d{2}", visual) and len({x for x, _, _ in ordered}) == len(ordered):
            return visual.lstrip(".")[1:] + "م" + ("." if visual.startswith(".") else "")
    if (
        descending
        and descending >= len(positions) * 0.4
        and (replacements or re.search(r"[^\s\u0621-\u065f\ufb50-\ufdff\ufe70-\ufefc]", text))
    ):
        physical = visual_line(glyphs, max(1, max(sizes) * 0.68))
        if physical and Counter("".join(physical.split())) == Counter("".join(text.split())):
            return physical
    return _order_arabic_words(text, chars) if not axis else text


def _combine_fragments(raw: list[dict], values: list[tuple[str, str]], ligatures: dict) -> None:
    """Join nearby fragments on one baseline, retaining line indices for table filtering."""
    i = 0
    while i < len(raw):
        first = raw[i]
        direction = first["dir"]
        axis = int(abs(direction[1]) > 0.99)
        cross = 1 - axis
        start = first["bbox"][cross]
        end = first["bbox"][cross + 2]
        boundary = i + 1
        while boundary < len(raw):
            line = raw[boundary]
            box = line["bbox"]
            if line["dir"] != direction or abs(box[cross] + box[cross + 2] - start - end) > 0.48 * (end - start):
                break
            boundary += 1
        if boundary - i > 1:
            group = raw[i:boundary]
            # A detached period at the left edge of the Arabic half of a
            # bilingual line belongs to that half, not to the English below it.
            if boundary == i + 2 and not axis and values[i + 1][1].strip() == ".":
                arabic, sep, other = values[i][1].partition("\n")
                origins = [c["origin"][0] for s in first["spans"] for c in s["chars"] if _is_arabic(c["c"])]
                if (
                    origins
                    and sep
                    and _is_arabic(arabic[-1])
                    and re.search(r"[A-Za-z]", other)
                    and 0 <= min(origins) - group[1]["bbox"][0] <= (end - start) * 0.6
                ):
                    values[i] = (values[i][0], arabic + ".\n" + other)
                    values[i + 1] = (values[i + 1][0], "")
                    i = boundary
                    continue
            fragments = "".join(v[0] for v in values[i:boundary])
            boxes = sorted((segment["bbox"][axis], segment["bbox"][axis + 2]) for segment in group)
            # Overlapping baselines can be separate layers or marginal numbers.
            if any(_is_arabic(c) for c in fragments) and all(
                left[1] <= right[0] + 3.5 for left, right in zip(boxes, boxes[1:])
            ):
                chars = [c for segment in group for span in segment["spans"] for c in span["chars"]]
                combined = _positioned_line(fragments, chars, direction, ligatures)
                if combined != fragments:
                    values[i] = (values[i][0], combined)
                    for j in range(i + 1, boundary):
                        values[j] = (values[j][0], "")
        i = boundary
