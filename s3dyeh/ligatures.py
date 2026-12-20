"""Restore multi-letter glyphs and read Arabic words in their physical line positions."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from itertools import groupby
from operator import itemgetter
from typing import TYPE_CHECKING

from . import defaults
from .arabic_copy import _font_tables, _identity_child, _outline, outline_fingerprint
from .resources import YEAR_PATTERN, rules
from .rtl import visual_line

# Extraction tolerances and evidence requirements.
_MIN_DIGIT_RUN_REPAIR_LENGTH = 2
_MIN_REVERSED_LINE_HALF_LENGTH = 2
_MIN_REVERSED_WORD_GLYPHS = 4


_GLYPH_OVERLAP_TOLERANCE = 0.5
_GLYPH_STEP_RATIO = 0.18
_MIN_DESCENDING_FRACTION = 0.4
_VISUAL_GLYPH_WIDTH_RATIO = 0.68
_CROSS_AXIS_TOLERANCE = 0.48
_MAX_ORIGIN_GAP_RATIO = 0.6
_MAX_GLYPH_OVERLAP = 3.5

if TYPE_CHECKING:
    from pymupdf import Page, Rect, TextPage

GlyphPosition = tuple[str, tuple[float, float]]
TextBlock = tuple[float, float, float, float, str, int, int]
TextWord = tuple[float, float, float, float, str, int, int, int]


_EASTERN_DIGIT = re.compile(r"[٠-٩۰-۹]")
_NUMERIC_RUN = re.compile(r"\d(?:[\d.,٬٫:/+\-−]*\d)?")


def _positioned_numbers(text: str, chars: list[dict], direction: tuple[float, float]) -> str:
    """Restore left-to-right digit runs when MuPDF returned visually reversed glyphs.

    Work on each numeric token alone. Never reorder columns, letters or separate
    numbers. A missing or shared origin cannot establish the printed order.
    """
    if len(text) != len(chars) or max(map(abs, direction)) < defaults.AXIS_ALIGNMENT:
        return text
    axis = int(abs(direction[1]) > defaults.AXIS_ALIGNMENT)
    sign = 1 if direction[axis] > 0 else -1

    def restore(match: re.Match[str]) -> str:
        token = match[0]
        if len(token) < _MIN_DIGIT_RUN_REPAIR_LENGTH or not _EASTERN_DIGIT.search(token):
            return token
        run = chars[match.start():match.end()]
        if any(g["synthetic"] or g["c"] != c for c, g in zip(token, run, strict=True)):
            return token
        positions = [sign * g["origin"][axis] for g in run]
        if len(set(positions)) != len(run):
            return token
        return "".join(c for _, c in sorted(zip(positions, token, strict=True)))

    return _NUMERIC_RUN.sub(restore, text)


def numeric_words(page: Page, *, clip: Rect | None = None) -> list[TextWord]:
    """Use the same physical digits for plotted values and native text."""
    words = page.get_text("words", clip=clip) if clip is not None else page.get_text("words")
    if not any(_EASTERN_DIGIT.search(w[4]) for w in words):
        return words
    import pymupdf

    text_page = page.get_textpage(clip=clip, flags=pymupdf.TEXTFLAGS_WORDS)
    corrected = restore_arabic_word_ligatures(page, text_page, words)
    return [(*w[:4], corrected.get(w[5:8], w[4]), *w[5:]) for w in words]


def restore_arabic_blocks(page: Page, text_page: TextPage, blocks: list[TextBlock]) -> dict[int, list[str]]:
    originals = {
        block[5]: block[4].strip() for block in blocks if block[6] == 0 and (_EASTERN_DIGIT.search(block[4]) or any(map(_is_arabic, block[4])))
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
    has_digits = any(_EASTERN_DIGIT.search(w[4]) for w in words)
    if not has_digits and not any(_is_arabic(char) for word in words for char in word[4]):
        return {}
    source_lines: defaultdict[tuple[int, int], list[tuple[int, str]]] = defaultdict(list)
    for _, _, _, _, text, block, line, word_index in words:
        source_lines[(block, line)].append((word_index, text))
    corrected = {}
    for block, lines in _restore_lines(page, text_page, word_splits=source_lines if has_digits else None).items():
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


def _number_words(
    original: str,
    repaired: str,
    words: list[tuple[int, str]],
    chars: list[dict],
    direction: tuple[float, float],
) -> tuple[str, str]:
    """Keep the original bounding box when MuPDF splits a number at a script change."""
    offsets = [i for i, glyph in enumerate(chars) if not glyph["c"].isspace()]
    if len(chars) != len(original) or len(repaired) != len(original):
        return original, repaired
    if "".join(original[i] for i in offsets) != "".join(s for _, s in words):
        return original, repaired
    parts = []
    cursor = 0
    for _, word in words:
        indices = offsets[cursor : cursor + len(word)]
        segment = "".join(repaired[i] for i in indices)
        parts.append(_positioned_numbers(segment, [chars[i] for i in indices], direction))
        cursor += len(word)
    return " ".join(s for _, s in words), " ".join(parts)


def _restore_lines(
    page: Page,
    text_page: TextPage,
    *,
    order_words: bool = False,
    word_splits: dict[tuple[int, int], list[tuple[int, str]]] | None = None,
) -> dict[int, list[tuple[str, str]]]:
    try:
        glyphs = _ligatures_by_position(page)
        if not glyphs and not order_words and word_splits is None:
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
            digits = _EASTERN_DIGIT.search(repaired)
            arabic = order_words and any(map(_is_arabic, repaired))
            if digits or arabic:
                chars = [c for span in spans for c in span]
                if digits and word_splits is not None:
                    words = word_splits.get((block["number"], len(lines)), [])
                    original, repaired = _number_words(original, repaired, words, chars, line["dir"])
                elif digits:
                    repaired = _positioned_numbers(repaired, chars, line["dir"])
                if arabic:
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
            if all(right[1] >= left[2] - _GLYPH_OVERLAP_TOLERANCE for right, left in zip(ordered, ordered[1:])):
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
        if chars[i][0] != ord("ئ") or chars[i - 1][0] != ord(" ") or chars[i - 2][0] != ord("ي"):
            continue
        tail, dot, base = chars[i - 2 : i + 1]
        if max(abs(dot[2][j] - base[2][j]) for j in (0, 1)) > span["size"]:
            continue
        matches.append((tail, dot, base))
    if not matches:
        return []
    result = []
    # SHA-256 prefixes for the two lower dots, upper dot and bare bowl.
    expected = tuple(rules("glyphs")["split_hamza"])
    for ref, _, kind, name, *_ in page.get_fonts():
        if kind != "Type0" or name.split("+")[-1] != span["font"] or not _identity_child(page.parent, ref):
            continue
        tables = _font_tables(page.parent.extract_font(ref)[3] or b"")
        for cluster in matches:
            hashes = tuple(outline_fingerprint(_outline(tables, c[1]) or b"") for c in cluster)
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
    if max(map(abs, direction)) < defaults.AXIS_ALIGNMENT or len(chars) != len(text):
        return text
    # A second paint of the same line must coincide glyph by glyph.
    half = len(chars) // 2
    if (
        half >= _MIN_REVERSED_LINE_HALF_LENGTH
        and text[:half] == text[half:]
        and all(a["origin"] == b["origin"] and a["bbox"] == b["bbox"] for a, b in zip(chars[:half], chars[half:]))
    ):
        text, chars = text[:half], chars[:half]
    axis = int(abs(direction[1]) > defaults.AXIS_ALIGNMENT)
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
    if len(glyphs) == len(text) >= _MIN_REVERSED_WORD_GLYPHS and descending == len(text) - 1 and all(c.isalpha() for c in text):
        threshold = max(1.0, max(sizes) * _GLYPH_STEP_RATIO)
        return text[0] + "".join(
            (" " if prev[0] - cur[1] >= threshold else "") + c for prev, cur, c in zip(glyphs, glyphs[1:], text[1:])
        )
    # A standalone year has only one Arabic suffix, hence no RTL run to measure.
    if len(positions) == 1 and re.fullmatch(r"[.\s\dم]+", text):
        ordered = sorted(glyphs)
        visual = "".join(c for _, _, c in ordered if not c.isspace())
        if re.fullmatch(r"\.?م" + YEAR_PATTERN, visual) and len({x for x, _, _ in ordered}) == len(ordered):
            return visual.lstrip(".")[1:] + "م" + ("." if visual.startswith(".") else "")
    if (
        descending
        and descending >= len(positions) * _MIN_DESCENDING_FRACTION
        and (replacements or re.search(r"[^\s\u0621-\u065f\ufb50-\ufdff\ufe70-\ufefc]", text))
    ):
        physical = visual_line(glyphs, max(1, max(sizes) * _VISUAL_GLYPH_WIDTH_RATIO))
        if physical and Counter("".join(physical.split())) == Counter("".join(text.split())):
            return physical
    return _order_arabic_words(text, chars) if not axis else text


def _combine_fragments(raw: list[dict], values: list[tuple[str, str]], ligatures: dict) -> None:
    """Join nearby fragments on one baseline, retaining line indices for table filtering."""
    i = 0
    while i < len(raw):
        first = raw[i]
        direction = first["dir"]
        axis = int(abs(direction[1]) > defaults.AXIS_ALIGNMENT)
        cross = 1 - axis
        start = first["bbox"][cross]
        end = first["bbox"][cross + 2]
        boundary = i + 1
        while boundary < len(raw):
            line = raw[boundary]
            box = line["bbox"]
            if line["dir"] != direction or abs(box[cross] + box[cross + 2] - start - end) > _CROSS_AXIS_TOLERANCE * (end - start):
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
                    and 0 <= min(origins) - group[1]["bbox"][0] <= (end - start) * _MAX_ORIGIN_GAP_RATIO
                ):
                    values[i] = (values[i][0], arabic + ".\n" + other)
                    values[i + 1] = (values[i + 1][0], "")
                    i = boundary
                    continue
            fragments = "".join(v[0] for v in values[i:boundary])
            boxes = sorted((segment["bbox"][axis], segment["bbox"][axis + 2]) for segment in group)
            # Overlapping baselines can be separate layers or marginal numbers.
            if any(_is_arabic(c) for c in fragments) and all(
                left[1] <= right[0] + _MAX_GLYPH_OVERLAP for left, right in zip(boxes, boxes[1:])
            ):
                chars = [c for segment in group for span in segment["spans"] for c in span["chars"]]
                combined = _positioned_line(fragments, chars, direction, ligatures)
                if combined != fragments:
                    values[i] = (values[i][0], combined)
                    for j in range(i + 1, boundary):
                        values[j] = (values[j][0], "")
        i = boundary
