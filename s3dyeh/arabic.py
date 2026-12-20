"""Reading order for Arabic OCR. The CTC model scans image columns from left to right."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

import numpy as np

_MIN_GLYPH_CONTRAST = 50
_MIN_WORD_GAP_RATIO = 0.27
_MAX_WORD_GAPS = 15
_MIN_RECOVERY_CONFIDENCE = 0.95

_LTR_RUN = re.compile(r"(?:[+−-](?=\d))?[A-Za-z0-9٠-٩۰-۹]+(?:[ .,:/+_&٫٬−-]+[A-Za-z0-9٠-٩۰-۹]+)*[%٪]?")
_BRACKETS = str.maketrans("()[]{}<>", ")(][}{><")


def has_arabic(text: str) -> bool:
    return not text.isascii() and any(unicodedata.bidirectional(char) == "AL" for char in text)


def reading_order(words: Sequence[str]) -> list[int]:
    """Order physical fragments right to left, keeping adjacent Latin/number fragments together."""
    if not any(map(has_arabic, words)):
        return list(range(len(words)))
    groups: list[list[int]] = []
    previous_ltr = False
    for index, word in enumerate(words):
        ltr = not has_arabic(word)
        if ltr and previous_ltr:
            groups[-1].append(index)
        else:
            groups.append([index])
        previous_ltr = ltr
    return [index for group in reversed(groups) for index in group]


def decode_arabic_ctc(text: str) -> str:
    """Convert visual CTC output once, retaining numeric and Latin runs and combining marks."""
    if not has_arabic(text):
        return text
    units: list[str] = []
    index = 0
    while index < len(text):
        if match := _LTR_RUN.match(text, index):
            units.append(match.group())
            index = match.end()
            continue
        char = text[index]
        if units and unicodedata.combining(char):
            units[-1] += char
        else:
            units.append(char.translate(_BRACKETS))
        index += 1
    logical = "".join(reversed(units))
    return re.sub(r"(?<=[ء-غف-ي])(?=[+−-]?\d+(?:[.,٫٬]\d+)*[%٪])", " ", logical)


def missing_word_crops(image: np.ndarray, text: str) -> list[np.ndarray]:
    """Find clear word gaps when Arabic CTC may have skipped a Latin or numeric run."""
    if not has_arabic(text) or _LTR_RUN.search(text):
        return []
    # Measure gaps against ink height, independent of the crop's surrounding margins.
    gray = image.mean(axis=2, dtype=np.float32)
    low, high = gray.min(), gray.max()
    if high - low < _MIN_GLYPH_CONTRAST:
        return []
    ink = gray < (low + high) / 2
    rows = np.flatnonzero(ink.any(axis=1))
    columns = np.flatnonzero(ink.any(axis=0))
    height = rows[-1] - rows[0] + 1
    gaps = np.flatnonzero(np.diff(columns) - 1 >= max(3, height * _MIN_WORD_GAP_RATIO))
    if len(gaps) < len(text.split()) or len(gaps) > _MAX_WORD_GAPS:
        return []
    cuts = (columns[gaps] + columns[gaps + 1] + 1) // 2
    return list(np.split(image, cuts, axis=1))


def recover_mixed_line(original: tuple[str, float], parts: Sequence[tuple[str, float]]) -> tuple[str, float]:
    """Accept a second reading only when it preserves every original non-space character."""
    words = [word.strip() for word, _ in parts]
    order = reading_order(words)
    arabic = []
    for index in order:
        word, score = words[index], parts[index][1]
        if not word:
            return original
        if has_arabic(word):
            arabic.append(word)
        elif score < _MIN_RECOVERY_CONFIDENCE or not _LTR_RUN.fullmatch(word) or not (word.isascii() or word.isdecimal()):
            return original
    # Multiple adjacent digit fragments can be one value or separate
    # measurements. Don't invent a space or concatenate them.
    if len(arabic) == len(words) or any(a.isdecimal() and b.isdecimal() for a, b in zip(words, words[1:])):
        return original
    # The isolated final word sometimes gains an Urdu full stop. Keep the
    # original punctuation, and still require every other character to match.
    if words[order[-1]].endswith("۔") and not original[0].endswith("۔") and has_arabic(words[order[-1]]):
        words[order[-1]] = words[order[-1]][:-1]
        arabic[-1] = words[order[-1]]
    if "".join(arabic).replace(" ", "") != original[0].replace(" ", ""):
        return original
    return " ".join(words[index] for index in order), original[1]
