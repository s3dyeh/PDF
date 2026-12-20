"""Read visually positioned Arabic table glyphs in logical reading order."""

from __future__ import annotations

import re
import unicodedata
from html import escape
from operator import itemgetter
from statistics import median
from typing import TYPE_CHECKING

from pdfplumber.utils import cluster_objects, extract_text

# Extraction tolerances and evidence requirements.
_MIN_ROW_NUMBER_ALIGNMENT_COLUMNS = 2
_MIN_RTL_REVIEW_LINES = 3


_MIN_RUN_BREAK = 14
_RUN_BREAK_EM = 1.65
_MIN_WORD_GAP = 0.45
_WORD_GAP_EM = 0.12
_EXPLICIT_SPACE_GAP = 0.15

if TYPE_CHECKING:
    from pdfplumber.table import Table

    from .tables import Bounds

_LINE_TOLERANCE = 3


def _has_arabic(text: str) -> bool:
    return any(unicodedata.bidirectional(char) == "AL" for char in text)


def _within(glyph: dict, bounds: Bounds) -> bool:
    left, top, right, bottom = bounds
    x = (glyph["x0"] + glyph["x1"]) / 2
    y = (glyph["top"] + glyph["bottom"]) / 2
    return left <= x < right and top <= y < bottom


# Latin identifiers and numeric expressions are physical left-to-right islands.
_PART = r"[A-Za-z\d]+(?:[.:/@_+٬٫,−-][A-Za-z\d]+)*"
_ISLAND = re.compile(rf"{_PART}(?:(?:\.? +| +[-–/&] +|(?<=[A-Za-z]), +(?=[A-Za-z])){_PART})*")


def _from_visual(text: str) -> str:
    """The input contains reversed Arabic clusters and forward numbers."""

    def island(m: re.Match) -> str:
        return m[0][::-1]

    # Some fonts encode a closing parenthesis at the right end, others at the left.
    for left, right in ("()", "[]", "⁽⁾"):
        if left in text and text.find(left) < text.find(right):
            text = text.translate(str.maketrans(left + right, right + left))
    text = re.sub(r"(?<![\w.])([+\-−])(\d+(?:[.,٫٬]\d+)*)(?![\w.])", r"\2\1", text)
    result = _ISLAND.sub(island, text)[::-1].strip()
    result = re.sub(r"([%٪])\s*([+−-]?\d+(?:[.,٫٬]\d+)*)", r"\2\1", result)
    result = re.sub(r"(?<=\d) +([%٪])", r"\1", result)
    result = re.sub(r" +([،؛؟:,.!)\]])", r"\1", result)
    result = re.sub(r"([(\[]) +", r"\1", result)
    result = re.sub(r"(?<=[ء-غف-ي])(?=[+−-]?\d+(?:[.,٫٬]\d+)*[%٪])", " ", result)
    result = re.sub(r"\s+-:$", " :-", result)
    result = re.sub(r"^(\d+(?:\.\d+)*)\s*-\s*(?=[\u0621-\u064a])", r"\1 - ", result)
    result = re.sub(r"(?<=[\u0621-\u064a])(?=[A-Za-z])|(?<=[A-Za-z])(?=[\u0621-\u064a])", " ", result)
    return re.sub(r" +", " ", result)


def visual_line(glyphs: list[tuple[float, float, str]], size: float) -> str:
    """Read positioned glyph clusters, separating widely spaced bilingual labels."""
    ink = sorted((g for g in glyphs if g[2]), key=lambda g: g[0])
    if not ink:
        return ""
    # An accent's origin is often inside its base glyph. Reversing the
    # individual characters would attach it to the next letter on the right.
    marks = [(x, end, s) for x, end, s in ink if unicodedata.combining(s[0])]
    if marks:
        ink = [g for g in ink if not unicodedata.combining(g[2][0])]
        for x, end, mark in marks:
            center = (x + end) / 2
            bases = [
                (abs(center - (a + b) / 2), i) for i, (a, b, s) in enumerate(ink) if a <= center <= b and _has_arabic(s)
            ]
            if bases:
                _, i = min(bases)
                a, b, s = ink[i]
                ink[i] = (a, b, s + mark)
            else:
                ink.append((x, end, mark))
        ink.sort(key=lambda g: g[0])
    sections = []
    part = []
    edge = ink[0][0]
    blank = None
    previous_x = None
    for x, end, token in ink:
        if token.isspace():
            blank = x
            continue
        gap = x - edge
        if gap > max(_MIN_RUN_BREAK, size * _RUN_BREAK_EM) and part:
            sections.append("".join(part))
            part = []
        # Some embedded Arabic fonts have ink boxes wider than their advance.
        # An actual space with its own origin still separates the two letters.
        between_letters = (
            blank is not None
            and previous_x is not None
            and previous_x < blank < x
            and part
            and _has_arabic(part[-1])
            and _has_arabic(token)
        )
        separated = gap > max(_MIN_WORD_GAP, size * _WORD_GAP_EM) or (blank is not None and gap > _EXPLICIT_SPACE_GAP) or between_letters
        if part and separated and not unicodedata.combining(token[0]):
            part.append(" ")
        blank = None
        previous_x = x
        part.append(token[::-1] if _has_arabic(token) else token)
        edge = max(edge, end)
    sections.append("".join(part))
    return "\n".join(
        _from_visual(t) if _has_arabic(t) else re.sub(r"^\)\s*(.*?)\s*\($", r"(\1)", t) for t in reversed(sections)
    )


def _logical_line(glyphs: list[dict]) -> str:
    if not any(_has_arabic(g["text"]) for g in glyphs):
        # Units on their own line in an Arabic cell can use mirrored glyphs.
        return re.sub(r"^\)\s*([A-Za-z][A-Za-z0-9./-]*)\s*\($", r"(\1)", extract_text(glyphs))
    return visual_line([(g["x0"], g["x1"], g["text"]) for g in glyphs], median(g["size"] for g in glyphs))


def align_row_number(row: list[str]) -> None:
    """Disambiguate a mirrored item number from a minus sign using the opposite label."""
    if len(row) < _MIN_ROW_NUMBER_ALIGNMENT_COLUMNS:
        return
    marker = re.match(r"^(\d+(?:\.\d+)*)\s+-\s+[A-Za-z]", row[0])
    if marker and row[-1].startswith("-" + marker[1] + " ") and _has_arabic(row[-1]):
        row[-1] = marker[1] + " - " + row[-1][len(marker[1]) + 2 :]


def restore_arabic_table_order(table: Table, cells: list[list[str]]) -> None:
    for row, values in zip(table.rows, cells, strict=True):
        if not any(_has_arabic(value) for value in values):
            continue
        row_glyphs = [glyph for glyph in table.page.chars if _within(glyph, row.bbox)]
        for index, (bounds, value) in enumerate(zip(row.cells, values, strict=True)):
            if bounds is None or not _has_arabic(value):
                continue
            cell_glyphs = [glyph for glyph in row_glyphs if _within(glyph, bounds)]
            if cell_glyphs and all(glyph["upright"] for glyph in cell_glyphs):
                lines = cluster_objects(cell_glyphs, itemgetter("doctop"), _LINE_TOLERANCE)
                # Numbered row labels can be vertically centered beside two
                # lines of Arabic. Keep their marker before the whole label.
                marker = ""
                if len(lines) >= _MIN_RTL_REVIEW_LINES:
                    for j, line in enumerate(lines[1:-1], 1):
                        match = re.fullmatch(r"\.\s*(\d{1,3})", _logical_line(line).strip())
                        if match and min(c["x0"] for c in line) > max(
                            (c["x1"] for c in cell_glyphs if _has_arabic(c["text"])), default=float("inf")
                        ):
                            marker = match[1] + ". "
                            lines.pop(j)
                            break
                values[index] = marker + "\n".join(_logical_line(line) for line in lines)
        align_row_number(values)


_DISPLAY_LTR = re.compile(
    r"(?:[A-Za-z]+(?:[.-][A-Za-z]+)*\.?(?: +[A-Za-z]+(?:[.-][A-Za-z]+)*\.?)* +)?[+−-]?\d+(?:[.,٬٫:/−-]\d+)*(?:[%٪]|[⁰¹²³⁴⁵⁶⁷⁸⁹])?|[A-Za-z]+(?:[./_-][A-Za-z\d]+)*\.?(?: +[A-Za-z]+(?:[.-][A-Za-z\d]+)*\.?)*"
)


def bidi_html(text: str) -> str:
    """Isolate identifiers and signed values in HTML without adding controls to copied evidence."""
    if not _has_arabic(text):
        return escape(text)
    result = []
    end = 0
    for m in _DISPLAY_LTR.finditer(text):
        result.append(escape(text[end : m.start()]))
        result.append('<bdi dir="ltr">' + escape(m[0]) + "</bdi>")
        end = m.end()
    return "".join(result) + escape(text[end:])
