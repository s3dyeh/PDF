"""Read physical glyph clusters along a PDF baseline, including split Arabic outlines."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from io import BytesIO
from itertools import groupby
from operator import itemgetter
from statistics import median

import numpy as np
import pymupdf
from fontTools.cffLib import CFFFontSet
from fontTools.pens.recordingPen import RecordingPen

from .defaults import BYTE_MAX, RGB_CHANNEL_COUNT
from .digits import numeric_literal
from .resources import rules
from .rtl import visual_line

# Extraction tolerances and evidence requirements.
_ARABIC_PRESENTATION_FORMS_A_START = 0xFB50
_ARABIC_PRESENTATION_FORMS_A_END = 0xFDFF
_ARABIC_PRESENTATION_FORMS_B_START = 0xFE70
_ARABIC_PRESENTATION_FORMS_B_LAST_LETTER = 0xFEFC
_MAX_COLOR_CHANNEL_DELTA = 16
_MIN_COLORED_INK_HEIGHT_POINTS = 10
_MIN_INK_COLOR_SPREAD = 0.2


_BOWLS = rules("glyphs")["split_bowls"]
_BASES = frozenset("".join("".join(pair) for pair in _BOWLS.values()))
_BAD = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_MAX_CFF_BYTES = 2_000_000
_FONT_CACHE = 8
_MIN_WITNESSES = 2
_MAX_JOIN_GAP_EM = 0.09
_SAME_ORIGIN_EM = 0.02
_LINE_TOLERANCE_EM = 0.49
_MAX_GLYPHS = 40000
_PERCENTAGE = re.compile(r"(?:%[+\-]?\d+(?:\.\d+)?|[+\-]?\d+(?:\.\d+)?%)")
_PAINTED_NUMBER = re.compile(r"[+\-]?\d+(?:\.\d+)?")


def covered_percentage_blocks(page: pymupdf.Page, blocks: list[tuple]) -> set[int]:
    """Identify numeric PDF blocks that have been covered and painted over."""
    candidates = [
        (block[5], pymupdf.Rect(block[:4]), value.strip("%"))
        for block in blocks
        if block[6] == 0 and (value := numeric_literal("".join(block[4].split())))
        and _PERCENTAGE.fullmatch(value)
    ]
    if not candidates or page.rotation:
        return set()
    covers = [
        (draw["seqno"], pymupdf.Rect(draw["rect"]))
        for draw in page.get_cdrawings()
        if draw.get("fill_opacity") == 1 and draw.get("fill") == (1, 1, 1)
    ]
    if not covers:
        return set()
    paints = []
    for span in page.get_texttrace():
        if span["type"] != 0 or span["opacity"] != 1 or len(span["color"]) != RGB_CHANNEL_COUNT:
            continue
        value = numeric_literal("".join(chr(char[0]) for char in span["chars"])).strip().strip("%")
        if _PAINTED_NUMBER.fullmatch(value):
            paints.append((span["seqno"], pymupdf.Rect(span["bbox"]), value, span["color"]))
    covered = set()
    for number, rect, value in candidates:
        originals = [paint for paint in paints if paint[2] == value and rect.contains(paint[1])]
        if len(originals) != 1:
            continue
        seq, ink, _, color = originals[0]
        if ink.is_empty or ink.height < _MIN_COLORED_INK_HEIGHT_POINTS or max(color) - min(color) < _MIN_INK_COLOR_SPREAD:
            continue
        occluder = min((order for order, box in covers if order > seq and box.contains(ink)), default=None)
        if occluder is None or not any(
            order > occluder and other != value and other_color != color and box.contains(ink)
            for order, box, other, other_color in paints
        ):
            continue
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=ink, colorspace=pymupdf.csRGB, alpha=False)
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(-1, 3)
        if rgb.size and not np.any(np.all(np.abs(rgb - np.asarray(color) * BYTE_MAX) <= _MAX_COLOR_CHANNEL_DELTA, axis=1)):
            covered.add(number)
    return covered


@dataclass(frozen=True, slots=True)
class Ink:
    left: float
    right: float
    y: float
    size: float
    text: str
    font: str
    gid: int
    restored: bool = False

    @property
    def x(self) -> float:
        return (self.left + self.right) / 2


@lru_cache(maxsize=_FONT_CACHE)
def _cff(data: bytes) -> CFFFontSet:
    fonts = CFFFontSet()
    fonts.decompile(BytesIO(data), None)
    return fonts


def _split_shape(data: bytes, gid: int) -> str | None:
    """A counter inside the bowl and detached ink above it distinguish the four forms."""
    font = _cff(data)[0]
    if not 0 <= gid < len(font.charset):
        return None
    pen = RecordingPen()
    font.CharStrings[font.charset[gid]].draw(pen)
    paths = []
    for op, points in pen.value:
        if op == "moveTo":
            paths.append(pymupdf.Rect(*points[0], *points[0]))
        for x, y in points:
            path = paths[-1]
            path.x0, path.y0 = min(x, path.x0), min(y, path.y0)
            path.x1, path.y1 = max(x, path.x1), max(y, path.y1)
    if not paths:
        return None
    body = max(paths, key=lambda p: p.width * p.height)
    if body.is_empty or not body.y0 <= 0 <= body.y1:
        return None
    holes = [p for p in paths if p is not body and body.contains(p)]
    marks = [p for p in paths if p.y0 > body.y1]
    if len(holes) > 1 or len(paths) != 1 + len(holes) + len(marks):
        return None
    family = "closed" if holes else "open"
    if len(marks) not in (0, 1 if holes else 2):
        return None
    return _BOWLS[family][bool(marks)]


def _join_parts(page: pymupdf.Page, lines: list[list[Ink]]) -> int:
    """Only join an unmapped fragment next to a repeating, same-font Arabic base."""
    pairs = []
    for row in lines:
        for i, (a, b) in enumerate(zip(row, row[1:])):
            if (
                _BAD.fullmatch(b.text)
                and a.text in _BASES
                and a.font == b.font
                and abs(a.size - b.size) < a.size * _MAX_JOIN_GAP_EM
                and abs(b.left - a.right) <= a.size * _MAX_JOIN_GAP_EM
            ):
                pairs.append((row, i, a, b))
    if len(pairs) < _MIN_WITNESSES:
        return 0
    refs = {}
    for ref, extension, _, name, *_ in page.get_fonts():
        if extension == "cff":
            refs.setdefault(name.split("+")[-1], set()).add(ref)
    witnesses = Counter((g.font, g.gid) for _, _, a, b in pairs for g in (a, b))
    shapes = {}
    fonts = {}
    changed = 0
    for row, i, a, b in reversed(pairs):
        candidates = refs.get(a.font, set())
        if len(candidates) != 1 or max(witnesses[a.font, a.gid], witnesses[b.font, b.gid]) < _MIN_WITNESSES:
            continue
        key = b.font, b.gid
        if key not in shapes:
            shapes[key] = None
            try:
                if b.font not in fonts:
                    fonts[b.font] = page.parent.extract_font(next(iter(candidates)))[3]
                data = fonts[b.font]
                if data and len(data) <= _MAX_CFF_BYTES:
                    shapes[key] = _split_shape(data, b.gid)
            except Exception:
                # An unreadable embedded font cannot justify a character substitution.
                continue
        if letter := shapes[key]:
            row[i : i + 2] = [replace(a, text=letter, right=b.right, restored=True)]
            changed += 1
    return changed


def physical_lines(page: pymupdf.Page) -> tuple[pymupdf.Matrix, list[list[Ink]], int]:
    spans = [s for s in page.get_texttrace() if s["type"] in (0, 1) and s["opacity"] > 0]
    directions = Counter()
    for span in spans:
        directions[tuple(round(v) for v in span["dir"])] += len(span["chars"])
    identity = pymupdf.Matrix(1, 1)
    if not directions or directions.total() > _MAX_GLYPHS:
        return identity, [], 0
    direction, _ = directions.most_common(1)[0]
    dx, dy = direction
    if abs(dx) + abs(dy) != 1:
        return identity, [], 0
    matrix = pymupdf.Matrix(dx, -dy, dy, dx, 0, 0)
    rect = page.rect * page.derotation_matrix * matrix
    matrix.e, matrix.f = -rect.x0, -rect.y0
    glyphs = []
    accents = {}
    ligatures = set()
    for span in spans:
        if tuple(round(v) for v in span["dir"]) != direction:
            continue
        for origin, group in groupby(span["chars"], key=itemgetter(2)):
            for cp, gid, _, bbox in group:
                box = pymupdf.Rect(bbox) * matrix
                key = (span["font"], origin)
                char = chr(cp)
                # The reader may encode a joined Arabic cluster as one presentation
                # form. Expand only these glyphs, preserving numeric symbols and units.
                if _ARABIC_PRESENTATION_FORMS_A_START <= cp <= _ARABIC_PRESENTATION_FORMS_A_END or _ARABIC_PRESENTATION_FORMS_B_START <= cp <= _ARABIC_PRESENTATION_FORMS_B_LAST_LETTER:
                    char = unicodedata.normalize("NFKC", char)
                if gid >= 0 and box.is_empty:
                    parts = unicodedata.normalize("NFD", char)
                    if len(parts) > 1 and unicodedata.combining(parts[-1]):
                        accents[key] = parts[0], char
                    continue
                if key in accents:
                    base, marked = accents.pop(key)
                    if base == char:
                        char = marked
                    elif char in ("ل", "لا") and base == "ا":
                        # Some CFF fonts paint the hamza at the origin of a
                        # lam-alef but map the whole outline to lam alone.
                        ligatures.add((span["font"], gid))
                        char = "ل" + marked
                if gid < 0:
                    if glyphs and glyphs[-1].font == span["font"]:
                        previous = glyphs[-1]
                        if (
                            (previous.font, previous.gid) in ligatures
                            and previous.text.startswith("ل")
                            and char == "ا"
                            and len(previous.text) > 1
                        ):
                            continue
                        glyphs[-1] = replace(previous, text=previous.text + char)
                    continue
                glyphs.append(
                    Ink(box.x0, box.x1, (pymupdf.Point(origin) * matrix).y, box.height, char, span["font"], gid)
                )
    if not glyphs:
        return matrix, [], 0
    if ligatures:
        # Only apply an unmarked form to the same witnessed glyph in the same font.
        glyphs = [replace(g, text="لا") if g.text == "ل" and (g.font, g.gid) in ligatures else g for g in glyphs]
    tolerance = median(g.size for g in glyphs) * _LINE_TOLERANCE_EM
    lines: list[list[Ink]] = []
    for glyph in sorted(glyphs, key=lambda g: g.y):
        if not lines or glyph.y - lines[-1][0].y > tolerance:
            lines.append([])
        lines[-1].append(glyph)
    lines = [sorted(line, key=lambda g: g.left) for line in lines if any(g.text.strip() for g in line)]
    repaired = _join_parts(page, lines) if any(_BAD.search(g.text) for g in glyphs) else 0
    return matrix, lines, repaired


def read_cell(chars: list[Ink]) -> str:
    if not chars:
        return ""
    # A space painted within the previous glyph is padding, not a word boundary.
    ink = []
    for i, g in enumerate(chars):
        if g.text.isspace():
            if i and g.right <= chars[i - 1].right:
                continue
            if i + 1 < len(chars) and abs(g.left - chars[i + 1].left) <= g.size * _SAME_ORIGIN_EM:
                continue
        ink.append((g.left, g.right, g.text))
    text = visual_line(ink, median(g.size for g in chars))
    return unicodedata.normalize("NFC", text).strip()
