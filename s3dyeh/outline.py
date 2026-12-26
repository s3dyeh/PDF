"""Resolve physical PDF structure from bookmarks or verified printed contents rows."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from typing import TYPE_CHECKING, Literal
from unicodedata import normalize

import pymupdf

from .resources import VOCABULARY

if TYPE_CHECKING:
    from pymupdf import Document, Page

OutlineKind = Literal["chapter", "section", "subsection"]
Bounds = tuple[float, float, float, float]

_CONTENTS = re.compile(VOCABULARY["contents_pattern"])
_NUMBER_COLUMN = re.compile(VOCABULARY["page_number_pattern"])
_HEADING = re.compile(
    VOCABULARY["heading_pattern"],
    re.IGNORECASE,
)
_KINDS: dict[str, OutlineKind] = VOCABULARY["outline_levels"]
_DEPTH = {"chapter": 1, "section": 2, "subsection": 3}
_FOLIO = re.compile(r"\d{1,5}")
_MAX_CONTENTS_LOOKAHEAD = 64
_CONTENTS_SCAN_GAP = 4
_MAX_HEADING_LENGTH = 240
_MAX_HEADER_DEPTH = 8
_PAGE_COLUMN_TOLERANCE = 0.035
_MARGIN_FRACTION = 0.095
_MIN_LINE_OVERLAP = 0.6
_MIN_OUTLINE_ENTRIES = 2
_FOLIO_SEQUENCE_LOOKAROUND = 6  # local physical pages on each side
_MIN_UNANCHORED_SEQUENCE_NEIGHBORS = 2


@dataclass(frozen=True)
class _Line:
    text: str
    source: Bounds
    visible: Bounds


@dataclass(frozen=True)
class OutlineEntry:
    title: str
    kind: OutlineKind
    host_page: int
    ordinal: int
    target: int
    depth: int
    bounds: Bounds | None = None
    label: str = ""

    @property
    def locator(self) -> str:
        return f"page:{self.host_page}:outline:{self.ordinal}"

    def reference(self) -> dict[str, str]:
        return {"title": self.title, "kind": self.kind, "locator": self.locator}


def _fold(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().replace("ـ", "").split())


def _lines(page: Page) -> list[_Line]:
    rotation = page.rotation_matrix
    flags = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE
    blocks = page.get_textpage(flags=flags).extractDICT()["blocks"]
    return [
        _Line(text, tuple(line["bbox"]), tuple(pymupdf.Rect(line["bbox"]) * rotation))
        for block in blocks
        for line in block.get("lines", ())
        if (text := "".join(span["text"] for span in line["spans"]).strip())
    ]


def _typed_heading(text: str) -> tuple[OutlineKind, str] | None:
    match = _HEADING.fullmatch(text)
    if match and len(match["title"]) <= _MAX_HEADING_LENGTH:
        return _KINDS[match["kind"].casefold()], match["title"].strip()
    return None


def _same_line(left: Bounds, right: Bounds) -> bool:
    overlap = min(left[3], right[3]) - max(left[1], right[1])
    target_height = min(left[3] - left[1], right[3] - right[1])
    return target_height > 0 and overlap >= _MIN_LINE_OVERLAP * target_height


def _contents_entries(page: Page, lines: list[_Line]) -> list[OutlineEntry]:
    if not any(_CONTENTS.fullmatch(_fold(line.text)) for line in lines):
        return []
    columns = [line for line in lines if _NUMBER_COLUMN.fullmatch(_fold(line.text))]
    if len(columns) != 1:
        return []
    column = columns[0].visible
    center = (column[0] + column[2]) / 2
    tolerance = page.rect.width * _PAGE_COLUMN_TOLERANCE
    numbers = [
        line
        for line in lines
        if _FOLIO.fullmatch(line.text)
        and line.visible[1] >= column[3]
        and abs((line.visible[0] + line.visible[2]) / 2 - center) <= tolerance
    ]
    entries: list[OutlineEntry] = []
    for line in sorted(lines, key=lambda item: item.visible[1]):
        heading = _typed_heading(line.text)
        if heading is None or line.visible[1] < column[3]:
            continue
        aligned = [number for number in numbers if _same_line(line.visible, number.visible)]
        if len(aligned) != 1 or (folio := int(aligned[0].text)) < 1:
            continue
        kind, title = heading
        bounds = tuple(pymupdf.Rect(line.source) | pymupdf.Rect(aligned[0].source))
        entries.append(OutlineEntry(title, kind, page.number + 1, len(entries), folio, _DEPTH[kind], bounds, line.text))
    return entries


def _bookmark_entries(document: Document) -> list[OutlineEntry]:
    try:
        bookmarks = document.get_toc()
    except (RuntimeError, ValueError, IndexError):
        return []
    entries: list[OutlineEntry] = []
    for ordinal, (depth, original_label, target) in enumerate(bookmarks):
        label = original_label.strip()
        if not (label and len(label) <= _MAX_HEADING_LENGTH and 1 <= target <= len(document)):
            continue
        if not 1 <= depth <= _MAX_HEADER_DEPTH:
            continue
        heading = _typed_heading(label)
        kind, title = heading or ("section" if depth == 1 else "subsection", label)
        entries.append(OutlineEntry(title, kind, target, ordinal, target, depth, label=label))
    return entries if _in_order(entries) else []


def _in_order(entries: list[OutlineEntry]) -> bool:
    return all(left.target <= right.target for left, right in pairwise(entries))


class PdfDocumentOutline:
    """Decode one outline per requested PDF range, without scanning all its body pages."""

    def __init__(self, document: Document) -> None:
        self._document = document
        self._lines = lru_cache(maxsize=_MAX_CONTENTS_LOOKAHEAD)(self._page_lines)
        self._candidates = lru_cache(maxsize=_MAX_CONTENTS_LOOKAHEAD)(self._margin_folios)
        self._folio = lru_cache(maxsize=_MAX_CONTENTS_LOOKAHEAD)(self._verified_folio)
        entries = _bookmark_entries(document)
        self._printed = not entries
        if self._printed:
            entries = self._printed_entries()
        self.entries = tuple(entries)
        self._anchors: dict[int, list[OutlineEntry]] = defaultdict(list)
        self._paths: list[tuple[int, list[dict[str, str]]]] = []
        stack: list[OutlineEntry] = []
        for entry in entries:
            self._anchors[entry.host_page].append(entry)
            while stack and stack[-1].depth >= entry.depth:
                stack.pop()
            stack.append(entry)
            self._paths.append((entry.target, [item.reference() for item in stack]))

    @property
    def uses_printed_contents(self) -> bool:
        return self._printed

    def _page_lines(self, index: int) -> list[_Line]:
        try:
            return _lines(self._document[index])
        except (RuntimeError, ValueError, IndexError):
            return []

    def _printed_entries(self) -> list[OutlineEntry]:
        entries: list[OutlineEntry] = []
        last_contents = None
        for index in range(min(len(self._document), _MAX_CONTENTS_LOOKAHEAD)):
            if last_contents is not None and index - last_contents > _CONTENTS_SCAN_GAP:
                break
            found = _contents_entries(self._document[index], self._lines(index))
            if found:
                entries.extend(found)
                last_contents = index
        return entries if len(entries) >= _MIN_OUTLINE_ENTRIES and _in_order(entries) else []

    def _margin_folios(self, index: int) -> frozenset[int]:
        if not 0 <= index < len(self._document):
            return frozenset()
        page = self._document[index]
        width, height = page.rect.width, page.rect.height
        folios = set()
        for line in self._lines(index):
            left, top, right, bottom = line.visible
            if _FOLIO.fullmatch(line.text) and (
                right <= width * _MARGIN_FRACTION
                or left >= width * (1 - _MARGIN_FRACTION)
                or bottom <= height * _MARGIN_FRACTION
                or top >= height * (1 - _MARGIN_FRACTION)
            ):
                if (folio := int(line.text)) > 0:
                    folios.add(folio)
        return frozenset(folios)

    def _sequence_support(self, index: int, folio: int) -> tuple[int, int]:
        """Count consecutive visible folios and unambiguous anchors in a local run."""
        neighbors = 0
        anchors = int(len(self._candidates(index)) == 1)
        for direction in (-1, 1):
            for distance in range(1, _FOLIO_SEQUENCE_LOOKAROUND + 1):
                step = direction * distance
                candidates = self._candidates(index + step)
                if folio + step not in candidates:
                    break
                neighbors += 1
                anchors += int(len(candidates) == 1)
        return neighbors, anchors

    def _verified_folio(self, index: int) -> int | None:
        """Prefer the unique consecutive sequence over other margin numerals."""
        candidates = self._candidates(index)
        ranked = sorted((self._sequence_support(index, folio), folio) for folio in candidates)
        if not ranked:
            return None
        support, folio = ranked[-1]
        neighbors, anchors = support
        if not neighbors or (len(ranked) > 1 and ranked[-2][0] == support):
            return None
        if not anchors and neighbors < _MIN_UNANCHORED_SEQUENCE_NEIGHBORS:
            return None
        return folio

    def _path_at(self, target: int) -> list[dict[str, str]]:
        return next((path for start, path in reversed(self._paths) if target >= start), [])

    def _between_anchors(self, index: int) -> dict:
        """Fill a missing folio only when nearby verified pages establish its context."""
        before = next(
            ((distance, folio) for distance in range(1, _FOLIO_SEQUENCE_LOOKAROUND + 1)
             if (folio := self._folio(index - distance)) is not None),
            None,
        )
        after = next(
            ((distance, folio) for distance in range(1, _FOLIO_SEQUENCE_LOOKAROUND + 1)
             if (folio := self._folio(index + distance)) is not None),
            None,
        )
        if before is None or after is None:
            return {}
        left_distance, left_folio = before
        right_distance, right_folio = after
        expected = left_folio + left_distance
        candidates = self._candidates(index)
        if expected == right_folio - right_distance and (not candidates or expected in candidates):
            path = self._path_at(expected)
            if path:
                return {"documentOutline": path, **({"printedPage": expected} if expected in candidates else {})}
        # An unnumbered page between pages in the same section can inherit
        # their context without claiming a printed page number.
        left_path, right_path = self._path_at(left_folio), self._path_at(right_folio)
        if not candidates and left_path and left_path == right_path:
            return {"documentOutline": left_path}
        return {}

    def anchors_at(self, page: int) -> list[OutlineEntry]:
        return self._anchors.get(page, [])

    def context_at(self, page: int) -> dict:
        if not self._paths or (self._printed and self.anchors_at(page)):
            return {}
        if not self._printed:
            path = self._path_at(page)
            return {"documentOutline": path} if path else {}
        folio = self._folio(page - 1)
        if folio is None:
            return self._between_anchors(page - 1)
        path = self._path_at(folio)
        return {"documentOutline": path, "printedPage": folio} if path else {}
