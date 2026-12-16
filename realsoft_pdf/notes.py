"""Link evidence blocks to their immediately preceding PDF table."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .book import normalize_for_search

if TYPE_CHECKING:
    from pymupdf import Matrix, Rect

_MAX_NOTE_CHARACTERS = 600
_MAX_NOTE_GAP = 18.0
_EDGE_TOLERANCE = 2.0
_MIN_HORIZONTAL_OVERLAP = 0.75
_NOTE_PREFIX = re.compile(
    r"^(?:(?:\((?:\d{1,3}|\*{1,3})\)|\*{1,3})\s*)?"
    r"(?:notes?|footnotes?|ملاحظ[ةه]|ملاحظات|مالحظ[ةه]|مالحظات|(?:ال)?مصدر|المصادر)\s*:"
)
_REPORTING_CAVEAT = re.compile(
    r"\bno\s+reading\s+was\s+recorded\b|"
    r"\bdata\b[^.\n]{0,90}\b(?:not\s+available|unavailable)|"
    r"لم\s+يتم\s+تسجيل\s+قراءة|البيانات\s+غير\s+مت(?:وفر|اح)[ةه]|تم تحديث البيانات للاعوام السابقة",
    re.I,
)


def attach_table_note_locators(tables: list[dict], blocks: list[dict], rotation: Matrix) -> None:
    """Retain the note's own citation and leave the table rows and original boxes intact."""
    if not tables:
        return

    from pymupdf import Rect

    table_bounds = [Rect(unit["locatorJson"]["bbox"]) for unit in tables]
    notes = []
    for block in blocks:
        text = block["textContent"]
        if len(text) > _MAX_NOTE_CHARACTERS:
            continue
        key = normalize_for_search(text)
        if not (_NOTE_PREFIX.match(key) or _REPORTING_CAVEAT.search(key)):
            continue

        bounds = Rect(block["locatorJson"]["bbox"]) * rotation
        candidates = sorted(
            (abs(bounds.y0 - table.y1), index)
            for index, table in enumerate(table_bounds)
            if _fits_below_table(bounds, table)
        )
        if candidates and (len(candidates) == 1 or candidates[1][0] - candidates[0][0] > _EDGE_TOLERANCE):
            notes.append((bounds.y0, bounds.x0, candidates[0][1], block["locator"]))

    for _, _, index, locator in sorted(notes):
        tables[index]["locatorJson"].setdefault("noteBlockLocators", []).append(locator)


def _fits_below_table(note: Rect, table: Rect) -> bool:
    # Table boxes use display coordinates. The transformed note may slightly touch the grid.
    gap = note.y0 - table.y1
    overlap = min(note.x1, table.x1) - max(note.x0, table.x0)
    return (
        note.width > 0
        and note.y1 > table.y1
        and -_EDGE_TOLERANCE <= gap <= _MAX_NOTE_GAP
        and overlap >= _MIN_HORIZONTAL_OVERLAP * note.width
    )
