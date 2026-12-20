"""Keep PDF list items attached to their original positioned source blocks."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pdfplumber.page import Page
    from pymupdf import Matrix

    from .tables import Bounds, PdfGrid

_BULLET_CHARACTERS = "•◦▪▫‣\u2043"
_BULLETS = frozenset(_BULLET_CHARACTERS)
_MIN_LIST_ITEMS = 2
_MIN_LIST_BLOCK_OVERLAP = 0.7
_LIST_ALIGNMENT_TOLERANCE = 5.0
_MAX_LIST_ITEM_GAP = 60.0
_MAX_TAGGED_LIST_ITEMS = 256
_FRAME_ROWS = 2
_VISIBLE_MARKER = re.compile(rf"^([{_BULLET_CHARACTERS}]|\d{{1,3}}[.)])(?:\s|$)")
_TRAILING_MARKER = re.compile(rf"([{_BULLET_CHARACTERS}])\s*$")


@dataclass(frozen=True)
class TaggedListItem:
    bounds: Bounds
    level: int
    container: int
    label: str


def is_decorative_list_frame(grid: PdfGrid) -> bool:
    """Reject a page frame whose one spanning cell holds independent paragraphs."""
    if len(grid.row_cells) != _FRAME_ROWS or len(grid.cells) != _FRAME_ROWS:
        return False
    occupied = [cell for cell in grid.row_cells[-1] if cell is not None]
    if len(occupied) != 1:
        return False
    left, top, right, bottom = occupied[0]
    content = " ".join(grid.cells[-1])
    return (
        (left, right, bottom) == (grid.bounds[0], grid.bounds[2], grid.bounds[3])
        and bottom - top > top - grid.bounds[1]
        and sum(char in _BULLETS for char in content) >= _MIN_LIST_ITEMS
    )


def _tag_nodes(elements: list[dict]) -> Iterator[dict]:
    for element in elements:
        if element.get("type") != "L":
            yield element
            yield from _tag_nodes(element.get("children", []))


def tagged_list_items(page: Page) -> list[TaggedListItem]:
    # Overview and report pages visibly carry these marker glyphs. Gate the more
    # expensive tagged-structure pass, whose ParentTree can also be malformed.
    chars = page.chars
    if sum(char.get("text") in _BULLETS for char in chars) < _MIN_LIST_ITEMS:
        return []
    by_mcid: defaultdict[int, list[dict]] = defaultdict(list)
    for char in chars:
        if isinstance(mcid := char.get("mcid"), int) and char.get("text", "").strip():
            by_mcid[mcid].append(char)
    if not by_mcid:
        return []
    items: list[TaggedListItem] = []
    origin_x, origin_y = page.bbox[:2]
    container_count = 0

    def marks(elements: list[dict]) -> list[dict]:
        return [
            char for node in _tag_nodes(elements) for mcid in node.get("mcids", []) for char in by_mcid.get(mcid, ())
        ]

    def visit(elements: list[dict], level: int, container: int) -> None:
        nonlocal container_count
        for element in elements:
            kind = element.get("type")
            children = element.get("children", [])
            if kind == "L":
                container_count += 1
                visit(children, level + 1, container_count)
                continue
            if kind == "LI" and level:
                label_glyphs = marks([child for child in children if child.get("type") == "Lbl"])
                label = "".join(char["text"] for char in label_glyphs).strip()
                body_glyphs = marks([child for child in children if child.get("type") == "LBody"])
                if label_glyphs and body_glyphs and _VISIBLE_MARKER.fullmatch(label):
                    glyphs = [*label_glyphs, *body_glyphs]
                    items.append(
                        TaggedListItem(
                            (
                                min(char["x0"] for char in glyphs) - origin_x,
                                min(char["top"] for char in glyphs) - origin_y,
                                max(char["x1"] for char in glyphs) - origin_x,
                                max(char["bottom"] for char in glyphs) - origin_y,
                            ),
                            level,
                            container,
                            label,
                        )
                    )
            visit(children, level, container)

    try:
        visit(page.structure_tree or [], 0, 0)
    except (
        AttributeError,
        IndexError,
        KeyError,
        RuntimeError,
        StopIteration,
        TypeError,
        ValueError,
    ):
        return []
    return items if len(items) <= _MAX_TAGGED_LIST_ITEMS else []


def _mark_item(blocks: list[dict], level: int, label: str, container_locator: str) -> None:
    item_locator = blocks[0]["locator"]
    for index, block in enumerate(blocks):
        block["locatorJson"].update(
            kind="list_item" if index == 0 else "list_item_continuation",
            listLevel=level,
            listLevelBase=1,
            listLabel=label,
            listContainerLocator=container_locator,
            listItemLocator=item_locator,
        )


def _visible_pdf_list_items(blocks: list[dict], rotation: Matrix) -> None:
    from pymupdf import Rect

    groups: list[list[tuple[dict, str, float, float, float, bool]]] = []
    for block in blocks:
        if block["locatorJson"].get("listItemLocator"):
            continue
        first = block["textContent"].split("\n", 1)[0].strip()
        marker = _VISIBLE_MARKER.match(first)
        at_right = marker is None
        if marker is None:
            marker = _TRAILING_MARKER.search(first)
        if marker is None:
            continue
        box = Rect(block["locatorJson"]["bbox"]) * rotation
        indent = box.x1 if at_right else box.x0
        label = marker[1]
        item = (block, label, indent, box.y0, box.y1, at_right)
        for group in groups:
            _, previous, anchor, _, bottom, from_right = group[-1]
            ordered = (
                label[:-1].isdecimal()
                and previous[:-1].isdecimal()
                and (label[-1] == previous[-1] and int(label[:-1]) == int(previous[:-1]) + 1)
            )
            if (
                from_right == at_right
                and abs(indent - anchor) <= _LIST_ALIGNMENT_TOLERANCE
                and -_LIST_ALIGNMENT_TOLERANCE <= box.y0 - bottom <= _MAX_LIST_ITEM_GAP
                and ((label in _BULLETS and label == previous) or ordered)
            ):
                group.append(item)
                break
        else:
            groups.append([item])
    for group in groups:
        if len(group) < _MIN_LIST_ITEMS:
            continue
        for block, label, *_ in group:
            _mark_item([block], 1, label, group[0][0]["locator"])


def link_pdf_list_items(blocks: list[dict], tagged: list[TaggedListItem], rotation: Matrix) -> None:
    from pymupdf import Rect

    regions = [(item, Rect(item.bounds)) for item in tagged]
    matches: defaultdict[TaggedListItem, list[dict]] = defaultdict(list)
    for block in blocks:
        box = Rect(block["locatorJson"]["bbox"]) * rotation
        area = box.get_area()
        candidates = [
            item for item, region in regions if area and (region & box).get_area() >= _MIN_LIST_BLOCK_OVERLAP * area
        ]
        if len(candidates) == 1:
            matches[candidates[0]].append(block)

    first_item: dict[int, str] = {}
    for item in tagged:
        evidence = matches[item]
        if evidence and any(item.label in block["textContent"] for block in evidence):
            locator = first_item.setdefault(item.container, evidence[0]["locator"])
            _mark_item(evidence, item.level, item.label, locator)
    _visible_pdf_list_items(blocks, rotation)
