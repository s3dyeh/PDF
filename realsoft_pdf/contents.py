"""Recover a printed contents grid when the PDF merges its page and table numbers."""

from __future__ import annotations

import re
from dataclasses import replace

import pymupdf

from .pdf import Page, Table


def recover_contents(native: pymupdf.Page, page: Page) -> Page:
    text = native.get_text()
    if not re.search(r"table\s+of\s+contents", text, re.I) and "جدول المحتويات" not in text:
        # Some PDFs contain the heading as outlines, but retain the column names.
        if not ("رقم الجدول" in text and "رقم الصفحة" in text):
            return page
    try:
        grids = native.find_tables().tables
    except (RuntimeError, ValueError):
        return page
    for head in grids:
        if head.row_count != 1 or head.col_count != 4:
            continue
        boxes = head.rows[0].cells
        if any(box is None for box in boxes):
            continue
        headings = [native.get_text(clip=pymupdf.Rect(box)).strip() for box in boxes]
        if not ("CONTENTS" in headings[0].upper() and "TABLE" in headings[1].upper() and "PAGE" in headings[2].upper()):
            continue
        for body in grids:
            if body.col_count != 3 or body.row_count < 4 or not 0 <= body.bbox[1] - head.bbox[3] < 15:
                continue
            if abs(body.bbox[0] - head.bbox[0]) > 2 or abs(body.bbox[2] - head.bbox[2]) > 2:
                continue
            rows = []
            for row in body.rows:
                if any(box is None for box in row.cells):
                    break
                left, middle, right = [native.get_text(clip=pymupdf.Rect(box)).strip() for box in row.cells]
                numbers = middle.split()
                if (
                    len(numbers) != 2
                    or not re.fullmatch(r"\d+[A-Za-z]?", numbers[0])
                    or not numbers[1].isdigit()
                    or not left
                    or not right
                ):
                    break
                rows.append([" ".join(left.split()), *numbers, " ".join(right.split())])
            if len(rows) != body.row_count or len({r[1] for r in rows}) != len(rows):
                continue
            bound = pymupdf.Rect(head.bbox) | pymupdf.Rect(body.bbox)
            if any(
                b.bbox
                and (pymupdf.Rect(b.bbox) & bound).get_area() > 0.1 * pymupdf.Rect(b.bbox).get_area()
                and not bound.contains(pymupdf.Rect(b.bbox))
                for b in page.blocks
                if b.kind == "table"
            ):
                continue
            cells = [headings, *rows]
            n = page.page_idx + 1
            table = Table(
                n,
                f"page:{n}:native:contents",
                tuple(bound),
                "\n".join(" | ".join(row) for row in cells),
                cells,
                1,
                [["Contents"], ["Table No."], ["Page No."], ["المحتويات"]],
                f"page-{n:04d}-contents.csv",
            )
            blocks = [b for b in page.blocks if not b.bbox or not bound.contains(pymupdf.Rect(b.bbox))]
            blocks.append(table)
            blocks.sort(key=lambda b: b.bbox[1] if b.bbox else 0)
            return replace(page, blocks=blocks, text="\n\n".join(b.text for b in blocks if b.text))
    return page
