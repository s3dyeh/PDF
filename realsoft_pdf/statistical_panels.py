"""Shared native text marks and evidence grids for statistical documents."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal

import pymupdf

from .pdf import Table
from .statistical_checks import literal_number

Rect = pymupdf.Rect


@dataclass(frozen=True)
class Mark:
    x: float
    y: float
    text: str
    size: float
    color: int
    box: tuple

    @property
    def number(self) -> Decimal | None:
        return literal_number(self.text.lstrip("%"))


def marks(native: pymupdf.Page) -> Iterator[Mark]:
    for block in native.get_text("dict", flags=0)["blocks"]:
        for line in block["lines"]:
            for span in line["spans"]:
                text = span["text"].strip().replace("ـ", "")
                if not text:
                    continue
                text = re.sub(r"(?<=\d)،(?=\d{3}\b)", ",", text)
                box = span["bbox"]
                yield Mark((box[0] + box[2]) / 2, span["origin"][1], text, span["size"], span["color"], box)


def grid(n: int, tag: str, box: Rect | tuple, paths: list[list[str]], rows: list[list[str]]) -> Table:
    cells = [[" ".join(p) for p in paths], *rows]
    return Table(
        n,
        f"page:{n}:native:{tag}",
        tuple(box),
        "\n".join(" | ".join(r) for r in cells),
        cells,
        1,
        paths,
        f"page-{n:04d}-{tag}.csv",
    )


def _label(text: str) -> str:
    return re.sub(
        r"\bامل",
        "الم",
        text.replace("األ", "الأ").replace("اإل", "الإ").replace("اال", "الا"),
    )
