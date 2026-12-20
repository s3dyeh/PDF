"""Create a small synthetic PDF for the examples; no model weights are required."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf


def write_sample(path: Path) -> None:
    if path.exists():
        raise FileExistsError(path)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=500)
        page.insert_text((50, 45), "Annual inventory report")
        page.insert_text((50, 68), "The following table shows units by item and year.")
        for y in (90, 115, 140, 165):
            page.draw_line((50, y), (350, y))
        for x in (50, 190, 270, 350):
            page.draw_line((x, 90), (x, 165))
        for i, row in enumerate((("Item", "2024", "2025"), ("Apples", "120", "135"), ("Oranges", "80", "90"))):
            for x, text in zip((55, 195, 275), row, strict=True):
                page.insert_text((x, 108 + i * 25), text, fontsize=10)
        page.insert_text((50, 210), "Source: synthetic example data.")
        pdf.save(path)


@contextmanager
def example_source(path: Path | None) -> Iterator[Path]:
    if path is not None:
        yield path
        return
    with TemporaryDirectory(prefix="s3dyeh-example-") as directory:
        sample = Path(directory) / "inventory.pdf"
        write_sample(sample)
        yield sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    write_sample(args.destination)
    print(args.destination)


if __name__ == "__main__":
    main()
