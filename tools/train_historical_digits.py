"""Train historical Arabic digit prototypes from corroborated printed observations."""

from __future__ import annotations

import argparse
import base64
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pymupdf

from s3dyeh import Table
from s3dyeh.historical_digits import HistoricalDigits, glyph_components, glyph_feature
from s3dyeh.scanned_tables import _edition_match
from s3dyeh.statistical_checks import literal_number


def load_tables(path: Path) -> list[Table]:
    return [
        Table(
            t["page"],
            t["locator"],
            tuple(t["bbox"]),
            t["text"],
            t["cells"],
            t["headerRowCount"],
            t["columnHeaderPaths"],
            "digits.csv",
            column_edges=t["columnEdges"],
            value_boxes=t.get("valueBoxes", {}),
            requires_review=t["requires_review"],
        )
        for page in json.loads(path.read_text(encoding="utf-8"))
        for t in page["tables"]
    ]


def collect(pdf: pymupdf.Document, arabic: list[Table], english: list[Table]) -> list[tuple[int, str, np.ndarray]]:
    samples = []
    for table in arabic:
        matching = [(other, match[1]) for other in english if (match := _edition_match(table, other))]
        if len(matching) != 1:
            continue
        reference, pairs = matching[0]
        for index in range(len(table.cells) - table.header_row_count):
            r, s = table.header_row_count + index, reference.header_row_count + index
            for c, j in pairs:
                value = literal_number(table.cells[r][c])
                if (
                    value is None
                    or value != literal_number(reference.cells[s][j])
                    or f"{r}:{c}" not in table.value_boxes
                ):
                    continue
                printed = reference.cells[s][j].replace(",", "").replace("−", "-").replace("–", "-").replace("٫", ".")
                if printed.startswith("-"):
                    printed = printed[1:] + "-"
                if not all(char in "0123456789.-" for char in printed):
                    continue
                page = pdf[table.page_number - 1]
                box = (pymupdf.Rect(table.value_boxes[f"{r}:{c}"]) + (-0.3, -0.3, 0.3, 0.3)) & page.rect
                pix = page.get_pixmap(matrix=pymupdf.Matrix(4, 4), clip=box, colorspace=pymupdf.csGRAY, alpha=False)
                gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
                components = glyph_components(gray)
                if len(components) != len(printed):
                    continue
                for label, (x1, y1, x2, y2, _) in zip(printed, components, strict=True):
                    if label != "-":
                        samples.append((table.page_number, label, gray[y1:y2, x1:x2].copy()))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--arabic", type=Path, required=True)
    parser.add_argument("--english", type=Path, required=True)
    parser.add_argument("--holdout-page", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    with pymupdf.open(args.pdf) as pdf:
        samples = collect(pdf, load_tables(args.arabic), load_tables(args.english))
    training = [(label, crop) for page, label, crop in samples if page not in args.holdout_page]
    testing = [(label, crop) for page, label, crop in samples if page in args.holdout_page]
    labels = [label for label, _ in training]
    features = np.stack([glyph_feature(crop) for _, crop in training])
    model = {
        "version": 1,
        "labels": labels,
        "features": base64.b64encode(features.tobytes()).decode("ascii"),
        "training_pages": sorted({page for page, _, _ in samples if page not in args.holdout_page}),
        "holdout_pages": args.holdout_page,
    }
    reader = HistoricalDigits(model)
    scores = Counter()
    for label, crop in testing:
        reading = reader.classify(crop)
        scores["withheld" if reading is None else "correct" if reading[0] == label else "wrong"] += 1
    report = {
        "training_glyphs": len(training),
        "heldout_glyphs": len(testing),
        "class_counts": dict(Counter(labels)),
        "training_pages": model["training_pages"],
        "heldout_pages": args.holdout_page,
        **scores,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
