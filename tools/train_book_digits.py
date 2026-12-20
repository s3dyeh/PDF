"""Train the Arabic book identifier classifier on manually labelled glyph boxes."""

from __future__ import annotations

import argparse
import base64
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pymupdf

from s3dyeh.book_ocr import BookDigits, digit_feature


def train(pdf: Path, labels: list[dict], holdout: set[int]) -> tuple[dict, dict]:
    samples: list[tuple[int, str, np.ndarray]] = []
    with pymupdf.open(pdf) as document:
        for number in sorted({row["page"] for row in labels}):
            if number in holdout:
                continue
            page = document[number - 1]
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(4, 4), colorspace=pymupdf.csGRAY, alpha=False)
            gray = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width)
            for row in (row for row in labels if row["page"] == number):
                value = row["value"]
                if not value.isascii() or not value.isdigit() or len(value) != len(row["glyphs"]):
                    raise ValueError(f"Invalid glyph label on page {number}")
                for char, (x, y, r, b) in zip(value, row["glyphs"], strict=True):
                    if not 0 <= x < r <= pixmap.width or not 0 <= y < b <= pixmap.height:
                        raise ValueError(f"Glyph outside page {number}")
                    samples.append((number, char, digit_feature(gray[y:b, x:r])))
    feature_array = np.stack([feature for _, _, feature in samples])
    model = {
        "version": 1,
        "labels": [char for _, char, _ in samples],
        "features": base64.b64encode(feature_array.tobytes()).decode("ascii"),
        "training_pages": sorted({page for page, _, _ in samples}),
        "sample_pages": [page for page, _, _ in samples],
        "training_source": "Manual transcription of printed leading hadith identifiers from non-evaluation pages",
    }
    # Leave a complete physical page out of each fold to avoid training on the
    # duplicated identifier in the footnotes of the validation page.
    scores: Counter[str] = Counter()
    for page in model["training_pages"]:
        training = [row for row in samples if row[0] != page]
        features = np.stack([f for _, _, f in training])
        reader = BookDigits({"labels": [c for _, c, _ in training],
                             "features": base64.b64encode(features.tobytes()).decode("ascii")})
        for n, char, feature in samples:
            if n != page:
                continue
            distances = np.mean((reader.features - feature.astype(np.float32) / 255) ** 2, axis=1)
            ranked = sorted((float(distances[reader.labels == c].min()), c) for c in reader.classes)
            found = ranked[0][1] if ranked[0][0] <= .08 and ranked[1][0] - ranked[0][0] >= .012 else None
            scores["withheld" if found is None else "correct" if found == char else "wrong"] += 1
    report = {"training_pages": model["training_pages"], "excluded_pages": sorted(holdout),
              "training_glyphs": len(samples), "class_counts": dict(Counter(model["labels"])),
              "leave_one_page_out": dict(scores)}
    return model, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--holdout-pages", type=int, nargs="+", required=True)
    args = parser.parse_args()
    model, report = train(args.pdf, json.loads(args.labels.read_text(encoding="utf-8")), set(args.holdout_pages))
    args.output.write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
