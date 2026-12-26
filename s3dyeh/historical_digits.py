"""Independent glyph recognition for older printed Arabic statistical numerals."""

from __future__ import annotations

import base64
import json
import re
from functools import lru_cache
from importlib.resources import files

import numpy as np
from PIL import Image

from .digits import printed_numeric_ink

FEATURE_SIZE = 20
_MAX_DISTANCE = 0.06
_MIN_CLASS_MARGIN = 0.012
_MIN_COMPONENT_PIXELS = 3


def glyph_feature(image: np.ndarray) -> np.ndarray:
    """Normalize an ink glyph without distorting its aspect ratio."""
    mask = np.asarray(image < 180, dtype=np.uint8) * 255
    rows, cols = np.where(mask)
    if not len(rows):
        return np.zeros(FEATURE_SIZE * FEATURE_SIZE, dtype=np.uint8)
    mask = mask[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    height, width = mask.shape
    scale = (FEATURE_SIZE - 2) / max(height, width)
    resized = np.asarray(
        Image.fromarray(mask).resize(
            (max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.BILINEAR
        )
    )
    feature = np.zeros((FEATURE_SIZE, FEATURE_SIZE), dtype=np.uint8)
    y, x = (FEATURE_SIZE - resized.shape[0]) // 2, (FEATURE_SIZE - resized.shape[1]) // 2
    feature[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return feature.ravel()


def glyph_components(image: np.ndarray, threshold: int = 180) -> list[tuple[int, int, int, int, int]]:
    """Return physical, eight-connected ink components in left-to-right order."""
    pending = set(zip(*np.where(image < threshold)))
    components = []
    while pending:
        stack = [pending.pop()]
        points = []
        while stack:
            y, x = stack.pop()
            points.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    neighbor = (y + dy, x + dx)
                    if neighbor in pending:
                        pending.remove(neighbor)
                        stack.append(neighbor)
        if len(points) < _MIN_COMPONENT_PIXELS:
            continue
        ys, xs = zip(*points)
        components.append((min(xs), min(ys), max(xs) + 1, max(ys) + 1, len(points)))
    return sorted(components, key=lambda box: (box[0] + box[2]) / 2)


def _glyph_columns(image: np.ndarray, threshold: int) -> list[tuple[int, int, int, int]]:
    """Group split strokes in the same x slot and omit long rules and minus strokes."""
    columns: list[tuple[int, int, int, int]] = []
    for left, top, right, bottom, _ in glyph_components(image, threshold):
        if right - left >= 2.5 * (bottom - top):
            continue
        if columns and left < columns[-1][2]:
            a, b, c, d = columns.pop()
            columns.append((min(a, left), min(b, top), max(c, right), max(d, bottom)))
        else:
            columns.append((left, top, right, bottom))
    return columns


class HistoricalDigits:
    """A locally trained nearest-prototype classifier for individual ink glyphs."""

    def __init__(self, model: dict) -> None:
        self.labels = np.array(model["labels"])
        samples = np.frombuffer(base64.b64decode(model["features"]), dtype=np.uint8)
        self.features = samples.reshape(-1, FEATURE_SIZE * FEATURE_SIZE).astype(np.float32) / 255
        if len(self.labels) != len(self.features):
            raise ValueError("Invalid historical digit model")
        self.classes = sorted(set(self.labels))

    def classify(self, crop: np.ndarray) -> tuple[str, float] | None:
        ys, xs = np.where(crop < 180)
        if not len(xs):
            return None
        crop = crop[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        height, width = crop.shape
        if height <= 0 or width <= 0:
            return None
        # Old Arabic tables print the minus sign after the digits. Its
        # horizontal stroke is substantially wider than any digit glyph.
        if width >= 2.5 * height and height <= 8:
            return "-", 0.01
        if height >= 1.8 * width and width >= 4 and height >= 8:
            ys, xs = np.where(crop < 180)
            if np.corrcoef(xs, ys)[0, 1] < -0.8:
                return "/", 0.015
        feature = glyph_feature(crop).astype(np.float32) / 255
        differences = np.mean((self.features - feature) ** 2, axis=1)
        ranks = sorted((float(differences[self.labels == label].min()), label) for label in self.classes)
        distance, label = ranks[0]
        if distance > _MAX_DISTANCE or ranks[1][0] - distance < _MIN_CLASS_MARGIN:
            return None
        return str(label), distance

    def _decode_component(self, crop: np.ndarray, typical_height: float) -> tuple[str, float] | None:
        single = self.classify(crop)
        if single is not None and single[0] == "-":
            return single
        if single is not None and crop.shape[1] <= 0.95 * typical_height:
            return single
        if crop.shape[1] < 0.7 * typical_height:
            return single
        # Ink can touch at the radix or between adjacent numerals. Check
        # possible cuts against independently learned glyph appearances.
        projection = (crop < 180).sum(axis=0)
        candidates = []
        if single is not None:
            candidates.append((single[0], single[1]))
        for cut in range(3, crop.shape[1] - 2):
            if projection[cut] > max(2, 0.32 * typical_height):
                continue
            first, second = self.classify(crop[:, :cut]), self.classify(crop[:, cut:])
            if first and second:
                candidates.append((first[0] + second[0], (first[1] + second[1]) / 2 + 0.012))
        return min(candidates, key=lambda item: item[1]) if candidates else None

    def read(self, image: np.ndarray, threshold: int = 180) -> str | None:
        components = glyph_components(image, threshold)
        if not components or len(components) > 14:
            return None
        heights = np.array([b - t for _, t, _, b, _ in components])
        typical = float(np.percentile(heights, 75))
        if typical < 4:
            return None
        main = [box for box in components if box[3] - box[1] >= 0.45 * typical]
        if not main:
            return None
        top, bottom = min(box[1] for box in main), max(box[3] for box in main)
        main_area = float(np.median([box[4] for box in main]))
        parts = []
        for left, y, right, end, area in components:
            if end < top - 0.25 * typical or y > bottom + 0.25 * typical:
                if area <= 4:
                    continue
                return None
            width, height = right - left, end - y
            # Detached ink above a digit or radix is printing noise when it
            # occupies the same horizontal slot as a much larger component.
            if area < 0.20 * main_area and any(
                min(right, other[2]) - max(left, other[0]) >= 0.5 * width and (end <= other[1] or y >= other[3])
                for other in main
            ):
                continue
            if parts and parts[-1] == "-" and area < 0.12 * main_area and max(width, height) < 0.30 * typical:
                continue
            found = self._decode_component(image[y:end, left:right], typical)
            if found is None and (
                max(width, height) <= 0.65 * typical
                and area >= 0.20 * main_area
                and area >= 0.42 * width * height
                and top <= y + height / 2 <= bottom
            ):
                found = ("0", 0.04)
            if found is None:
                return None
            parts.append(found[0])
        text = printed_numeric_ink("".join(parts))
        if re.fullmatch(r"-?\d+(?:\.\d+)?|\d{2,4}[/\-]\d{2,4}", text):
            return text
        return None

    def decimal_fragments(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, int] | None:
        """Locate a low, left-curling radix glyph relative to its neighboring printed digits."""
        supported = []
        for threshold in (150, 170, 190):
            columns = _glyph_columns(image, threshold)
            if not 3 <= len(columns) <= 14:
                continue
            height = float(np.percentile([bottom - top for _, top, _, bottom in columns], 75))
            if height < 4:
                continue
            bodies = [box for box in columns if box[3] - box[1] >= 0.67 * height]
            top, baseline = (float(np.median([box[i] for box in bodies])) for i in (1, 3))
            options = []
            for i, (left, upper, right, bottom) in enumerate(columns[1:-1], 1):
                width, size = right - left, bottom - upper
                if not (upper >= top + 0.1 * height and bottom >= baseline + 0.05 * height
                        and 0.48 * height <= size <= 1.1 * height and 0.32 * size <= width <= size):
                    continue
                glyph = image[upper:bottom, left:right]
                rows, cols = np.where(glyph < threshold)
                band = max(1, round(size * 0.35))
                head, tail = cols[rows < band], cols[rows >= size - band]
                if head.size and tail.size and head.mean() - tail.mean() >= 0.08 * width:
                    classified = self.classify(glyph)
                    if classified is None or classified[0] == ".":
                        options.append(i)
            if len(options) != 1:
                continue
            index = options[0]
            supported.append((columns[index], columns[:index], columns[index + 1:]))
        if not supported:
            return None
        marks = [entry[0] for entry in supported]
        if min(box[2] for box in marks) <= max(box[0] for box in marks):
            return None
        _, left, right = supported[0]

        def fragment(boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
            x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
            x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
            return image[max(0, y0 - 1):y1 + 1, x0:x1]

        return fragment(left), fragment(right), len(supported)


@lru_cache(maxsize=1)
def historical_digits() -> HistoricalDigits | None:
    resource = files("s3dyeh").joinpath("resources", "historical_arabic_digits.json")
    if not resource.is_file():
        return None
    return HistoricalDigits(json.loads(resource.read_text(encoding="utf-8")))
