"""Local document layout inference and reading order for PDF blocks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np
import pymupdf
import yaml
from PIL import Image as PILImage

from . import defaults
from .layout_v4 import decode_regions
from .resources import message
from .runtime import LAYOUT_CONFIG, LAYOUT_MODEL, inference_sessions

# Extraction tolerances and evidence requirements.
_MIN_LAYOUT_TABLE_COLUMNS = 2
_CLIP_EDGE_TOLERANCE_POINTS = 3
_MIN_LAYOUT_TABLE_ROWS = 3
_TEXT_SCORE_BOUNDARY_SLACK = 0.0001


_TILE_OFFSETS = (0, 0.4)
TILE_COUNT = len(_TILE_OFFSETS) ** 2
_TILE_SPAN = 0.6
_MIN_TILE_SCORE = 0.65
_MIN_REGION_OVERLAP = 0.55
_MAX_ZOOM = 5
_INFERENCE_EDGE = 2200
_MIN_TEXT_SCORE = 0.4
_MIN_GRAPHIC_SCORE = 0.45
_MIN_REGION_AREA = 0.01
_MIN_ROW_OVERLAP = 0.5


@dataclass(frozen=True)
class Region:
    label: str
    box: pymupdf.Rect
    score: float


class Layout:
    """PP-DocLayoutV4, shared across the selected pages of one document."""

    def __init__(self, assets: Path) -> None:
        settings = yaml.safe_load((assets / LAYOUT_CONFIG).read_text(encoding="utf-8"))
        if settings.get("Global", {}).get("model_name") != "PP-DocLayoutV4":
            raise ValueError(message("error.invalid_layout_detector_output"))
        self.labels = settings["label_list"]
        self.height, self.width = next(op["target_size"] for op in settings["Preprocess"] if op["type"] == "Resize")
        if not 1 <= self.width <= defaults.MAX_LAYOUT_EDGE or not 1 <= self.height <= defaults.MAX_LAYOUT_EDGE:
            raise ValueError(message("error.unsupported_layout_input_dimensions"))
        (self.session,) = inference_sessions(assets, LAYOUT_MODEL)

    def detailed(self, page: pymupdf.Page, *, base: list[Region] | None = None) -> list[Region]:
        """Supplement the full-page pass with overlapping high-resolution tiles."""
        result = self.regions(page) if base is None else list(base)
        w, h = page.rect.width, page.rect.height
        for x in (v * w for v in _TILE_OFFSETS):
            for y in (v * h for v in _TILE_OFFSETS):
                clip = pymupdf.Rect(x, y, x + _TILE_SPAN * w, y + _TILE_SPAN * h)
                for item in self.regions(page, clip):
                    if item.score < _MIN_TILE_SCORE or item.label not in {
                        "table",
                        "image",
                        "chart",
                        "formula",
                        "display_formula",
                        "seal",
                        "figure_title",
                        "inline_formula",
                    }:
                        continue
                    box = item.box
                    if any(abs(a - b) < _CLIP_EDGE_TOLERANCE_POINTS and abs(b - c) > _CLIP_EDGE_TOLERANCE_POINTS for a, b, c in zip(box, clip, page.rect, strict=True)):
                        continue
                    if any(
                        (box & old.box).get_area() > _MIN_REGION_OVERLAP * min(box.get_area(), old.box.get_area())
                        for old in result
                        if old.label == item.label or old.label in {"table", "image", "chart", "display_formula"}
                    ):
                        continue
                    result.append(item)
        return result

    def regions(self, page: pymupdf.Page, clip: pymupdf.Rect | None = None) -> list[Region]:
        if page.rect.is_empty:
            return []
        area = clip or page.rect
        zoom = min(_MAX_ZOOM, _INFERENCE_EDGE / max(area.width, area.height))
        pix = page.get_pixmap(clip=clip, matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
        sample = PILImage.frombytes("RGB", (pix.width, pix.height), pix.samples).resize(
            (self.width, self.height), PILImage.Resampling.LANCZOS
        )
        values = np.asarray(sample, dtype=np.float32) / defaults.BYTE_MAX
        feed = {
            "image": values.transpose(2, 0, 1)[None],
            "scale_factor": np.array([[self.height / pix.height, self.width / pix.width]], np.float32),
            "im_shape": np.array([[self.height, self.width]], np.float32),
        }
        outputs = self.session.run(None, {i.name: feed[i.name] for i in self.session.get_inputs()})
        regions = []
        for label, score, bounds in decode_regions(outputs, self.labels, pix.width, pix.height, _MIN_TEXT_SCORE - _TEXT_SCORE_BOUNDARY_SLACK):
            if score < (_MIN_TEXT_SCORE if label in {"text", "paragraph_title", "doc_title", "vertical_text"} else _MIN_GRAPHIC_SCORE):
                continue
            box = (
                pymupdf.Rect(
                    *((float(n) + shift) / zoom for n, shift in zip(bounds, (pix.x, pix.y) * 2, strict=True))
                )
                & page.rect
            )
            if box.is_empty:
                continue
            regions.append(Region(label, box, score))
        return regions


def match_region(box: pymupdf.Rect, regions: list[Region], kind: str) -> int | None:
    """Match only like objects. Keep unmatched content in its geometric reading position."""
    best = None
    score = 0.0
    for index, region in enumerate(regions):
        visual = region.label in {"image", "chart", "seal", "header_image", "footer_image"}
        if visual != (kind == "image") or (region.label == "table") != (kind == "table"):
            continue
        area = (box & region.box).get_area()
        overlap = area / max(_MIN_REGION_AREA, min(box.get_area(), region.box.get_area()))
        value = overlap * region.score
        if overlap >= _MIN_REGION_OVERLAP and value > score:
            best, score = index, value
    return best


def aligned_cells(items: list[tuple[pymupdf.Rect, str]]) -> list[list[str]] | None:
    """Recover a rectangular grid only when separate text boxes agree across rows."""
    if not defaults.MIN_LAYOUT_LABELS <= len(items) <= defaults.MAX_LAYOUT_LABELS:
        return None
    rows = []
    for box, text in sorted(items, key=lambda pair: pair[0].y0 + pair[0].y1):
        if box.is_empty or not text.strip():
            return None
        if rows:
            prev = rows[-1][0][0]
            overlap = min(prev.y1, box.y1) - max(prev.y0, box.y0)
            if overlap >= _MIN_ROW_OVERLAP * min(prev.height, box.height):
                rows[-1].append((box, text))
                continue
        rows.append([(box, text)])
    if len(rows) < _MIN_LAYOUT_TABLE_ROWS or len(rows[0]) < _MIN_LAYOUT_TABLE_COLUMNS or any(len(row) != len(rows[0]) for row in rows):
        return None
    for row in rows:
        row.sort(key=lambda pair: pair[0].x0)
    columns = list(zip(*rows, strict=True))
    for left, right in zip(columns, columns[1:]):
        if max(box.x1 for box, _ in left) >= min(box.x0 for box, _ in right):
            return None
    for col in columns:
        tolerance = median(box.height for box, _ in col)
        if max(box.x0 for box, _ in col) > min(box.x1 for box, _ in col) + tolerance:
            return None
    return [[text for _, text in row] for row in rows]
