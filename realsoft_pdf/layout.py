"""Local document layout inference and reading order for PDF blocks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np
import pymupdf
import yaml
from PIL import Image as PILImage


@dataclass(frozen=True)
class Region:
    label: str
    box: pymupdf.Rect
    score: float


class Layout:
    """PP-DocLayoutV2, shared across the selected pages of one document."""

    def __init__(self, assets: Path) -> None:
        import onnxruntime as ort

        settings = yaml.safe_load((assets / "layout.yml").read_text(encoding="utf-8"))
        self.labels = settings["label_list"]
        self.height, self.width = next(op["target_size"] for op in settings["Preprocess"] if op["type"] == "Resize")
        if not 1 <= self.width <= 4096 or not 1 <= self.height <= 4096:
            raise ValueError("Unsupported layout input dimensions")
        from .runtime import onnx_providers

        providers = onnx_providers()
        options = ort.SessionOptions()
        if providers[0] == "DmlExecutionProvider":
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = 2
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(assets / "layout.onnx"), options, providers=providers)

    def detailed(self, page: pymupdf.Page) -> list[Region]:
        """Supplement the full-page pass with overlapping high-resolution tiles."""
        result = self.regions(page)
        w, h = page.rect.width, page.rect.height
        for x in (0, 0.4 * w):
            for y in (0, 0.4 * h):
                clip = pymupdf.Rect(x, y, x + 0.6 * w, y + 0.6 * h)
                for item in self.regions(page, clip):
                    if item.score < 0.65 or item.label not in {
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
                    if any(abs(a - b) < 3 and abs(b - c) > 3 for a, b, c in zip(box, clip, page.rect, strict=True)):
                        continue
                    if any(
                        (box & old.box).get_area() > 0.55 * min(box.get_area(), old.box.get_area())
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
        zoom = min(5, 2200 / max(area.width, area.height))
        pix = page.get_pixmap(clip=clip, matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
        sample = PILImage.frombytes("RGB", (pix.width, pix.height), pix.samples).resize(
            (self.width, self.height), PILImage.Resampling.LANCZOS
        )
        values = np.asarray(sample, dtype=np.float32) / 255
        feed = {
            "image": values.transpose(2, 0, 1)[None],
            "scale_factor": np.array([[self.height / pix.height, self.width / pix.width]], np.float32),
            "im_shape": np.array([[self.height, self.width]], np.float32),
        }
        boxes, counts = self.session.run(None, {i.name: feed[i.name] for i in self.session.get_inputs()})
        if boxes.ndim != 2 or boxes.shape[1] != 8 or counts.size != 1 or int(counts[0]) != len(boxes):
            raise ValueError("Invalid layout detector output")
        regions = []
        for row in sorted(boxes, key=lambda r: (r[6], -r[7])):
            if not np.isfinite(row).all() or not 0 <= row[0] < len(self.labels):
                continue
            label = self.labels[int(row[0])]
            if row[1] < (0.4 if label in {"text", "paragraph_title", "doc_title", "vertical_text"} else 0.45):
                continue
            box = (
                pymupdf.Rect(
                    *((float(n) + shift) / zoom for n, shift in zip(row[2:6], (pix.x, pix.y) * 2, strict=True))
                )
                & page.rect
            )
            if box.is_empty:
                continue
            region = Region(label, box, float(row[1]))
            for i, existing in enumerate(regions):
                if (box & existing.box).get_area() >= 0.9 * max(box.get_area(), existing.box.get_area()):
                    if existing.score < region.score:
                        regions[i] = region
                    break
            else:
                regions.append(region)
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
        overlap = area / max(0.01, min(box.get_area(), region.box.get_area()))
        value = overlap * region.score
        if overlap >= 0.55 and value > score:
            best, score = index, value
    return best


def aligned_cells(items: list[tuple[pymupdf.Rect, str]]) -> list[list[str]] | None:
    """Recover a rectangular grid only when separate text boxes agree across rows."""
    if not 6 <= len(items) <= 4096:
        return None
    rows = []
    for box, text in sorted(items, key=lambda pair: pair[0].y0 + pair[0].y1):
        if box.is_empty or not text.strip():
            return None
        if rows:
            prev = rows[-1][0][0]
            overlap = min(prev.y1, box.y1) - max(prev.y0, box.y0)
            if overlap >= 0.5 * min(prev.height, box.height):
                rows[-1].append((box, text))
                continue
        rows.append([(box, text)])
    if len(rows) < 3 or len(rows[0]) < 2 or any(len(row) != len(rows[0]) for row in rows):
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
