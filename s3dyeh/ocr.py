"""CPU text detection and Arabic CTC recognition using local ONNX weights."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pymupdf
import yaml
from PIL import Image

from . import defaults, usage
from .arabic import decode_arabic_ctc, missing_word_crops, recover_mixed_line
from .extract import MAX_RENDERED_PAGE_EDGE
from .resources import message
from .runtime import DETECTION_MODEL, RECOGNITION_CONFIG, RECOGNITION_MODEL, inference_sessions
from .scan import space_arabic_digits

# Extraction tolerances and evidence requirements.
_MIN_OCR_LINE_HEIGHT_PIXELS = 4
_MIN_OCR_LINE_WIDTH_PIXELS = 4


_DETECTOR_MEAN = [0.485, 0.456, 0.406]
_DETECTOR_STD = [0.229, 0.224, 0.225]
_LINE_RETRY_SCALES = ((4, 2.0), (5, 2.6))
_DETECTION_THRESHOLD = 0.30
_COLUMN_GAP_HEIGHTS = 1.6
_MIN_REGION_SCORE = 0.50
_REGION_PADDING_RATIO = 0.7
_MAX_RECOGNITION_WIDTH = 3200
_RECOGNITION_HEIGHT = 48
_MIN_RECOGNITION_WIDTH = 320
_PIXEL_MIDPOINT = 127.5
_MIN_RETRY_SCORE = 0.88
_MAX_LINE_ZOOM = 4.0
_PAGE_ZOOM = 2.0
_MODEL_STRIDE = 32
_MAX_DETECTED_LINES = 512
_MIN_RETRY_CANDIDATE_SCORE = 0.45

MAX_LINE_RETRIES = 8
MIN_LINE_SCORE = 0.65
STRONG_LINE_SCORE = 0.85


def _spans(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _regions(scores: np.ndarray) -> Iterator[tuple[int, int, int, int]]:
    """Join nearby words but separate wide gaps between columns."""
    mask = scores >= _DETECTION_THRESHOLD
    h, w = mask.shape
    for top, bottom in _spans(mask.any(axis=1)):
        height = bottom - top
        if height < _MIN_OCR_LINE_HEIGHT_PIXELS:
            continue
        columns = np.flatnonzero(mask[top:bottom].any(axis=0))
        for run in np.split(columns, np.flatnonzero(np.diff(columns) > _COLUMN_GAP_HEIGHTS * height) + 1):
            left, right = run[0], run[-1] + 1
            if right - left < _MIN_OCR_LINE_WIDTH_PIXELS:
                continue
            region = scores[top:bottom, left:right]
            if float(region[region >= _DETECTION_THRESHOLD].mean()) < _MIN_REGION_SCORE:
                continue
            pad = round(height * _REGION_PADDING_RATIO)
            yield max(0, left - pad), max(0, top - pad), min(w, right + pad), min(h, bottom + pad)


class ArabicOCR:
    """Load the detector and recognizer once per isolated extraction worker."""

    def __init__(self, directory: Path) -> None:
        self.detector, self.recognizer = inference_sessions(directory, DETECTION_MODEL, RECOGNITION_MODEL)
        config = yaml.safe_load((directory / RECOGNITION_CONFIG).read_text(encoding="utf8"))
        self.symbols = ["", *config["PostProcess"]["character_dict"], " "]
        if self.recognizer.get_outputs()[0].shape[-1] != len(self.symbols):
            raise ValueError(message("error.the_ocr_dictionary_does_not_match"))

    def _recognize(self, crop: np.ndarray, *, visual_order: bool = False) -> tuple[str, float]:
        width = max(1, min(_MAX_RECOGNITION_WIDTH, round(crop.shape[1] * _RECOGNITION_HEIGHT / crop.shape[0])))
        pixels = np.asarray(Image.fromarray(crop).resize((width, _RECOGNITION_HEIGHT)), dtype=np.float32)
        batch = np.zeros((1, 3, _RECOGNITION_HEIGHT, max(width, _MIN_RECOGNITION_WIDTH)), dtype=np.float32)
        batch[0, :, :, :width] = pixels[:, :, ::-1].transpose(2, 0, 1) / _PIXEL_MIDPOINT - 1
        usage.count("onnx_recognition")
        scores = self.recognizer.run(None, {self.recognizer.get_inputs()[0].name: batch})[0][0]
        ids = scores.argmax(axis=1)
        keep = (ids != 0) & (ids != np.r_[-1, ids[:-1]])
        if not keep.any():
            return "", 0.0
        text = "".join(self.symbols[i] for i in ids[keep])
        return (text if visual_order else decode_arabic_ctc(text)).strip(), float(scores.max(axis=1)[keep].mean())

    def read_cell(self, page: pymupdf.Page, box: pymupdf.Rect, angle: int) -> str:
        """Accept only consistent, high-confidence reads of a damaged cell at two resolutions."""
        reads = []
        for zoom, padding in _LINE_RETRY_SCALES:
            clip = (box + (-padding, -padding, padding, padding)) & page.rect
            if clip.is_empty or max(clip.width, clip.height) * zoom > MAX_RENDERED_PAGE_EDGE:
                return ""
            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(zoom, zoom).prerotate(angle), clip=clip, alpha=False, colorspace=pymupdf.csRGB
            )
            image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            text, confidence = self._recognize(image)
            if not text or confidence < _MIN_RETRY_SCORE:
                return ""
            reads.append(text)
        return reads[0] if reads[0] == reads[1] else ""

    @staticmethod
    def _crop_line(page: pymupdf.Page, rect: pymupdf.Rect) -> np.ndarray | None:
        if rect.is_empty:
            return None
        scale = min(_MAX_LINE_ZOOM, (MAX_RENDERED_PAGE_EDGE - 1) / max(rect.width, rect.height))
        image = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=rect, colorspace=pymupdf.csRGB, alpha=False)
        if not image.width or not image.height:
            return None
        return np.frombuffer(image.samples, dtype=np.uint8).reshape(image.height, image.width, 3)

    def _confirm_mixed(self, page: pymupdf.Page, rect: pymupdf.Rect, original: tuple[str, float]) -> tuple[str, float]:
        crop = self._crop_line(page, rect)
        parts = missing_word_crops(crop, original[0]) if crop is not None else []
        return recover_mixed_line(original, [self._recognize(part) for part in parts]) if parts else original

    def _retry_line(self, page: pymupdf.Page, rect: pymupdf.Rect, original: str) -> tuple[str, float]:
        """Require agreement with the first reading before promoting a weak line."""
        crop = self._crop_line(page, rect)
        if crop is None:
            return "", 0.0
        text, score = self._recognize(crop)
        if score >= STRONG_LINE_SCORE and " ".join(text.split()) == " ".join(original.split()):
            return text, score
        return "", 0.0

    def lines(self, page: pymupdf.Page, *, zoom: float = _PAGE_ZOOM, clip: pymupdf.Rect | None = None) -> Iterator[dict[str, Any]]:
        bounds = page.rect if clip is None else clip
        scale = min(zoom, MAX_RENDERED_PAGE_EDGE / max(bounds.width, bounds.height))
        image = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip, colorspace=pymupdf.csRGB, alpha=False)
        width, height = (
            max(_MODEL_STRIDE, round(n / _MODEL_STRIDE) * _MODEL_STRIDE) for n in (image.width, image.height)
        )
        pixels = Image.frombytes("RGB", (image.width, image.height), image.samples)
        data = np.asarray(pixels.resize((width, height)), dtype=np.float32)[:, :, ::-1] / defaults.BYTE_MAX
        data -= np.array(_DETECTOR_MEAN, dtype=np.float32)
        data /= np.array(_DETECTOR_STD, dtype=np.float32)
        batch = data.transpose(2, 0, 1)[None]
        usage.count("onnx_detection")
        scores = self.detector.run(None, {self.detector.get_inputs()[0].name: batch})[0][0, 0]
        h, w = scores.shape
        retries = 0
        transform = pymupdf.Rect(0, 0, 1, 1).torect(bounds)
        to_page = page.rect.torect(pymupdf.Rect(0, 0, defaults.COORDINATE_SCALE, defaults.COORDINATE_SCALE))
        for index, box in enumerate(_regions(scores)):
            if index >= _MAX_DETECTED_LINES:
                yield {"page_idx": page.number, "type": "ocr_review", "issue": "line_limit"}
                break
            relative = [float(value / size) for value, size in zip(box, (w, h, w, h), strict=True)]
            bounds = tuple(round(f * n) for f, n in zip(relative, pixels.size * 2, strict=True))
            crop = np.asarray(pixels.crop(bounds))
            original = self._recognize(crop)
            parts = missing_word_crops(crop, original[0])
            text, score = original
            region = pymupdf.Rect(*relative) * transform
            retried = False
            if parts:
                candidate = recover_mixed_line(original, [self._recognize(part) for part in parts])
                if candidate != original:
                    if retries >= MAX_LINE_RETRIES:
                        yield {"page_idx": page.number, "type": "ocr_review", "issue": "line_budget"}
                        continue
                    # Confirm an inserted token on another rendering of the
                    # same physical line, never by guessing a missing number.
                    retries += 1
                    retried = True
                    recovered = self._confirm_mixed(page, region, original)
                    if recovered == candidate:
                        text, score = candidate
                    else:
                        yield {
                            "page_idx": page.number,
                            "type": "ocr_review",
                            "retried": True,
                            "issue": "line_disagreement",
                        }
                        continue
            if (
                text
                and _MIN_RETRY_CANDIDATE_SCORE <= score < MIN_LINE_SCORE
                and retries < MAX_LINE_RETRIES
                and not retried
            ):
                retries += 1
                retried = True
                text, score = self._retry_line(page, region, text)
            if not text or score < MIN_LINE_SCORE:
                yield {"page_idx": page.number, "type": "ocr_review", "retried": retried, "issue": "weak_line"}
            elif text and score >= MIN_LINE_SCORE:
                yield {
                    "type": "text",
                    "page_idx": page.number,
                    "bbox": [round(f) for f in region * to_page],
                    "text": space_arabic_digits(text),
                    "score": score,
                    "retried": retried,
                }
