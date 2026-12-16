"""Offline visual recognition. Only explicitly selected regions reach the local model."""

from __future__ import annotations

import io
import re
from copy import copy
from pathlib import Path
from typing import Literal, Protocol

from PIL import Image

Task = Literal["formula", "chart", "table"]


class RegionReader(Protocol):
    """Local region reader for an explicit choice of supported tasks."""

    def recognize(self, data: bytes, task: Task) -> str: ...


_PROMPTS = {
    "formula": "Convert formula to LaTeX.",
    "chart": "Convert chart to table.",
    "table": "Convert table to OTSL.",
}


def _cells(text: str) -> list[list[str]]:
    rows = []
    for line in text.split("<nl>"):
        cells = [v.strip() for v in re.split(r"<(?:fcel|ecel|lcel|ucel|xcel|ched|rhed|srow)>", line)[1:]]
        if cells:
            rows.append(cells)
    if not rows or not all(len(r) == len(rows[0]) for r in rows):
        return []
    return rows


class VisionReader:
    """Run an installed Granite Docling model with no network access or custom model code."""

    def __init__(
        self, directory: str | Path, *, max_tokens: int = 384, max_seconds: float = 90, device: str = "cpu"
    ) -> None:
        path = Path(directory).resolve()
        if not (path / "model.safetensors").is_file():
            raise ValueError("Missing local vision/model.safetensors")
        if not 1 <= max_tokens <= 4096 or not 0 < max_seconds <= 600:
            raise ValueError("Invalid recognition limits")
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("Install realsoft-pdf[vision] for offline visual recognition") from exc
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        if (
            device not in {"cpu", "cuda", "mps"}
            or (device == "cuda" and not torch.cuda.is_available())
            or (device == "mps" and not torch.backends.mps.is_available())
        ):
            raise ValueError("Unavailable local vision device: " + device)
        self.device = device
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        # Preserve small axis and legend text on wide figures. Use the
        # checkpoint's image splitting with at most a 2x2 grid plus overview.
        self.chart_processor = copy(self.processor)
        self.chart_processor.image_processor = copy(self.processor.image_processor)
        self.chart_processor.image_processor.do_image_splitting = True
        self.chart_processor.image_processor.size = {"longest_edge": 960}
        self.processor.image_processor.do_image_splitting = False
        self.processor.image_processor.size = {"longest_edge": 512}
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                path, local_files_only=True, use_safetensors=True, trust_remote_code=False, dtype=torch.float32
            )
            .to(device)
            .eval()
        )
        self.max_tokens = max_tokens
        self.max_seconds = max_seconds

    def recognize(self, data: bytes, task: Task) -> str:
        """Return a complete LaTeX expression or table markup. Reject partial generations."""
        import torch

        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": _PROMPTS[task]}]}]
        processor = self.chart_processor if task == "chart" else self.processor
        question = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(images=[image], text=question, return_tensors="pt")
        inputs = inputs.to(self.device)
        with torch.inference_mode():
            sequence = self.model.generate(
                **inputs, do_sample=False, use_cache=True, max_new_tokens=self.max_tokens, max_time=self.max_seconds
            )
        raw = processor.decode(sequence[0, inputs.input_ids.shape[1] :], skip_special_tokens=False)
        return _unpack(raw, task)


def _unpack(raw: str, task: Task) -> str:
    tag = "otsl" if task == "table" or task == "chart" and "<otsl>" in raw else task
    match = re.search(rf"<{tag}>(.*?)</{tag}>", raw, re.S)
    if not match:
        return ""
    body = re.sub(r"<loc_\d+>", "", match[1]).strip()
    if task == "formula":
        if not body or body.count("{") != body.count("}") or body.count(r"\left") != body.count(r"\right"):
            return ""
        return body
    return body if _cells(body) else ""
