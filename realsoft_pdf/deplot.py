"""Optional local chart-to-table inference. Never add generated data to retrieval."""

from __future__ import annotations

import io
import re
from pathlib import Path

from PIL import Image

from .vision import Task

PROMPT = "Generate underlying data table of the figure below:"


def _decode_bytes(match: re.Match[str]) -> str:
    return bytes.fromhex("".join(re.findall(r"<0x([0-9A-Fa-f]{2})>", match[0]))).decode("utf8")


def parse_deplot_grid(text: str) -> list[list[str]]:
    """Read DePlot's linearized table, rejecting ambiguous or malformed grids."""
    try:
        text = re.sub(r"(?:<0x[0-9A-Fa-f]{2}>)+", _decode_bytes, text)
    except UnicodeDecodeError:
        return []
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and re.match(r"^TITLE\s*\|", lines[0], re.I):
        lines.pop(0)
    if len(lines) < 2 or any("<" in line or ">" in line for line in lines):
        return []
    rows = [[v.strip() for v in line.split("|")] for line in lines]
    if len(rows[0]) < 2 or any(len(row) != len(rows[0]) for row in rows):
        return []
    if any(not row[0] or not any(row[1:]) for row in rows[1:]):
        return []
    return rows


class DePlotReader:
    """Opt-in reader for chart crops only. Load weights and prompt font from local disk."""

    def __init__(
        self,
        directory: str | Path,
        *,
        font: str | Path | None = None,
        device: str = "cpu",
        max_tokens: int = 512,
        max_seconds: float = 150,
    ) -> None:
        path = Path(directory).resolve()
        for name in ("model.safetensors", "config.json", "tokenizer.json", "preprocessor_config.json"):
            if not (path / name).is_file():
                raise ValueError(f"Missing local DePlot asset {name}")
        if not 1 <= max_tokens <= 4096 or not 0 < max_seconds <= 600:
            raise ValueError("Invalid generation limits")
        self.font = Path(font) if font else Path(__file__).with_name("Amiri-Regular.ttf")
        if not self.font.is_file():
            raise ValueError("Missing local prompt font")
        from transformers import AutoTokenizer, Pix2StructForConditionalGeneration, Pix2StructImageProcessor

        self.processor = Pix2StructImageProcessor.from_pretrained(path, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, use_fast=True, trust_remote_code=False
        )
        self.model = (
            Pix2StructForConditionalGeneration.from_pretrained(path, local_files_only=True, use_safetensors=True)
            .to(device)
            .eval()
        )
        self.device = device
        self.max_tokens = max_tokens
        self.max_seconds = max_seconds

    def generate(self, data: bytes) -> tuple[str, bool]:
        """Return raw model output and whether the decoder reached EOS."""
        import torch

        with Image.open(io.BytesIO(data)) as image:
            inputs = self.processor(
                images=image.convert("RGB"), header_text=PROMPT, font_path=str(self.font), return_tensors="pt"
            ).to(self.device)
        with torch.inference_mode():
            seq = self.model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                max_new_tokens=self.max_tokens,
                max_time=self.max_seconds,
            )[0]
        return self.tokenizer.decode(seq, skip_special_tokens=True), int(seq[-1]) == self.tokenizer.eos_token_id

    def recognize(self, data: bytes, task: Task) -> str:
        if task != "chart":
            raise ValueError("DePlot expects a chart crop")
        text, complete = self.generate(data)
        return deplot_markup(text, complete)


def deplot_markup(text: str, complete: bool) -> str:
    rows = parse_deplot_grid(text) if complete else []
    return "".join("".join("<fcel>" + v for v in row) + "<nl>" for row in rows)
