"""Keep MuPDF's blocking Tesseract calls outside the caller's Python process."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import pymupdf

PAGE_TIMEOUT_SECONDS = 20
CROP_TIMEOUT_SECONDS = 8
MAX_RESULT_BYTES = 64 * 1024 * 1024


class OcrTimeoutError(RuntimeError):
    """A native OCR operation exceeded its time budget."""


def _run(data: bytes, operation: str, tessdata: str, timeout: float, *options: str) -> bytes:
    try:
        with TemporaryDirectory(prefix="s3dyeh-ocr-") as name:
            source = Path(name) / "input"
            output = Path(name) / "output"
            source.write_bytes(data)
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    operation,
                    str(source),
                    str(output),
                    tessdata,
                    *options,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                check=True,
            )
            if not output.is_file() or output.stat().st_size > MAX_RESULT_BYTES:
                raise RuntimeError("OCR worker result unavailable or too large")
            return output.read_bytes()
    except subprocess.TimeoutExpired as exc:
        raise OcrTimeoutError(f"OCR exceeded {timeout:g} seconds") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("OCR worker failed") from exc


def read_page(page: pymupdf.Page, tessdata: str, dpi: int, *, flags: int, mode: Literal["blocks", "dict"],
              language: str = "ara+eng") -> Any:
    with pymupdf.open() as document:
        document.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
        data = document.tobytes()
    return json.loads(_run(data, mode, tessdata, PAGE_TIMEOUT_SECONDS, str(dpi), str(flags), language))


def read_pixmap(pixmap: pymupdf.Pixmap, tessdata: str) -> bytes:
    return _run(pixmap.tobytes("png"), "pixmap", tessdata, CROP_TIMEOUT_SECONDS, str(pixmap.xres), str(pixmap.yres))


def _main(operation: str, source: str, output: str, tessdata: str, first: str, second: str,
          language: str = "ara+eng") -> None:
    destination = Path(output)
    if operation == "pixmap":
        pixmap = pymupdf.Pixmap(Path(source).read_bytes())
        pixmap.set_dpi(int(first), int(second))
        destination.write_bytes(pixmap.pdfocr_tobytes(language="ara+eng", tessdata=tessdata))
        return
    with pymupdf.open("pdf", Path(source).read_bytes()) as document:
        page = document[0]
        textpage = page.get_textpage_ocr(
            flags=int(second), language=language, dpi=int(first), full=True, tessdata=tessdata
        )
        result = page.get_text(operation, textpage=textpage, sort=operation == "blocks")
        destination.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    _main(*sys.argv[1:])
