"""Local PDF assets are configured by a file, never by process environment."""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

DEFAULT_CONFIG_PATH: Path | None = None
_CONFIG_OVERRIDE: ContextVar[Path | None] = ContextVar("pdf_parser_config", default=None)


@dataclass(frozen=True)
class PdfRuntime:
    local_model_dir: str | None = None
    local_model_revision: str | None = None
    tessdata_dir: str | None = None
    ocr_revision: str | None = None
    onnx_provider: str = "CPUExecutionProvider"
    vision_device: str = "cpu"


def config_path() -> Path | None:
    return _CONFIG_OVERRIDE.get() or DEFAULT_CONFIG_PATH


@contextmanager
def use_pdf_runtime(path: Path | None) -> Iterator[None]:
    token = _CONFIG_OVERRIDE.set(path) if path is not None else None
    try:
        yield
    finally:
        if token is not None:
            _CONFIG_OVERRIDE.reset(token)


def _section(data: dict, key: str) -> dict:
    value = data.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"PDF parser config {key} must be an object")
    return value


def _string(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("PDF parser config values must be nonempty strings")
    return value.strip()


def _path(value: object, root: Path) -> str | None:
    text = _string(value)
    if text is None:
        return None
    if "://" in text:
        raise ValueError("PDF parser assets must use local filesystem paths")
    path = Path(text)
    return str((path if path.is_absolute() else root / path).resolve())


def load_pdf_runtime() -> PdfRuntime:
    path = config_path()
    if path is None or not path.is_file():
        return PdfRuntime()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("Unsupported PDF parser configuration version")
    root = path.resolve().parent
    ocr = _section(data, "ocr")
    local = _section(data, "local")
    if "packageDirectories" in local:
        raise ValueError("PDF runtime uses the bundled S3dyeh PDF engine. Remove packageDirectories.")
    return PdfRuntime(
        local_model_dir=_path(local.get("modelDirectory"), root),
        local_model_revision=_string(local.get("modelRevision")),
        tessdata_dir=_path(ocr.get("tessdataDirectory"), root),
        ocr_revision=_string(ocr.get("revision")),
        onnx_provider=_string(local.get("onnxProvider")) or "CPUExecutionProvider",
        vision_device=_string(local.get("visionDevice")) or "cpu",
    )


def onnx_providers() -> list[str]:
    import onnxruntime as ort

    requested = load_pdf_runtime().onnx_provider
    cpu = "CPUExecutionProvider"
    if requested == cpu:
        return [cpu]
    supported = [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CoreMLExecutionProvider",
        "ROCMExecutionProvider",
        "OpenVINOExecutionProvider",
    ]
    available = [p for p in supported if p in ort.get_available_providers()]
    if requested == "auto":
        return available[:1] + [cpu]
    if requested not in available:
        raise ValueError("Unavailable local ONNX provider: " + requested)
    return [requested, cpu]


def diagnostics(config: Path | None = None) -> dict:
    """Describe installed local resources without loading the neural networks."""
    from importlib.util import find_spec

    import onnxruntime as ort

    from . import __version__

    with use_pdf_runtime(config):
        rt = load_pdf_runtime()

        def present(*files: str) -> bool:
            return bool(rt.local_model_dir and all((Path(rt.local_model_dir) / name).is_file() for name in files))

        return {
            "version": __version__,
            "onnx_available": ort.get_available_providers(),
            "onnx_selected": onnx_providers(),
            "vision_device": rt.vision_device,
            "layout_files": present("layout.onnx", "layout.yml"),
            "ocr_files": present("detection.onnx", "recognition.onnx", "recognition.yml"),
            "vision_files": present("vision/model.safetensors", "vision/config.json"),
            "installed": {
                name: find_spec(name) is not None
                for name in ("torch", "transformers", "xlrd", "olefile", "striprtf", "fastapi", "uvicorn")
            },
        }
