"""Local PDF assets are configured by a file, never by process environment."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .resources import message

if TYPE_CHECKING:
    from collections.abc import Iterator

    import onnxruntime as ort

CPU_PROVIDER = "CPUExecutionProvider"
DIRECTML_PROVIDER = "DmlExecutionProvider"
LAYOUT_MODEL = "layout.onnx"
LAYOUT_CONFIG = "layout.yml"
LAYOUT_FILES = (LAYOUT_MODEL, LAYOUT_CONFIG)
DETECTION_MODEL = "detection.onnx"
RECOGNITION_MODEL = "recognition.onnx"
RECOGNITION_CONFIG = "recognition.yml"
OCR_FILES = (DETECTION_MODEL, RECOGNITION_MODEL, RECOGNITION_CONFIG)
_INFERENCE_THREADS = 2
_ONNX_ERROR_LEVEL = 3

DEFAULT_CONFIG_PATH: Path | None = None
_CONFIG_OVERRIDE: ContextVar[Path | None] = ContextVar("pdf_parser_config", default=None)


@dataclass(frozen=True)
class PdfRuntime:
    local_model_dir: str | None = None
    local_model_revision: str | None = None
    tessdata_dir: str | None = None
    ocr_revision: str | None = None
    onnx_provider: str = CPU_PROVIDER
    terra_enabled: bool = False
    terra_page_context: bool = False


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
        raise ValueError(message("error.pdf_parser_config_key_must_be", key=key))
    return value


def _string(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(message("error.pdf_parser_config_values_must_be"))
    return value.strip()


def _path(value: object, root: Path) -> str | None:
    text = _string(value)
    if text is None:
        return None
    if "://" in text:
        raise ValueError(message("error.pdf_parser_assets_must_use_local"))
    path = Path(text)
    return str((path if path.is_absolute() else root / path).resolve())


def load_pdf_runtime() -> PdfRuntime:
    path = config_path()
    if path is None or not path.is_file():
        return PdfRuntime()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError(message("error.unsupported_pdf_parser_configuration_version"))
    root = path.resolve().parent
    ocr = _section(data, "ocr")
    local = _section(data, "local")
    settings = _section(data, "terra")
    terra = settings.get("enabled", False)
    page_context = settings.get("pageContext", False)
    if type(terra) is not bool:
        raise ValueError(message("error.terra_enabled_boolean"))
    if type(page_context) is not bool:
        raise ValueError(message("error.terra_page_context_boolean"))
    if "packageDirectories" in local:
        raise ValueError(message("error.pdf_runtime_uses_the_bundled_s3dyeh"))
    return PdfRuntime(
        local_model_dir=_path(local.get("modelDirectory"), root),
        local_model_revision=_string(local.get("modelRevision")),
        tessdata_dir=_path(ocr.get("tessdataDirectory"), root),
        ocr_revision=_string(ocr.get("revision")),
        onnx_provider=_string(local.get("onnxProvider")) or CPU_PROVIDER,
        terra_enabled=terra,
        terra_page_context=terra and page_context,
    )


def onnx_providers() -> list[str]:
    import onnxruntime as ort

    requested = load_pdf_runtime().onnx_provider
    if requested == CPU_PROVIDER:
        return [CPU_PROVIDER]
    supported = [
        "CUDAExecutionProvider",
        DIRECTML_PROVIDER,
        "CoreMLExecutionProvider",
        "ROCMExecutionProvider",
        "OpenVINOExecutionProvider",
    ]
    available = [p for p in supported if p in ort.get_available_providers()]
    if requested == "auto":
        return available[:1] + [CPU_PROVIDER]
    if requested not in available:
        raise ValueError(message("error.unavailable_local_onnx_provider") + requested)
    return [requested, CPU_PROVIDER]


def inference_sessions(directory: Path, *models: str) -> tuple[ort.InferenceSession, ...]:
    """Load a group of models with the same provider, limits and execution policy."""
    import onnxruntime as ort

    providers = onnx_providers()
    options = ort.SessionOptions()
    if providers[0] == DIRECTML_PROVIDER:
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = _INFERENCE_THREADS
    options.log_severity_level = _ONNX_ERROR_LEVEL
    return tuple(ort.InferenceSession(str(directory / model), options, providers=providers) for model in models)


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
            "layout_files": present(*LAYOUT_FILES),
            "ocr_files": present(*OCR_FILES),
            "terra_enabled": rt.terra_enabled,
            "terra_page_context": rt.terra_page_context,
            "terra_key_available": bool(os.environ.get("OPENAI_API_KEY", "").strip()),
            "installed": {
                name: find_spec(name) is not None
                for name in ("httpx", "xlrd", "olefile", "striprtf", "fastapi", "uvicorn")
            },
        }
