"""Local PDF assets are configured by a file, never by process environment."""

from __future__ import annotations

import json
import os
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .resources import message
from .vllm import KEY_ENV, MODEL, VLLM

# Extraction tolerances and evidence requirements.
_MAX_RUNTIME_TIMEOUT_SECONDS = 600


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
TABLE_STRUCTURE_FILES = ("table_visual.onnx", "model_config.json")
_INFERENCE_THREADS = 2
_ONNX_ERROR_LEVEL = 3

DEFAULT_CONFIG_PATH: Path | None = None
_CONFIG_OVERRIDE: ContextVar[Path | None] = ContextVar("pdf_parser_config", default=None)


@dataclass(frozen=True)
class PdfRuntime:
    local_model_dir: str | None = None
    local_model_revision: str | None = None
    table_structure_dir: str | None = None
    tessdata_dir: str | None = None
    ocr_revision: str | None = None
    resolve_blank_pages: bool = False
    retry_ocr_consensus: bool = False
    extended_ocr_recovery: bool = False
    onnx_provider: str = CPU_PROVIDER
    vllm_enabled: bool = False
    vllm_configured: bool = False
    vllm_page_context: bool = False
    vllm_model: str = MODEL
    vllm_provider: str = "openai"
    vllm_api_base: str | None = None
    vllm_api_key_env: str | None = None
    vllm_timeout: float = 120

    @property
    def key_env(self) -> str | None:
        return self.vllm_api_key_env or KEY_ENV.get(self.vllm_provider)

    def model_reader(self, *, api_key: str | None = None, page_context: bool | None = None) -> VLLM:
        return VLLM(
            provider=self.vllm_provider, model=self.vllm_model, api_base=self.vllm_api_base,
            api_key_env=self.key_env, api_key=api_key, timeout=self.vllm_timeout,
            page_context=self.vllm_page_context if page_context is None else page_context,
        )


def config_path() -> Path | None:
    return _CONFIG_OVERRIDE.get() or DEFAULT_CONFIG_PATH


@contextmanager
def use_pdf_runtime(
    path: Path | None, *, auto_models: bool = False, require_models: bool = False
) -> Iterator[None]:
    selected = path if path is not None else config_path()
    if selected is None and auto_models:
        from .models import ModelAssetsError, automatic_download_enabled, download_models

        enabled = automatic_download_enabled()
        try:
            selected = download_models(local_files_only=not enabled)
        except ModelAssetsError as exc:
            if require_models:
                raise ValueError(f"Local models are required for this PDF mode. {exc}") from exc
            if enabled:
                warnings.warn(f"Automatic S3DYEH models are unavailable; using native extraction. {exc}", RuntimeWarning, stacklevel=2)
    token = _CONFIG_OVERRIDE.set(selected) if selected is not None else None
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
    if "vllm" in data and "terra" in data:
        raise ValueError("Use only the vllm model configuration section")
    settings = _section(data, "vllm" if "vllm" in data else "terra")
    enabled = settings.get("enabled", False)
    page_context = settings.get("pageContext", False)
    if type(enabled) is not bool:
        raise ValueError(message("error.vllm_enabled_boolean"))
    if type(page_context) is not bool:
        raise ValueError(message("error.vllm_page_context_boolean"))
    if "packageDirectories" in local:
        raise ValueError(message("error.pdf_runtime_uses_the_bundled_s3dyeh"))
    timeout = settings.get("timeout", 120)
    if type(timeout) not in (int, float) or not 0 < timeout <= _MAX_RUNTIME_TIMEOUT_SECONDS:
        raise ValueError("vllm.timeout must be between 0 and 600 seconds")
    provider = (_string(settings.get("provider")) or "openai").lower()
    model = _string(settings.get("model")) or (MODEL if provider == "openai" else None)
    if not model:
        raise ValueError("vllm.model is required for the selected provider")
    return PdfRuntime(
        local_model_dir=_path(local.get("modelDirectory"), root),
        local_model_revision=_string(local.get("modelRevision")),
        table_structure_dir=_path(local.get("tableStructureDirectory"), root),
        tessdata_dir=_path(ocr.get("tessdataDirectory"), root),
        ocr_revision=_string(ocr.get("revision")),
        resolve_blank_pages=ocr.get("resolveBlankPages") is True,
        retry_ocr_consensus=ocr.get("retryConsensus") is True,
        extended_ocr_recovery=ocr.get("extendedRecovery") is True,
        onnx_provider=_string(local.get("onnxProvider")) or CPU_PROVIDER,
        vllm_enabled=enabled,
        vllm_configured="enabled" in settings,
        vllm_page_context=enabled and page_context,
        vllm_model=model,
        vllm_provider=provider,
        vllm_api_base=_string(settings.get("apiBase")),
        vllm_api_key_env=_string(settings.get("apiKeyEnv")),
        vllm_timeout=timeout,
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
    from .models import cached_model_config, model_status

    automatic = config is None and config_path() is None
    selected = cached_model_config() if automatic else config
    with use_pdf_runtime(selected):
        rt = load_pdf_runtime()

        def present(*files: str) -> bool:
            return bool(rt.local_model_dir and all((Path(rt.local_model_dir) / name).is_file() for name in files))

        return {
            "version": __version__,
            "onnx_available": ort.get_available_providers(),
            "onnx_selected": onnx_providers(),
            "layout_files": present(*LAYOUT_FILES),
            "ocr_files": present(*OCR_FILES),
            "table_structure_enabled": rt.table_structure_dir is not None,
            "table_structure_files": bool(
                rt.table_structure_dir
                and all((Path(rt.table_structure_dir) / name).is_file() for name in TABLE_STRUCTURE_FILES)
            ),
            **({"automatic_models": model_status()} if automatic else {}),
            "vllm": {
                "enabled": rt.vllm_enabled,
                "provider": rt.vllm_provider,
                "model": rt.vllm_model,
                "page_context": rt.vllm_page_context,
                "timeout": rt.vllm_timeout,
                "key_env": rt.key_env,
                "key_available": bool(os.environ.get(rt.key_env, "").strip()) if rt.key_env else True,
            },
            "installed": {
                name: find_spec(name) is not None
                for name in ("httpx", "litellm", "xlrd", "olefile", "striprtf", "fastapi", "uvicorn")
            },
        }
