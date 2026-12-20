from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf
import pytest

from s3dyeh import models, parse, runtime
from s3dyeh.__main__ import main


@pytest.fixture
def model_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict, list[dict]]:
    cache = tmp_path / "cache"
    content = {"model.onnx": b"test-model", "model.yml": b"test-settings"}
    assets = [
        {"path": name, "repo_id": "example/model", "filename": "weights/" + name,
         "revision": "a" * 40, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in content.items()
    ]
    manifest = {"assets": assets, "configuration": {"version": 1, "local": {}}}
    monkeypatch.setattr(models, "_manifest", lambda: (manifest, "b" * 64))
    monkeypatch.setenv("S3DYEH_MODEL_CACHE", str(cache))
    monkeypatch.delenv("S3DYEH_AUTO_DOWNLOAD", raising=False)
    calls: list[dict] = []

    def download(**options: object) -> str:
        calls.append(options)
        name = str(options["filename"])
        path = Path(str(options["local_dir"])) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content[path.name])
        return str(path)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    return cache, manifest, calls


def test_verified_download_is_reused_by_concurrent_callers(model_bundle: tuple[Path, dict, list[dict]]) -> None:
    cache, manifest, calls = model_bundle
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(lambda _: models.download_models(), range(2)))
    assert first == second == models.cached_model_config(cache)
    assert len(calls) == len(manifest["assets"])
    assert all(call["token"] is False and call["revision"] == "a" * 40 for call in calls)
    assert json.loads(first.read_text())["local"]["modelRevision"] == "sha256:" + "b" * 64
    assert models.model_status()["ready"]
    assert models.download_models(local_files_only=True) == first
    assert len(calls) == len(manifest["assets"])


def test_modified_model_is_rejected_offline_and_repaired_online(model_bundle: tuple[Path, dict, list[dict]]) -> None:
    _, _, calls = model_bundle
    config = models.download_models()
    model = config.parent / "model.onnx"
    model.write_bytes(b"bad--model")
    assert models.cached_model_config() is None
    with pytest.raises(models.ModelAssetsError, match="not installed"):
        models.download_models(local_files_only=True)
    assert models.download_models() == config
    assert model.read_bytes() == b"test-model" and len(calls) == 3


def test_bad_remote_hash_never_activates_runtime(model_bundle: tuple[Path, dict, list[dict]], monkeypatch: pytest.MonkeyPatch) -> None:
    def wrong(**options: object) -> str:
        path = Path(str(options["local_dir"])) / str(options["filename"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"bad--model")
        return str(path)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", wrong)
    with pytest.raises(models.ModelAssetsError, match="SHA-256"):
        models.download_models()
    assert models.cached_model_config() is None
    assert not models.model_status()["ready"]


def test_default_pdf_entry_point_provisions_models_but_explicit_choices_do_not(
    model_bundle: tuple[Path, dict, list[dict]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, calls = model_bundle
    monkeypatch.setattr(runtime, "DEFAULT_CONFIG_PATH", None)
    source = tmp_path / "report.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "A native text report")
        pdf.save(source)
    assert "native text" in parse(source, auto_models=False).markdown()
    assert "native text" in parse(source, tier="flash", ocr_mode="txt").markdown()
    assert "hello" in parse(b"hello", file_suffix="txt").markdown()
    explicit = tmp_path / "explicit.json"
    explicit.write_text('{"version": 1}')
    assert "native text" in parse(source, config=explicit).markdown()
    assert not calls
    assert "native text" in parse(source).markdown()
    assert len(calls) == 2
    assert runtime.config_path() is None
    assert "native text" in parse(source).markdown()
    assert len(calls) == 2


def test_missing_download_is_native_fallback_or_required_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(runtime, "DEFAULT_CONFIG_PATH", None)
    monkeypatch.setenv("S3DYEH_AUTO_DOWNLOAD", "1")

    def unavailable(**_: object) -> Path:
        raise models.ModelAssetsError("offline")

    monkeypatch.setattr(models, "download_models", unavailable)
    source = tmp_path / "report.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Native fallback")
        pdf.save(source)
    with pytest.warns(RuntimeWarning, match="using native extraction"):
        assert "Native fallback" in parse(source).markdown()
    with pytest.raises(ValueError, match="Local models are required"):
        parse(source, ocr_mode="ocr")


def test_models_cli_download_and_status(
    model_bundle: tuple[Path, dict, list[dict]], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["s3dyeh", "models", "status"])
    main()
    assert not json.loads(capsys.readouterr().out)["ready"]
    monkeypatch.setattr(sys, "argv", ["s3dyeh", "models", "download"])
    main()
    assert json.loads(capsys.readouterr().out)["ready"]
