from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from realsoft_pdf import __version__, runtime
from realsoft_pdf.__main__ import main


def test_pdf_assets_resolve_relative_to_config_directory_not_parser_working_directory(
    pdf_runtime_config: Callable[..., Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_runtime_config(
        local={
            "modelDirectory": "artifacts/local-models",
            "modelRevision": "pinned",
        },
        ocr={"tessdataDirectory": "artifacts/ocr", "revision": "approved"},
    )
    monkeypatch.chdir(tmp_path)
    config = runtime.load_pdf_runtime()
    assert config.local_model_dir == str((tmp_path / "artifacts/local-models").resolve())
    assert config.ocr_revision == "approved"


def test_private_cli_override_is_scoped_and_does_not_change_default_configuration(
    pdf_runtime_config: Callable[..., Path], tmp_path: Path
) -> None:
    default = pdf_runtime_config(ocr={"revision": "default"})
    selected = tmp_path / "selected.json"
    selected.write_text(json.dumps({"version": 1, "ocr": {"revision": "selected"}}))
    with runtime.use_pdf_runtime(selected):
        assert runtime.config_path() == selected
        assert runtime.load_pdf_runtime().ocr_revision == "selected"
    assert runtime.config_path() == default
    assert runtime.load_pdf_runtime().ocr_revision == "default"


@pytest.mark.parametrize(
    "document",
    [
        [],
        {"version": 2},
        {"version": True},
        {"version": 1, "ocr": "invalid"},
        {"version": 1, "local": {"packageDirectories": "invalid"}},
        {"version": 1, "local": {"packageDirectories": ["legacy-engine"]}},
        {"version": 1, "ocr": {"revision": 0}},
        {"version": 1, "ocr": {"revision": " "}},
        {"version": 1, "ocr": {"tessdataDirectory": "https://example.invalid/model"}},
    ],
)
def test_invalid_pdf_asset_configuration_fails_explicitly(
    pdf_runtime_config: Callable[..., Path], document: object
) -> None:
    path = pdf_runtime_config()
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="PDF"):
        runtime.load_pdf_runtime()


def test_absent_optional_config_keeps_builtin_parser_available(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(runtime, "DEFAULT_CONFIG_PATH", tmp_path / "missing.json")
    assert runtime.load_pdf_runtime() == runtime.PdfRuntime()


def test_cli_reports_package_version(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["realsoft-pdf", "--version"])
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == f"realsoft-pdf {__version__}"


@pytest.mark.parametrize(
    "args",
    [
        ["render", "book.pdf", "previews", "0"],
        ["extract", "book.pdf", "--max-pages", "0"],
        ["extract", "book.pdf", "--start-page", "-1"],
    ],
)
def test_cli_rejects_nonpositive_pages(
    args: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["realsoft-pdf", *args])
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == 2
    assert "must be positive" in capsys.readouterr().err


def test_cli_rejects_missing_explicit_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["realsoft-pdf", "extract", "book.pdf", "--config", str(tmp_path / "absent.json")])
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == 2
    assert "Configuration file not found" in capsys.readouterr().err
