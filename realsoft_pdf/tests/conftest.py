from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from realsoft_pdf import runtime


@pytest.fixture(autouse=True)
def pdf_runtime_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[..., Path]:
    path = tmp_path / "pdf-parsers.json"
    monkeypatch.setattr(runtime, "DEFAULT_CONFIG_PATH", path)

    def configure(**sections: object) -> Path:
        path.write_text(json.dumps({"version": 1, **sections}), encoding="utf-8")
        return path

    configure()
    return configure
