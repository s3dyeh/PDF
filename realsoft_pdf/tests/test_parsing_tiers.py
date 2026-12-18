"""Only supported tiers can start jobs. Saved results keep their provenance."""

import sys
from pathlib import Path

import pytest

from realsoft_pdf import Client, DocumentParser, Library, ParseResult, defaults, parse, resources
from realsoft_pdf.__main__ import main


def test_default_and_flash_archive(tmp_path: Path) -> None:
    source = tmp_path / "note.txt"
    source.write_text("Sample", encoding="utf8")
    doc = parse(source)
    assert doc.tier == "auto" and doc.pre_ingest().document["tier"] == "auto"
    assert doc.usage["final_tiers"] == {"flash": 1}
    assert Library(tmp_path / "books.db").index(source, tier="basic")["ref"].endswith("/tier:basic")
    assert Library(tmp_path / "books.db").index(source)["ref"].endswith("/tier:auto")
    saved = parse(source, tier="flash").render("zip")
    assert Library(tmp_path / "books.db").index(source, tier="flash")["ref"].endswith("/tier:flash")
    assert ParseResult.from_zip(saved).tier == "flash"


def test_invalid_tier_rejected_before_io(tmp_path: Path) -> None:
    missing = tmp_path / "missing.pdf"
    with pytest.raises(ValueError, match="basic"):
        parse(missing, tier="invalid")
    with pytest.raises(ValueError, match="basic"):
        DocumentParser(tier="invalid")
    with pytest.raises(ValueError, match="basic"):
        Client().submit(missing, tier="invalid")
    with pytest.raises(ValueError, match="basic"):
        Library(tmp_path / "books.db").index(missing, tier="invalid")


@pytest.mark.parametrize("language", ["ar", "en"])
def test_viewer_choices(language: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(resources, "UI_LANGUAGE", language)
    html = resources.viewer_html(defaults.RAG_SEPARATOR)
    assert 'id="tier"' not in html
    assert resources.ui("ui.file_usage") in html


@pytest.mark.parametrize("command", ["parse", "export", "pre-ingest", "scan"])
def test_cli_tiers(command: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["realsoft-pdf", command, "--help"])
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == 0
    help_text = capsys.readouterr().out
    assert "{auto,basic,flash,standard,advanced}" in help_text
    monkeypatch.setattr(sys, "argv", ["realsoft-pdf", command, "in", "out", "--tier", "invalid"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_http_tiers_are_validated_before_enqueue() -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from realsoft_pdf.server import create_app

    with TestClient(create_app(max_jobs=1)) as client:
        headers = {"Content-Type": "application/octet-stream"}
        for route in ("/tasks", "/parse"):
            params = client.app.openapi()["paths"][route]["post"]["parameters"]
            tier = next(p["schema"] for p in params if p["name"] == "tier")
            assert tier["enum"] == ["auto", "basic", "flash", "standard", "advanced"] and tier["default"] == "auto"
            assert client.post(route + "?suffix=txt&tier=invalid", headers=headers, content=b"sample").status_code == 422
        reply = client.post("/parse?suffix=txt", headers=headers, content=b"sample")
        assert ParseResult.from_zip(reply.content).tier == "auto"
        quick = client.post("/parse?suffix=txt&tier=flash", headers=headers, content=b"sample")
        assert ParseResult.from_zip(quick.content).tier == "flash"
