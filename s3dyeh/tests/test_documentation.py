import json
import sys
from pathlib import Path

import pytest

from s3dyeh import DataWriter, RegionReader, documentation
from s3dyeh.__main__ import main
from s3dyeh.documentation import DOCUMENTATION_TOPICS
from s3dyeh.examples import batch, customize, extensions, quickstart, rag, vllm
from s3dyeh.examples.sample import write_sample


def test_installed_documentation_topics(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    assert all(documentation(topic).startswith("# ") for topic in DOCUMENTATION_TOPICS)
    assert "PP-DocLayoutV4" in documentation("flow")
    assert "```mermaid" in documentation("flow-ar")
    with pytest.raises(ValueError):
        documentation("../unknown")
    monkeypatch.setattr(sys, "argv", ["s3dyeh", "docs", "flow-ar"])
    main()
    assert "كيف تعمل" in capsys.readouterr().out


def test_runnable_examples_and_custom_public_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "sample.pdf"
    write_sample(source)
    dest = tmp_path / "export"
    markdown = tmp_path / "report.rag.md"
    audit = tmp_path / "audit.json"
    cases = [
        (quickstart.main, [str(source), "--output", str(dest)], "inventory report"),
        (customize.main, [str(source), "--pages", "1"], '"processing"'),
        (rag.main, [str(source), "--output", str(markdown), "--audit", str(audit)], "Released passages"),
        (extensions.main, [str(source)], "Assets:"),
        (vllm.main, [str(source), "--relations"], "Model: custom/offline-example"),
        (batch.main, [str(source)], "tables:"),
    ]
    for example, params, expected in cases:
        monkeypatch.setattr(sys, "argv", ["example", *params])
        example()
        assert expected in capsys.readouterr().out
    assert (dest / "structured_content.json").is_file()
    assert markdown.is_file() and "Apples" in markdown.read_text(encoding="utf-8")
    assert json.loads(audit.read_bytes())["quality_report"]
    writer: DataWriter = extensions.MemoryWriter()
    reader: RegionReader = extensions.CustomReader(extensions.decline_visual_reading)
    assert writer is not None and reader.recognize(b"", "table") == []
