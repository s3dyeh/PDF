"""Contract checks for translations, recognition data and configuration defaults."""

import ast
import json
from decimal import Decimal
from importlib.resources import files
from string import Formatter

import pytest

from realsoft_pdf import ParseResult, RagChunking, defaults
from realsoft_pdf import resources as texts
from realsoft_pdf.formats import READER_FORMATS
from realsoft_pdf.rag_markdown import SEPARATOR
from realsoft_pdf.semantic_facts import Unit
from realsoft_pdf.statistical_checks import printed_sum_gap


def test_locales_match_and_are_read_only() -> None:
    ar, en = texts.catalog("ar"), texts.catalog("en")
    assert ar.keys() == en.keys()
    for key in ar:
        assert isinstance(ar[key], str) and isinstance(en[key], str)
        assert [x[1] for x in Formatter().parse(ar[key]) if x[1]] == [
            x[1] for x in Formatter().parse(en[key]) if x[1]
        ], key
    assert ar is texts.catalog("ar")
    with pytest.raises(TypeError):
        ar["ui.page"] = "changed"  # type: ignore[index]
    with pytest.raises(ValueError):
        texts.catalog("../recognition")
    with pytest.raises(KeyError):
        texts.message("error.nonexistent")


def test_resource_keys_referenced_by_library_exist() -> None:
    catalog = texts.catalog("en")
    for path in files("realsoft_pdf").iterdir():
        if not path.name.endswith(".py"):
            continue
        tree = ast.parse(path.read_text(encoding="utf8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.args:
                name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                key = node.args[0]
                if name in {"message", "ui", "tr"} and isinstance(key, ast.Constant):
                    assert key.value in catalog, (path.name, node.lineno, key.value)
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                if node.value.id == "VOCABULARY" and isinstance(node.slice, ast.Constant):
                    assert node.slice.value in texts.VOCABULARY, (path.name, node.lineno)


@pytest.mark.parametrize("lang", ["ar", "en"])
def test_reader_and_messages_use_catalog_without_changing_recognition(
    lang: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(texts, "UI_LANGUAGE", lang)
    monkeypatch.setattr(texts, "MESSAGE_LANGUAGE", lang)
    view = texts.viewer_html(SEPARATOR)
    assert f'lang="{lang}"' in view
    assert texts.catalog(lang)["ui.document_reader"] in view
    assert SEPARATOR in view and json.dumps(READER_FORMATS) in view
    assert texts.message("error.encrypted_document") == texts.catalog(lang)["error.encrypted_document"]
    assert all(texts.ui("format." + key) for key in READER_FORMATS)
    assert len([key for key in READER_FORMATS if key.startswith("rag_md")]) == 1
    for unit in texts.rules("units")["aliases"]:
        assert Unit(unit, 1).label(lang)
    assert Unit("kg", 1000).label("en") == "thousand kg"
    assert Unit("kg", 1000).label("ar") == "ألف كغ"


def test_cli_and_model_use_shared_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REALSOFT_PDF_RAG_TOKENIZER", "model.json")
    monkeypatch.delenv("REALSOFT_PDF_RAG_MAX_TOKENS", raising=False)
    assert RagChunking.configured() == RagChunking("model.json", defaults.RAG_TOKENS)
    assert SEPARATOR == defaults.RAG_SEPARATOR
    assert ParseResult([]).pre_ingest().document["max_chunk_tokens"] == defaults.EVIDENCE_TOKENS


def test_rounding_preserves_signed_differences_and_checks_share_denominator() -> None:
    parts = [Decimal("60.1"), Decimal("40.0")]
    assert printed_sum_gap(Decimal("100.0"), parts, shares=True) == Decimal("0.1")
    assert printed_sum_gap(Decimal("120.0"), parts, shares=True) is None
    signed = [Decimal(7), Decimal(-7)]
    assert printed_sum_gap(Decimal(0), signed) == 0
    assert printed_sum_gap(Decimal(0), signed, shares=True) is None
