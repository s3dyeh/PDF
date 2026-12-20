from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from s3dyeh import VLLM, parse, usage
from s3dyeh.runtime import diagnostics


@pytest.mark.parametrize(
    ("provider", "model", "prefix", "key_env"),
    [
        ("gemini", "gemini-2.5-flash", "gemini", "GEMINI_API_KEY"),
        ("anthropic", "claude-sonnet-latest", "anthropic", "ANTHROPIC_API_KEY"),
        ("ollama", "qwen2.5vl:7b", "ollama_chat", None),
    ],
)
def test_single_model_routes_image_and_text_tasks(
    provider: str, model: str, prefix: str, key_env: str | None,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm = pytest.importorskip("litellm")
    if key_env:
        monkeypatch.setenv(key_env, "test-provider-key")
    config = tmp_path / "models.json"
    config.write_text(json.dumps({
        "version": 1, "vllm": {
            "enabled": True, "provider": provider, "model": model, "timeout": 31,
        },
    }), encoding="utf-8")
    reader = VLLM.from_config(config)
    assert diagnostics(config)["vllm"]["provider"] == provider
    assert diagnostics(config)["vllm"]["model"] == model
    responses = [
        litellm.ModelResponse(choices=[{"finish_reason": "stop", "message": {
            "content": '{"latex":"x^2","uncertain":[]}', "role": "assistant",
        }}], usage={"prompt_tokens": 10, "completion_tokens": 2}),
        litellm.ModelResponse(choices=[{"finish_reason": "stop", "message": {
            "content": "[]", "role": "assistant",
        }}], usage={"prompt_tokens": 13, "completion_tokens": 3}),
    ]
    completion = Mock(side_effect=responses)
    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda **_: True)

    with usage.model_calls() as events:
        assert usage.recognize(reader, b"\x89PNG\r\n\x1a\n", "formula", 1) == "x^2"
        text = usage.generate_text(reader.generate, "Return a relation array", 1, events)
    assert text == "[]"
    assert usage.model_usage(events)["tasks"] == {"formula": 1, "relations": 1}
    assert usage.model_usage(events)["total_tokens"] == 28
    first, second = [call.kwargs for call in completion.call_args_list]
    assert first["model"] == second["model"] == f"{prefix}/{model}"
    assert first["timeout"] == second["timeout"] == 31
    assert first["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert first["response_format"]["type"] == "json_schema"
    assert second["messages"][1]["content"] == "Return a relation array"
    if key_env:
        assert first["api_key"] == "test-provider-key"
    else:
        assert first["api_base"] == "http://127.0.0.1:11434"
        assert "api_key" not in first


def test_model_selection_and_repeated_ingestion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "source.txt"
    source.write_text("Aurelia coats mica.", encoding="utf-8")
    first = VLLM(provider="ollama", model="first")
    second = VLLM(provider="ollama", model="second")
    calls = []

    def generate(self: VLLM, _prompt: str) -> str:
        calls.append(self.model)
        usage.tokens(18, 2)
        return "[]"

    monkeypatch.setattr(VLLM, "generate", generate)
    parsed = parse(source, vllm=first)
    assert parsed.pre_ingest(vllm=first).usage["vllm"]["total_tokens"] == 20
    assert parsed.pre_ingest(vllm=second).usage["vllm"]["tasks"] == {"relations": 1}
    assert parsed.pre_ingest().usage["vllm"]["calls"] == 0
    assert set(parsed.usage) & {"vlm", "llm", "vllm"} == {"vllm"}
    assert calls == ["first", "second"]


def test_legacy_report_migration_and_table_calls() -> None:
    old = {
        "vlm": usage.model_usage([{"task": "chart", "page": 1, "input_tokens": 5, "output_tokens": 2}]),
        "llm": usage.model_usage([{"task": "relations", "page": 1, "input_tokens": 8, "output_tokens": 1}]),
        "details": [{"page": 1, "vlm_calls": 1}],
    }
    report = usage.restore_report(old)
    assert report["vllm"]["total_tokens"] == 16
    assert report["vllm"]["tasks"] == {"chart": 1, "relations": 1}
    assert report["details"][0]["vllm_calls"] == 1
    assert "vlm" not in report and "llm" not in report
