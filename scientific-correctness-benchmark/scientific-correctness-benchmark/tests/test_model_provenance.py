import json
import sys
from types import SimpleNamespace

import pytest
import yaml

from evaluators.model_evaluator import call
from evaluators.parsing import parse_response
from experiments.run_pilot import RunLog
from models.anthropic_adapter import AnthropicAdapter
from models.openai_compat import OpenAICompatAdapter
from mutations.generate import ROOT


@pytest.mark.parametrize("name, model_id", [
    ("claude", "claude-sonnet-5-5"),
    ("openai", "gpt-6.2-sol"),
    ("gemini", "gemini-3.8-flash"),
    ("qwen_local", "qwen2.5-coder:7b"),
    ("llama31_local", "llama3.1:8b"),
    ("llama_local", "meta-llama/Llama-4-Scout-17B-16E-Instruct"),
])
def test_configured_model_provenance_is_written(tmp_path, name, model_id):
    configs = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["models"]
    config = configs[name]
    assert config["model_id"] == model_id
    requested = []
    returned_model = f"{model_id}-provider-snapshot"
    if name == "claude":
        response = SimpleNamespace(model=returned_model, content=[SimpleNamespace(type="text", text="answer")],
                                   usage=SimpleNamespace(input_tokens=12, output_tokens=7), stop_reason="end_turn")
        adapter = AnthropicAdapter.__new__(AnthropicAdapter)
        adapter.client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: requested.append(kwargs) or response))
    else:
        response = SimpleNamespace(model=returned_model,
                                   choices=[SimpleNamespace(message=SimpleNamespace(content="answer"), finish_reason="stop")],
                                   usage=SimpleNamespace(prompt_tokens=12, completion_tokens=7))
        adapter = OpenAICompatAdapter.__new__(OpenAICompatAdapter)
        adapter.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kwargs: requested.append(kwargs) or response)))
    adapter.cfg = config
    path = tmp_path / "calls.jsonl"
    call(adapter, "prompt", RunLog(path), {"condition": "C"})
    record = json.loads(path.read_text())
    assert requested[0]["model"] == model_id
    assert record["requested_model"] == model_id
    assert record["returned_model"] == returned_model
    assert record["model_id_exact_match"] is False
    if name == "openai":
        assert requested[0]["max_completion_tokens"] == 4096
        assert "max_tokens" not in requested[0]
    if name == "gemini":
        assert config["base_url"] == "https://generativelanguage.googleapis.com/v1beta/openai/"
        assert config["api_key_env"] == "GEMINI_API_KEY"
    if name in ("qwen_local", "llama31_local", "llama_local"):
        assert config["adapter"] == "openai_compat"
        port = 8000 if name == "llama_local" else 11434
        assert config["base_url"] == f"http://127.0.0.1:{port}/v1"
        assert config["api_key_env"] == "LOCAL_API_KEY"
        assert config["price_per_mtok"] == {"input": 0.0, "output": 0.0}
        assert requested[0]["max_tokens"] == 4096


@pytest.mark.parametrize("name", ["qwen_local", "llama31_local", "llama_local"])
@pytest.mark.parametrize("truncated", [False, True])
def test_local_model_response_format(name, truncated):
    config = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["models"][name]
    text = ('```json\n{"has_error": true, "category": "incorrect_sign", "location": "reaction", '
            '"consequence": "wrong growth", "confidence": 0.9}\n```\n```python\npass\n```')
    response = SimpleNamespace(
        model=config["model_id"],
        choices=[SimpleNamespace(message=SimpleNamespace(content=text[:-3] if truncated else text),
                                 finish_reason="length" if truncated else "stop")],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=80),
    )
    adapter = OpenAICompatAdapter.__new__(OpenAICompatAdapter)
    adapter.cfg = config
    adapter.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response)))

    completion = adapter.complete("system", "prompt")
    verdict, code, error = parse_response(completion.text)

    assert completion.input_tokens == 120 and completion.output_tokens == 80
    assert completion.returned_model == config["model_id"]
    assert completion.raw_meta["finish_reason"] == ("length" if truncated else "stop")
    assert bool(error) is truncated
    if not truncated:
        assert verdict["has_error"] is True and code.strip() == "pass"


@pytest.mark.parametrize("name", ["qwen_local", "llama31_local", "llama_local"])
def test_local_model_adapter_initialization(name, monkeypatch):
    config = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["models"][name]
    calls = []
    monkeypatch.setenv("LOCAL_API_KEY", "test-local-placeholder")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **kwargs: calls.append(kwargs)))

    adapter = OpenAICompatAdapter(config)

    assert adapter.cfg == config
    assert calls == [{"api_key": "test-local-placeholder", "base_url": config["base_url"]}]