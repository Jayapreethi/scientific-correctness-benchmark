import json
from types import SimpleNamespace

import pytest
import yaml

from evaluators.model_evaluator import call
from experiments.run_pilot import RunLog
from models.anthropic_adapter import AnthropicAdapter
from models.openai_compat import OpenAICompatAdapter
from mutations.generate import ROOT


@pytest.mark.parametrize("name, model_id", [
    ("claude", "claude-sonnet-5-5"),
    ("openai", "gpt-6.2-sol"),
    ("gemini", "gemini-3.8-flash"),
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