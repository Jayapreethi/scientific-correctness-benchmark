"""Provider adapters for automated and manual experiment cohorts."""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Optional

from models.base import Completion


@dataclass
class ProviderResult:
    text: str
    returned_model: Optional[str]
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    raw_meta: dict = field(default_factory=dict)


class Provider:
    name = "base"
    def complete(self, prompt: str) -> ProviderResult:
        raise NotImplementedError


class MockProvider(Provider):
    name = "mock"
    def __init__(self, mode: str = "correct-control"):
        self.mode = mode

    def complete(self, prompt: str) -> ProviderResult:
        import json
        t0 = time.time()
        code = ""
        if "```python" in prompt:
            code = prompt.split("```python", 1)[1].split("```", 1)[0]
        verdict = {"has_error": False, "category": "none", "location": "none",
                   "consequence": "Mock response", "confidence": 1.0}
        if self.mode == "correct-control":
            pass
        elif self.mode == "detect-and-repair":
            verdict["has_error"] = True
            verdict["category"] = "incorrect_sign"
            verdict["location"] = "reaction"
            verdict["consequence"] = "Mock scientific error"
        text = "```json\n" + json.dumps(verdict) + "\n```\n```python\n" + code + "\n```"
        return ProviderResult(text, "mock-model", len(prompt)//4, len(text)//4,
                              time.time()-t0, 0.0, {"mock": True})


class AnthropicAPIProvider(Provider):
    name = "anthropic-api"
    def __init__(self, model_id: str = "", temperature: Optional[float] = None,
                 max_tokens: int = 4096, live: bool = False):
        self.live = live
        self.model_id = model_id
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, prompt: str) -> ProviderResult:
        if not self.live:
            raise RuntimeError("Anthropic API live mode is disabled; use --approve-live")
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError("anthropic package is not installed") from exc
        t0 = time.time()
        client = anthropic.Anthropic(api_key=key)
        request = dict(model=self.model_id, max_tokens=self.max_tokens,
                       system="Follow the benchmark response format exactly. Do not use tools.",
                       messages=[{"role":"user","content":prompt}])
        if self.temperature is not None:
            request["temperature"] = self.temperature
        response = client.messages.create(**request)
        text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
        return ProviderResult(text, getattr(response, "model", None),
                              response.usage.input_tokens, response.usage.output_tokens,
                              time.time()-t0,
                              raw_meta={"stop_reason": response.stop_reason})


class ManualClaudeProvider(Provider):
    name = "manual-claude"
    def complete(self, prompt: str) -> ProviderResult:
        raise RuntimeError("Manual Claude responses must be pasted and saved; use --manual-save")


class CopilotCLIProvider(Provider):
    name = "copilot-cli"
    def __init__(self, live: bool = False, model_id: Optional[str] = None):
        self.live = live
        self.model_id = model_id

    def complete(self, prompt: str) -> ProviderResult:
        if not self.live:
            raise RuntimeError("Copilot CLI live mode is disabled; use --approve-live")
        # No live call is performed until an authenticated official CLI binary
        # and a supported deterministic-model interface are verified.
        raise RuntimeError("Copilot CLI automation is unavailable: real binary/model selection not yet verified")


def capability_report() -> dict:
    path = shutil.which("copilot")
    return {
        "provider": "github-copilot-cli",
        "command": path,
        "deterministic_model_selection": "unverified",
        "authentication_status": "unverified",
        "usage_tracking": "unverified",
        "automation_interface": "official CLI; wrapper present but real binary unresolved",
        "model_routing_disclaimer": "Do not assume automatically routed responses are Claude.",
        "live_automation_enabled": False,
    }
