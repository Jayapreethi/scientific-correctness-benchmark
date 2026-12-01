import os
import time

from models.base import Completion, ModelAdapter


class AnthropicAdapter(ModelAdapter):
    name = "anthropic"

    def __init__(self, cfg):
        super().__init__(cfg)
        import anthropic  # lazy: only needed for live runs
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self.client = anthropic.Anthropic(api_key=key)

    def complete(self, system, prompt):
        kw = dict(model=self.cfg["model_id"], max_tokens=self.cfg.get("max_tokens", 4096),
                  system=system, messages=[{"role": "user", "content": prompt}])
        if self.cfg.get("temperature") is not None:
            kw["temperature"] = self.cfg["temperature"]
        t0 = time.time()
        r = self.client.messages.create(**kw)
        dt = time.time() - t0
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return Completion(text, r.usage.input_tokens, r.usage.output_tokens, dt, r.model,
                          {"stop_reason": r.stop_reason})
