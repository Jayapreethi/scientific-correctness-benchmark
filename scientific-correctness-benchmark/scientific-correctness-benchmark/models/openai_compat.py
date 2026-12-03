"""Any OpenAI compatible endpoint: GPT, Gemini (compat endpoint), Nemotron, Qwen via vLLM/NIM/etc."""
import os
import time

from models.base import Completion, ModelAdapter


class OpenAICompatAdapter(ModelAdapter):
    name = "openai_compat"

    def __init__(self, cfg):
        super().__init__(cfg)
        from openai import OpenAI  # lazy
        key = os.environ.get(cfg.get("api_key_env", "OPENAI_API_KEY"))
        if not key:
            raise RuntimeError(f"{cfg.get('api_key_env', 'OPENAI_API_KEY')} is not set")
        options = {"api_key": key, "base_url": cfg.get("base_url")}
        if "sdk_max_retries" in cfg:
            options["max_retries"] = cfg["sdk_max_retries"]
        self.client = OpenAI(**options)

    def complete(self, system, prompt):
        kw = dict(model=self.cfg["model_id"],
                  messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
        if self.cfg.get("temperature") is not None:
            kw["temperature"] = self.cfg["temperature"]
        if self.cfg.get("max_tokens"):
            kw[self.cfg.get("max_tokens_parameter", "max_tokens")] = self.cfg["max_tokens"]
        t0 = time.time()
        r = self.client.chat.completions.create(**kw)
        dt = time.time() - t0
        u = r.usage
        return Completion(r.choices[0].message.content or "", u.prompt_tokens, u.completion_tokens,
                          dt, r.model, {"finish_reason": r.choices[0].finish_reason})
