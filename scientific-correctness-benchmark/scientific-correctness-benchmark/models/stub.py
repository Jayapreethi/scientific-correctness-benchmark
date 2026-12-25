"""Deterministic offline stub for dry runs. Produces NO scientific information.

It flips a seeded coin for has_error, returns the input code unchanged as the 'fix', and emits malformed
output for a fixed fraction of calls so the parse failure path is exercised. All other responses satisfy the
strict schema in evaluators.parsing, so dry runs also exercise the scoring path. Never report its outputs as results.
"""
import hashlib
import json

from evaluators.parsing import CATS
from models.base import Completion, ModelAdapter

_ERROR_CATEGORIES = tuple(sorted(CATS - {"none"}))


class StubAdapter(ModelAdapter):
    name = "stub"

    def complete(self, system, prompt):
        h = int(hashlib.sha256(prompt.encode()).hexdigest(), 16)
        code = ""
        if "```python" in prompt:
            code = prompt.split("```python", 1)[1].split("```", 1)[0]
        if h % 10 == 0:
            text = "I think there might be a problem but I will not use the required format."
        else:
            has_error = bool(h % 2)
            category = _ERROR_CATEGORIES[(h // 10) % len(_ERROR_CATEGORIES)] if has_error else "none"
            verdict = {"has_error": has_error, "category": category, "location": "reaction",
                       "consequence": "stub output", "confidence": 0.5}
            text = "```json\n" + json.dumps(verdict) + "\n```\n```python\n" + code + "\n```"
        return Completion(text, max(1, len(prompt) // 4), max(1, len(text) // 4), 0.0, "stub-model")
