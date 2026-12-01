"""Provider-neutral model interface. Scientific verification never imports this package."""
from dataclasses import dataclass, field


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    returned_model: str
    raw_meta: dict = field(default_factory=dict)


class ModelAdapter:
    name = "base"

    def __init__(self, cfg):
        self.cfg = cfg

    def complete(self, system: str, prompt: str) -> Completion:
        raise NotImplementedError

    def cost_usd(self, c: Completion) -> float:
        p = self.cfg.get("price_per_mtok", {"input": 0.0, "output": 0.0})
        return (c.input_tokens * p["input"] + c.output_tokens * p["output"]) / 1e6
