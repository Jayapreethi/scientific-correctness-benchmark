import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_model(name, dry_run=False):
    cfgs = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["models"]
    cfg = dict(cfgs[name])
    if dry_run or cfg["adapter"] == "stub":
        from models.stub import StubAdapter
        return StubAdapter(cfg)
    if cfg["adapter"] == "anthropic":
        from models.anthropic_adapter import AnthropicAdapter
        return AnthropicAdapter(cfg)
    if cfg["adapter"] == "openai_compat":
        from models.openai_compat import OpenAICompatAdapter
        return OpenAICompatAdapter(cfg)
    raise ValueError(f"unknown adapter {cfg['adapter']}")
