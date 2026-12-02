"""Aggregate JSON/CSV reporting without exposing private labels to model-facing code."""
import json

from .scoring import score_provider
from .providers import capability_report


def generate_report():
    cohorts = {}
    for provider in ("manual-claude", "anthropic-api", "copilot-cli", "mock"):
        cohorts[provider] = score_provider(provider)
    capability = capability_report()
    from pathlib import Path
    artifact = Path(__file__).resolve().parents[2] / "results" / "orchestration" / "provider_capabilities.json"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text(__import__("json").dumps(capability, indent=2), encoding="utf-8")
    return {
        "cohorts": cohorts,
        "copilot_capabilities": capability_report(),
        "developmental_pilot": "Separate p0000-p0001 cohort; not included in main cohort",
    }
