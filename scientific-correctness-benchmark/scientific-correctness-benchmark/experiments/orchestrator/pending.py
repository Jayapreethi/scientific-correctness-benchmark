"""Pending-prompt discovery and round-2 eligibility."""
import json
import pathlib

from .state import execution_status

ROOT = pathlib.Path(__file__).resolve().parents[2]
M = ROOT / "manual"


def pending_round1(provider="manual-claude"):
    key = json.loads((M / "key.json").read_text())
    return [(pid, meta) for pid, meta in key.items()
            if meta.get("round") == 1
            and ((provider == "manual-claude" and not (M / "responses" / f"{pid}.txt").exists())
                 or (provider != "manual-claude" and execution_status(provider, pid) not in ("completed", "in_progress", "interrupted")))]


def pending_round2(provider="manual-claude"):
    key = json.loads((M / "key.json").read_text())
    return [(pid, meta) for pid, meta in key.items()
            if meta.get("round") == 2
            and ((provider == "manual-claude" and not (M / "responses" / f"{pid}.txt").exists())
                 or (provider != "manual-claude" and execution_status(provider, pid) not in ("completed", "in_progress", "interrupted")))]


def all_pending(provider="manual-claude"):
    return pending_round1(provider) + pending_round2(provider)
