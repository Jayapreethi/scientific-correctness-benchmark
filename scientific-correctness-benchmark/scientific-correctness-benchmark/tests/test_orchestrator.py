import json
import pathlib
import tempfile

from experiments.orchestrator.budget import Budget, BudgetGuard
from experiments.orchestrator.providers import MockProvider, capability_report
from experiments.orchestrator.runner import run_pending
from experiments.orchestrator.state import atomic_write, completed, provider_root, record_response


def test_atomic_write_refuses_overwrite():
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "response.txt"
        atomic_write(p, "first")
        try:
            atomic_write(p, "second")
        except FileExistsError:
            pass
        else:
            raise AssertionError("overwrite was allowed")
        assert p.read_text() == "first"


def test_provider_separated_response_dirs(tmp_path):
    mock = tmp_path / "mock"
    manual = tmp_path / "manual"
    rec1 = record_response("mock", "p9999", "mock raw", {"kind": "test"}, mock)
    rec2 = record_response("manual-claude", "p9999", "manual raw", {"kind": "test"}, manual)
    assert rec1["sha256"] != rec2["sha256"]
    assert (mock / "responses" / "p9999.txt").exists()
    assert (manual / "responses" / "p9999.txt").exists()


def test_mock_provider_never_changes_scientific_prompt(tmp_path, monkeypatch):
    prompt = "```python\nprint('candidate')\n```"
    r = MockProvider("correct-control").complete(prompt)
    assert "```json" in r.text
    assert "```python" in r.text
    assert r.raw_meta == {"mock": True}


def test_budget_guard_defaults_to_blocked_live():
    guard = BudgetGuard(dry_run=True, approve_live=False, budget=Budget(1, 1.0))
    assert guard.can_live("mock")
    live = BudgetGuard(dry_run=False, approve_live=False, budget=Budget(1, 1.0))
    try:
        live.can_live("anthropic-api")
    except RuntimeError:
        pass
    else:
        raise AssertionError("live request was allowed without approval")


def test_copilot_capability_report_is_conservative():
    report = capability_report()
    assert report["deterministic_model_selection"] == "unverified"
    assert report["model_routing_disclaimer"]
