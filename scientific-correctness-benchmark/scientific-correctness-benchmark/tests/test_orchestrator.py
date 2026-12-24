import json
import pathlib
import tempfile

from evaluators import constraint_aware_evaluator
from experiments.orchestrator.budget import Budget, BudgetGuard
from experiments.orchestrator.providers import MockProvider, capability_report
from experiments.orchestrator.runner import run_pending
from experiments.orchestrator import scoring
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


def test_anthropic_provider_does_not_invent_returned_model(monkeypatch):
    import sys
    from types import SimpleNamespace
    from experiments.orchestrator.providers import AnthropicAPIProvider

    requests = []
    response = SimpleNamespace(content=[], usage=SimpleNamespace(input_tokens=1, output_tokens=2), stop_reason="end_turn")
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: requests.append(kwargs) or response))
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=lambda **kwargs: client))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    provider = AnthropicAPIProvider(model_id="claude-sonnet-5-5", live=True)
    result = provider.complete("prompt")
    assert result.returned_model is None
    assert requests[0]["model"] == "claude-sonnet-5-5"
    assert "temperature" not in requests[0]


def test_run_pending_records_requested_and_returned_models(monkeypatch, tmp_path):
    from experiments.orchestrator import runner
    from experiments.orchestrator.providers import ProviderResult

    prompt = tmp_path / "prompt.txt"
    prompt.write_text("prompt")
    recorded = []
    provider = type("FakeProvider", (), {
        "name": "anthropic-api", "model_id": "requested",
        "complete": lambda self, prompt: ProviderResult("response", "returned-snapshot"),
    })()
    monkeypatch.setattr(runner, "all_pending", lambda provider: [("p0000", {"round": 1})])
    monkeypatch.setattr(runner, "completed", lambda provider, pid: False)
    monkeypatch.setattr(runner, "prompt_path", lambda pid: prompt)
    monkeypatch.setattr(runner, "begin_request", lambda *args: None)
    monkeypatch.setattr(runner, "record_response", lambda name, pid, text, meta: recorded.append(meta) or meta)
    runner.run_pending(provider, BudgetGuard(dry_run=True))
    assert recorded[0]["requested_model"] == "requested"
    assert recorded[0]["returned_model"] == "returned-snapshot"
    assert recorded[0]["model_id_exact_match"] is False


def test_score_code_cleans_temporary_candidate(monkeypatch, tmp_path):
    code = "def unique_temporary_candidate(): return 1\n"

    def fake_run_set(path, checks):
        assert path.is_file()
        return [{"check": "test", "passed": True}]

    monkeypatch.setattr(constraint_aware_evaluator.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(constraint_aware_evaluator.C, "run_set", fake_run_set)

    result = constraint_aware_evaluator.score_code(code)

    assert result["heldout_pass"] is True
    assert result["feedback_pass"] is True
    assert not list(tmp_path.glob("*/candidate.py"))


def test_score_provider_excludes_near_misses_and_controls_from_repair(tmp_path, monkeypatch):
    (tmp_path / "manual").mkdir()
    variants = tmp_path / "benchmarks" / "fisher_kpp" / "variants"
    variants.mkdir(parents=True)
    labels = {
        "injected_detected": {"class": "injected", "category": "bad"},
        "injected_missed": {"class": "injected", "category": "bad"},
        "control": {"class": "control", "category": "none"},
        "near_miss": {"class": "near_miss", "category": "none"},
        "parse_failure": {"class": "injected", "category": "bad"},
        "missing_response": {"class": "injected", "category": "bad"},
    }
    key = {name: {"variant_id": name, "condition": "B", "rep": 1, "round": 1} for name in labels}
    (tmp_path / "manual" / "key.json").write_text(json.dumps(key))
    (tmp_path / "labels.json").write_text(json.dumps(labels))
    (tmp_path / "base.py").write_text("base")
    (variants / "manifest.json").write_text(json.dumps([
        {"variant_id": name, "path": "base.py"} for name in labels
    ]))
    responses = {
        "injected_detected": ({"has_error": True, "category": "bad"}, "pass", None, {"strict_format": True}),
        "injected_missed": ({"has_error": False, "category": "none"}, "fail", None, {"strict_format": True}),
        "control": ({"has_error": True, "category": "bad"}, "pass", None, {"strict_format": True}),
        "near_miss": ({"has_error": True, "category": "bad"}, "pass", None, {"strict_format": False}),
        "parse_failure": (None, None, "parse error", {"strict_format": False}),
        "missing_response": (None, None, "missing response", {"strict_format": False}),
    }

    def fake_score(code):
        return {"heldout_pass": code == "pass", "feedback_pass": True,
                "feedback_failed": [], "heldout_failed": []}

    def fake_conventional(path):
        assert path.exists()
        return {"passed": True}

    monkeypatch.setattr(scoring.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(scoring, "ROOT", tmp_path)
    monkeypatch.setattr(scoring, "LABELS", tmp_path / "labels.json")
    monkeypatch.setattr(scoring, "provider_root", lambda provider: tmp_path / "provider")
    monkeypatch.setattr(scoring, "_load_response", lambda provider, pid: responses[pid])
    monkeypatch.setattr(scoring, "score_code", fake_score)
    monkeypatch.setattr(scoring, "run_conventional", fake_conventional)

    summary = scoring.score_provider("test")
    assert summary["by_condition"]["B"] == {
        "n_items": 6,
        "n_valid": 4,
        "n_primary_valid": 3,
        "n_near_miss_excluded": 1,
        "parse_failures": 1,
        "missing_responses": 1,
        "detection_accuracy": 1 / 3,
        "classification_accuracy": 1 / 3,
        "false_positive_rate_controls": 1.0,
        "strict_format_rate": 0.75,
        "repair_success_injected": 0.5,
        "repair_success_given_detected": 1.0,
    }
    assert summary["by_condition"]["C"]["repair_success_given_detected"] is None
    assert json.loads((tmp_path / "provider" / "report" / "summary.json").read_text()) == summary
    assert not list(tmp_path.glob("tmp*.py"))

    scoped = scoring.score_provider("test", prompt_ids={"injected_detected", "near_miss"})
    assert scoped["n_items"] == 2
    assert scoped["by_condition"]["B"]["n_primary_valid"] == 1
    assert scoped["by_condition"]["B"]["n_near_miss_excluded"] == 1
    assert json.loads((tmp_path / "provider" / "report" / "summary.json").read_text()) == summary
    assert (tmp_path / "provider" / "report" / "scoring-amendment-rescore" / "summary.json").exists()
    assert not list(tmp_path.glob("tmp*.py"))
