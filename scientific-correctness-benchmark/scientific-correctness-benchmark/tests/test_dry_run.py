import json
import subprocess
import sys

from mutations.generate import ROOT


def test_stub_dry_run_end_to_end(tmp_path):
    out = tmp_path / "dry"
    subprocess.run([sys.executable, "-m", "experiments.run_pilot", "--model", "stub", "--dry-run",
                    "--reps", "1", "--limit", "3", "--out", str(out)], cwd=ROOT, check=True)
    assert (out / "calls.jsonl").exists() and (out / "items.jsonl").exists()
    subprocess.run([sys.executable, "-m", "experiments.analyze", str(out)], cwd=ROOT, check=True, capture_output=True)
    assert json.loads((out / "summary.json").read_text())["note"].startswith("Dry run")


def test_paid_runs_are_refused_without_flag(tmp_path):
    p = subprocess.run([sys.executable, "-m", "experiments.run_pilot", "--model", "claude", "--out", str(tmp_path)],
                       cwd=ROOT, capture_output=True, text=True)
    assert p.returncode != 0 and "--yes-paid" in (p.stderr + p.stdout)


def test_free_tier_attestation_is_restricted_to_live_gemini(tmp_path):
    p = subprocess.run([sys.executable, "-m", "experiments.run_pilot", "--model", "claude", "--free-tier-confirmed",
                        "--out", str(tmp_path)], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode != 0 and "requires a live Gemini run" in (p.stderr + p.stdout)


def test_run_log_persists_records_and_refuses_overwrite(tmp_path):
    import pytest
    from experiments.run_pilot import RunLog

    path = tmp_path / "calls.jsonl"
    log = RunLog(path)
    log.append({"response": "recorded"})
    assert json.loads(path.read_text()) == {"response": "recorded"}
    with pytest.raises(FileExistsError):
        RunLog(path)


def test_resume_call_replays_without_making_another_request(tmp_path):
    import pytest
    from evaluators.model_evaluator import call
    from experiments.pilot_budget import PilotBudget
    from experiments.run_pilot import ResumeCallLog
    from models.base import Completion, ModelAdapter

    class FakeModel(ModelAdapter):
        def __init__(self):
            super().__init__({"model_id": "test", "price_per_mtok": {"input": 0, "output": 0}})
            self.count = 0

        def complete(self, system, prompt):
            self.count += 1
            return Completion("answer", 1, 1, 0.1, "test")

    budget = PilotBudget(tmp_path, "0")
    model = FakeModel()
    meta = {"variant_id": "v1", "condition": "C", "rep": 0, "attempt": 1}
    log = ResumeCallLog(tmp_path / "calls.jsonl", budget, "0")
    call(model, "prompt", log, meta)
    resumed = ResumeCallLog(tmp_path / "calls.jsonl", budget, "0")
    completion, _ = call(model, "prompt", resumed, meta)
    assert completion.text == "answer" and model.count == 1
    with pytest.raises(ValueError, match="prompt or model"):
        call(model, "changed", resumed, meta)


def test_resume_blocks_unknown_outcome_and_duplicate_or_torn_jsonl(tmp_path):
    import pytest
    from experiments.pilot_budget import PilotBudget, DuplicateRequest
    from experiments.run_pilot import ResumeCallLog, scan_jsonl

    budget = PilotBudget(tmp_path, "1")
    path = tmp_path / "calls.jsonl"
    log = ResumeCallLog(path, budget, "0.5")
    meta = {"variant_id": "v1", "condition": "C", "rep": 0, "attempt": 1}
    log.reserve(None, "prompt", meta)
    with pytest.raises(DuplicateRequest):
        ResumeCallLog(path, budget, "0.5").reserve(None, "prompt", meta)
    path.write_text('{"variant_id":"v1"}')
    with pytest.raises(ValueError, match="Incomplete"):
        scan_jsonl(path, ("variant_id",))
    path.write_text('{"variant_id":"v1"}\n{"variant_id":"v1"}\n')
    with pytest.raises(ValueError, match="Duplicate"):
        scan_jsonl(path, ("variant_id",))
