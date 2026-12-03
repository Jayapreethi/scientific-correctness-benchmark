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


def test_run_log_persists_records_and_refuses_overwrite(tmp_path):
    import pytest
    from experiments.run_pilot import RunLog

    path = tmp_path / "calls.jsonl"
    log = RunLog(path)
    log.append({"response": "recorded"})
    assert json.loads(path.read_text()) == {"response": "recorded"}
    with pytest.raises(FileExistsError):
        RunLog(path)
