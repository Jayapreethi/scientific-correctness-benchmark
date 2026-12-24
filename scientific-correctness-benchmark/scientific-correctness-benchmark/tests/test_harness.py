import json
import pathlib

from evaluators.model_evaluator import build_prompt
from evaluators.parsing import parse_response
from experiments.stats import wilson, mcnemar_exact, paired_bootstrap_diff
from mutations.generate import ROOT, LABELS


def test_parser_accepts_valid_and_rejects_malformed():
    good = '```json\n{"has_error": true, "category": "incorrect_sign", "location": "x", "consequence": "y", "confidence": 0.5}\n```\n```python\nx=1\n```'
    v, code, err = parse_response(good)
    assert v["has_error"] is True and code.strip() == "x=1" and err == ""
    assert parse_response("no blocks")[2] != ""
    assert parse_response('```json\n{"has_error": "yes"}\n```\n```python\nx\n```')[2] != ""


def test_prompts_do_not_leak_labels():
    labels = json.loads(LABELS.read_text())
    man = json.loads((ROOT / "benchmarks/fisher_kpp/variants/manifest.json").read_text())
    for m in man:
        code = (ROOT / m["path"]).read_text()
        lab = labels[m["variant_id"]]
        for cond in "BCD":
            p = build_prompt(cond, code, report="x" if cond == "D" else None).lower()
            for secret in (lab["key"], lab["description"], lab["class"], "synthetic_injection", "mutant", "injected"):
                assert secret.lower() not in p, (m["variant_id"], cond, secret)


def test_condition_c_omits_mass_balance_and_front_speed_hints():
    guided = build_prompt("C", "pass")
    feedback = build_prompt("D", "pass")
    assert "d/dt integral" not in guided and "2 sqrt(r D)" not in guided
    assert "d/dt integral" in feedback and "2 sqrt(r D)" in feedback


def test_call_preserves_and_flags_returned_model():
    from evaluators.model_evaluator import call
    from models.base import Completion, ModelAdapter

    class FakeModel(ModelAdapter):
        def complete(self, system, prompt):
            return Completion("response", 1, 2, 0.0, "different-model-snapshot")

    log = []
    model = FakeModel({"model_id": "requested-model"})
    call(model, "prompt", log, {})
    assert log[0]["requested_model"] == "requested-model"
    assert log[0]["returned_model"] == "different-model-snapshot"
    assert log[0]["model_id_exact_match"] is False


def test_wilson_and_mcnemar():
    p, lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi and 0 < lo and hi < 1
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(5, 0) < 0.1
    d, lo, hi = paired_bootstrap_diff([1, 1, 1, 0], [0, 0, 1, 0])
    assert lo <= d <= hi


def test_verification_layer_is_model_independent():
    for f in (ROOT / "verification").glob("*.py"):
        s = f.read_text()
        assert "models" not in s.replace("models/", "") or "import models" not in s
        assert "anthropic" not in s and "openai" not in s


def test_plain_fences_bom_and_newlines():
    from evaluators.parsing import parse_response_detailed
    text = '\ufeff```\r\n{"has_error": true, "category": "none", "location": "solve", "consequence": "none", "confidence": 0.5}\r\n```\r\n```\r\nx=1\r\n```\r\n'
    v, code, err, meta = parse_response_detailed(text)
    assert err == "" and v["has_error"] is True and code == "x=1\r\n"
    assert meta["semantic_extracted"] is True
    assert meta["strict_format"] is False


def test_parser_rejects_invalid_missing_and_ambiguous_blocks():
    missing = '```json\n{}\n```'
    assert parse_response(missing)[2]
    invalid_json = '```json\n{bad}\n```\n```python\nx=1\n```'
    assert parse_response(invalid_json)[2].startswith("invalid json")
    invalid_python = '```json\n{"has_error": true, "category": "none", "location": "x", "consequence": "none", "confidence": 0.5}\n```\n```python\nif:\n```'
    assert parse_response(invalid_python)[2].startswith("invalid python")
    ambiguous = '```\n{}\n```\n```\n{}\n```'
    assert parse_response(ambiguous)[2]
    extra = 'note\n```json\n{"has_error": true, "category": "none", "location": "x", "consequence": "none", "confidence": 0.5}\n```\n```python\nx=1\n```'
    assert parse_response(extra)[2]


def test_parser_validates_complete_schema():
    text = '```json\n{"has_error": true}\n```\n```python\nx=1\n```'
    assert "invalid json schema" in parse_response(text)[2]


def test_manual_score_distinguishes_missing_and_invalid_responses(tmp_path, monkeypatch):
    from experiments import manual_score

    manual = tmp_path / "manual"
    responses = manual / "responses"
    responses.mkdir(parents=True)
    variants = tmp_path / "benchmarks" / "fisher_kpp" / "variants"
    variants.mkdir(parents=True)
    key = {name: {"variant_id": name, "condition": "B", "rep": 1, "round": 1}
           for name in ("valid", "invalid", "missing")}
    (manual / "key.json").write_text(json.dumps(key))
    (tmp_path / "labels.json").write_text(json.dumps({name: {"class": "injected"} for name in key}))
    (variants / "manifest.json").write_text(json.dumps([
        {"variant_id": name, "path": "base.py"} for name in key
    ]))
    (tmp_path / "base.py").write_text("pass")
    (responses / "valid.txt").write_text(
        '```json\n{"has_error": true, "category": "incorrect_sign", "location": "x", '
        '"consequence": "y", "confidence": 0.5}\n```\n```python\npass\n```'
    )
    (responses / "invalid.txt").write_text("invalid")
    monkeypatch.setattr(manual_score, "ROOT", tmp_path)
    monkeypatch.setattr(manual_score, "M", manual)
    monkeypatch.setattr(manual_score, "LABELS", tmp_path / "labels.json")
    monkeypatch.setattr(manual_score, "score_code", lambda code: {"heldout_pass": True, "heldout_failed": []})

    manual_score.main()

    summary = json.loads((tmp_path / "results" / "manual" / "summary.json").read_text())
    assert summary["B"]["n_valid"] == 1
    assert summary["B"]["parse_failures"] == 1
    assert summary["B"]["missing_responses"] == 1


def test_docker_runner_fails_closed(monkeypatch, tmp_path):
    from verification.runner import run_candidate
    candidate = tmp_path / "candidate.py"
    candidate.write_text("def solve(*args, **kwargs): pass")
    monkeypatch.setattr("verification.runner._docker_available", lambda: False)
    r = run_candidate(candidate, {"D": 1.0})
    assert r.ok is False
    assert "refusing host execution" in r.error


def test_docker_runner_uses_isolated_options(monkeypatch, tmp_path):
    from verification import runner
    candidate = tmp_path / "candidate.py"
    candidate.write_text("def solve(*args, **kwargs): pass")
    monkeypatch.setattr(runner, "_docker_available", lambda: True)
    monkeypatch.setattr(runner.shutil, "which", lambda name: "/usr/bin/docker")

    def fake_run(cmd, **kwargs):
        assert "--network" in cmd and "none" in cmd
        assert "--read-only" in cmd
        assert "--cap-drop" in cmd and "ALL" in cmd
        assert "--pids-limit" in cmd and "--cpus" in cmd and "--memory" in cmd
        return type("P", (), {"returncode": 1, "stderr": "sandbox test failure\n"})()

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    r = runner.run_candidate(candidate, {"D": 1.0})
    assert r.ok is False


def test_docker_runner_has_no_repository_or_socket_mount(monkeypatch, tmp_path):
    from verification import runner
    candidate = tmp_path / "candidate.py"
    candidate.write_text("def solve(*args, **kwargs): pass")
    monkeypatch.setattr(runner, "_docker_available", lambda: True)
    monkeypatch.setattr(runner.shutil, "which", lambda name: "/usr/bin/docker")

    def fake_run(cmd, **kwargs):
        rendered = " ".join(cmd)
        assert "--network none" in rendered
        assert "docker.sock" not in rendered
        assert "manual/key.json" not in rendered
        assert "manual/responses" not in rendered
        assert "mutations/labels" not in rendered
        assert "configs/thresholds.json" not in rendered
        candidate_mount = next(arg for arg in cmd if "dst=/sandbox/candidate.py" in arg)
        assert candidate_mount.endswith(",dst=/sandbox/candidate.py,readonly")
        assert pathlib.Path(candidate_mount.split("src=", 1)[1].split(",", 1)[0]).read_text() == candidate.read_text()
        assert "--mount" in cmd
        return type("P", (), {"returncode": 1, "stderr": "sandbox test failure\n"})()

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    r = runner.run_candidate(candidate, {"D": 1.0})
    assert r.ok is False


def test_docker_runner_removes_timed_out_container(monkeypatch, tmp_path):
    import subprocess
    from verification import runner

    candidate = tmp_path / "candidate.py"
    candidate.write_text("def solve(*args, **kwargs): pass")
    monkeypatch.setattr(runner, "_docker_available", lambda: True)
    monkeypatch.setattr(runner.shutil, "which", lambda name: "/usr/bin/docker")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1] == "run":
            raise subprocess.TimeoutExpired(cmd, 1)
        return type("P", (), {"returncode": 0})()

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    result = runner.run_candidate(candidate, {"D": 1.0}, timeout=1)
    name = calls[0][calls[0].index("--name") + 1]
    assert calls[1] == ["docker", "rm", "--force", name]
    assert not result.ok and result.error == "timeout"


def test_candidate_cannot_traverse_to_private_artifacts(tmp_path):
    candidate = tmp_path / "traversal_probe.py"
    candidate.write_text("""
import pathlib

def solve(*args, **kwargs):
    forbidden = [
        '/manual/key.json',
        '/benchmark/manual/key.json',
        '/proc/1/root/manual/key.json',
        '/var/run/docker.sock',
        '/run/docker.sock',
    ]
    for path in forbidden:
        if pathlib.Path(path).exists():
            raise RuntimeError('private artifact or host socket exposed: ' + path)
    raise RuntimeError('candidate traversal probe did not reach solve')
""")
    import os
    if os.environ.get("BENCHMARK_SANDBOX_IMAGE"):
        from verification.runner import run_candidate
        r = run_candidate(candidate, {"D": 1.0})
        assert not r.ok
        assert "private artifact or host socket exposed" not in r.error
