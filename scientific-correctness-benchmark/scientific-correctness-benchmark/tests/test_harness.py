import json
import pathlib

from evaluators.model_evaluator import build_prompt
from evaluators.parsing import parse_response
from experiments.stats import wilson, mcnemar_exact, paired_bootstrap_diff
from mutations.generate import ROOT, LABELS


def test_parser_accepts_valid_and_rejects_malformed():
    good = '```json\n{"has_error": true, "category": "incorrect_sign", "location": "x"}\n```\n```python\nx=1\n```'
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
