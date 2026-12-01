"""Separate experiment: NATURALLY OCCURRING errors in model written solvers (not injected mutations).

The model writes the solver from a specification (isolated calls, temperature as configured). Each module is
screened by conventional tests and both verifier sets. Modules that pass conventional tests but fail a verifier
are only CANDIDATES. Held-out thresholds are calibrated to the reference scheme, so a flag can reflect a coarser but
valid discretization. Every candidate needs manual adjudication before being called a scientific error.
Usage: python -m experiments.natural_errors --model stub --dry-run --n 3 --out results/natural_dryrun
"""
import argparse
import json
import pathlib
import re
import tempfile

from evaluators.conventional_tests import run_conventional
from evaluators.constraint_aware_evaluator import score_code
from evaluators.model_evaluator import call
from models.registry import load_model
from mutations.generate import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes-paid", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.model != "stub" and not a.dry_run and not a.yes_paid:
        raise SystemExit("Refusing to make paid API calls without --yes-paid")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(a.model, dry_run=a.dry_run)
    spec = (ROOT / "prompts/natural_generation.txt").read_text()
    calls, rows = [], []
    for i in range(a.n):
        if a.dry_run:
            code = (ROOT / "benchmarks/fisher_kpp/reference_solver.py").read_text()
            origin = "dry_run_reference_copy"
        else:
            c, _ = call(model, spec, calls, dict(experiment="natural", sample=i, condition="gen"))
            m = re.search(r"```python\s*(.*?)```", c.text, re.S)
            code, origin = (m.group(1) if m else None), "model_generated"
        if code is None:
            rows.append(dict(sample=i, origin=origin, parse_failed=True))
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(code)
        conv = run_conventional(pathlib.Path(f.name))
        s = score_code(code)
        (out / f"sample_{i:03d}.py").write_text(code)
        rows.append(dict(sample=i, origin=origin, parse_failed=False, conventional_pass=conv["passed"],
                         heldout_failed=s["heldout_failed"], feedback_failed=s["feedback_failed"],
                         candidate_error=bool(conv["passed"] and (s["heldout_failed"] or s["feedback_failed"])),
                         needs_manual_adjudication=bool(conv["passed"] and (s["heldout_failed"] or s["feedback_failed"]))))
    (out / "natural_samples.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (out / "calls.jsonl").write_text("\n".join(json.dumps(c) for c in calls) + "\n")
    print(f"{len(rows)} samples; candidates: {sum(1 for r in rows if r.get('candidate_error'))}")


if __name__ == "__main__":
    main()
