"""Pilot runner. Usage:
  python -m experiments.run_pilot --model stub --dry-run --reps 2 --out results/dryrun
  python -m experiments.run_pilot --model claude --reps 5 --out results/claude   (PAID, needs approval)
Conditions: A conventional tests, B no guidance, C guidance, D guidance + verifier feedback (<= K attempts),
S matched budget self review (same number of model calls as D used on that item), E physics tests without a model.
"""
import argparse
import hashlib
import json
import pathlib

from evaluators.conventional_tests import run_conventional
from evaluators.constraint_aware_evaluator import condition_E, score_code
from evaluators.model_evaluator import evaluate_item
from models.registry import load_model
from mutations.generate import LABELS, ROOT
from verification import checks


class RunLog(list):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.path.touch(exist_ok=False)

    def append(self, record):
        with self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")
        super().append(record)


def load_items():
    man = json.loads((ROOT / "benchmarks/fisher_kpp/variants/manifest.json").read_text())
    labels = json.loads(LABELS.read_text())
    items = []
    for m in man:
        items.append(dict(variant_id=m["variant_id"], code=(ROOT / m["path"]).read_text(), label=labels[m["variant_id"]]))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N items (smoke test)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--yes-paid", action="store_true", help="required for any non stub model")
    ap.add_argument("--thresholds", type=pathlib.Path, default=checks.THRESH_PATH,
                    help="threshold file for this run; defaults to the frozen baseline")
    a = ap.parse_args()
    checks.THRESH_PATH = a.thresholds.resolve()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.model != "stub" and not a.dry_run and not a.yes_paid:
        raise SystemExit("Refusing to make paid API calls without --yes-paid")
    model = load_model(a.model, dry_run=a.dry_run)
    items = load_items()
    if a.limit:
        items = items[: a.limit]
    if any((out / name).exists() for name in ("calls.jsonl", "items.jsonl", "run_meta.json")):
        raise SystemExit("Refusing to overwrite an existing run; select a new output directory")
    calls, rows = RunLog(out / "calls.jsonl"), RunLog(out / "items.jsonl")
    for it in items:
        vid, code, lab = it["variant_id"], it["code"], it["label"]
        base = score_code(code)
        rows.append(dict(variant_id=vid, condition="A", rep=0, has_error=False, final_code=None,
                         conventional_pass=run_conventional(ROOT / f"benchmarks/fisher_kpp/variants/{vid}.py")["passed"]))
        e = condition_E(code)
        rows.append(dict(variant_id=vid, condition="E", rep=0, has_error=e["has_error"], failed=e["failed"]))
        for rep in range(a.reps):
            d = evaluate_item(model, vid, "D", code, rep, a.max_attempts, calls)
            d_calls = d["calls"]
            res = {"B": evaluate_item(model, vid, "B", code, rep, 1, calls),
                   "C": evaluate_item(model, vid, "C", code, rep, 1, calls), "D": d,
                   "S": evaluate_item(model, vid, "S", code, rep, a.max_attempts, calls, budget_calls=max(1, d_calls))}
            for cond, r in res.items():
                after = score_code(r["final_code"])
                r.update(dict(has_error=(r["verdict"] or {}).get("has_error"), category=(r["verdict"] or {}).get("category"),
                              location=(r["verdict"] or {}).get("location"),
                              heldout_pass_after=after["heldout_pass"], heldout_failed_after=after["heldout_failed"],
                              heldout_failed_before=base["heldout_failed"],
                              new_failures=[c for c in after["heldout_failed"] if c not in base["heldout_failed"]]))
                r.pop("final_code")
                rows.append(r)
    threshold_hash = hashlib.sha256(checks.THRESH_PATH.read_bytes()).hexdigest()
    guidance_hash = hashlib.sha256((ROOT / "prompts/physics_guidance_c.txt").read_bytes()).hexdigest()
    (out / "run_meta.json").write_text(json.dumps(dict(model=a.model, dry_run=a.dry_run, reps=a.reps,
                                                       max_attempts=a.max_attempts, n_calls=len(calls),
                                                       thresholds=str(checks.THRESH_PATH), threshold_sha256=threshold_hash,
                                                       condition_c_guidance_sha256=guidance_hash), indent=2))
    print(f"wrote {len(rows)} item rows and {len(calls)} calls to {out}")


if __name__ == "__main__":
    main()
