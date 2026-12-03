"""Pilot runner. Usage:
  python -m experiments.run_pilot --model stub --dry-run --reps 2 --out results/dryrun
  python -m experiments.run_pilot --model claude --reps 5 --out results/claude   (PAID, needs approval)
Conditions: A conventional tests, B no guidance, C guidance, D guidance + verifier feedback (<= K attempts),
S matched budget self review (same number of model calls as D used on that item), E physics tests without a model.
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import time
from decimal import Decimal

from evaluators.conventional_tests import run_conventional
from evaluators.constraint_aware_evaluator import condition_E, score_code
from evaluators.model_evaluator import evaluate_item
from models.registry import load_model
from models.base import Completion
from experiments.pilot_budget import PilotBudget
from mutations.generate import LABELS, ROOT
from verification import checks


class RateLimitExhausted(RuntimeError):
    pass


class PacedModel:
    def __init__(self, model, min_delay, retries=4):
        self.model = model
        self.cfg = model.cfg
        self.min_delay = min_delay
        self.retries = retries
        self.last_request = None

    def complete(self, system, prompt):
        from openai import RateLimitError

        for attempt in range(self.retries + 1):
            if self.last_request is not None:
                delay = self.min_delay - (time.monotonic() - self.last_request)
                if delay > 0:
                    time.sleep(delay)
            self.last_request = time.monotonic()
            try:
                return self.model.complete(system, prompt)
            except RateLimitError as error:
                if attempt == self.retries:
                    raise RateLimitExhausted("HTTP 429 retry limit reached; resume later") from error
                delay = min(60.0, max(self.min_delay, 2.0 ** attempt))
                retry_after = error.response.headers.get("retry-after") if error.response is not None else None
                try:
                    if retry_after is not None:
                        delay = max(delay, float(retry_after))
                except ValueError:
                    pass
                if not math.isfinite(delay):
                    raise RateLimitExhausted("Invalid retry-after; resume later") from error
                time.sleep(delay)

    def cost_usd(self, completion):
        return self.model.cost_usd(completion)


class RunLog(list):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.path.touch(exist_ok=False)

    def append(self, record):
        with self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")
        super().append(record)


def scan_jsonl(path, key_fields):
    records = {}
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.endswith("\n"):
                raise ValueError(f"Incomplete JSONL record in {path} at line {line_number}")
            try:
                record = json.loads(line)
                key = tuple(record[field] for field in key_fields)
                hash(key)
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"Invalid JSONL record in {path} at line {line_number}") from error
            if key in records:
                raise ValueError(f"Duplicate JSONL record in {path} at line {line_number}")
            records[key] = record
    return records


class ResumeCallLog(list):
    def __init__(self, path, budget, reserve_amount):
        self.path = path
        self.budget = budget
        self.reserve_amount = reserve_amount
        self.records = scan_jsonl(path, ("variant_id", "condition", "rep", "attempt", "retry_after_parse_failure"))
        super().__init__(self.records.values())
        self.path.touch(exist_ok=True)

    def key(self, meta):
        return (meta["variant_id"], meta["condition"], meta["rep"], meta["attempt"],
                bool(meta.get("retry_after_parse_failure", False)))

    def request_id(self, meta):
        identity = json.dumps([str(self.path.resolve()), *self.key(meta)], ensure_ascii=True)
        return hashlib.sha256(identity.encode()).hexdigest()

    def replay(self, model, prompt, meta):
        record = self.records.get(self.key(meta))
        if record is None:
            return None
        entry = self.budget.snapshot()["requests"].get(self.request_id(meta))
        if not entry or entry["status"] != "settled":
            raise RuntimeError("Recorded response has an unresolved budget reservation")
        if record["prompt"] != prompt or record["requested_model"] != model.cfg["model_id"]:
            raise ValueError("Recorded response does not match the current prompt or model")
        completion = Completion(record["response"], record["input_tokens"], record["output_tokens"],
                                record["latency_s"], record["returned_model"])
        return completion, record

    def reserve(self, model, prompt, meta):
        self.budget.reserve(self.request_id(meta), self.reserve_amount)

    def append(self, record):
        record["retry_after_parse_failure"] = bool(record.get("retry_after_parse_failure", False))
        key = self.key(record)
        if key in self.records:
            raise ValueError("Duplicate model call")
        with self.path.open("a", encoding="utf-8", newline="\n") as output:
            output.write(json.dumps(record) + "\n")
            output.flush()
            os.fsync(output.fileno())
        self.records[key] = record
        super().append(record)

    def settle(self, meta, cost):
        self.budget.settle(self.request_id(meta), Decimal(str(cost)))

    def request_failed(self, meta, error):
        if isinstance(error, RateLimitExhausted):
            self.budget.reject(self.request_id(meta))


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
    ap.add_argument("--free-tier-confirmed", action="store_true",
                    help="attest that the Gemini API project is on the free tier")
    ap.add_argument("--min-delay", type=float, default=0.0, help="minimum seconds between provider requests")
    ap.add_argument("--resume", action="store_true", help="resume an existing run without repeating completed calls")
    ap.add_argument("--budget-usd", default=None, help="shared budget ceiling in USD")
    ap.add_argument("--reserve-usd", default=None, help="conservative maximum cost reserved per live request")
    ap.add_argument("--budget-dir", type=pathlib.Path, help="shared ledger directory; defaults to the run directory")
    ap.add_argument("--thresholds", type=pathlib.Path, default=checks.THRESH_PATH,
                    help="threshold file for this run; defaults to the frozen baseline")
    a = ap.parse_args()
    if not math.isfinite(a.min_delay) or a.min_delay < 0:
        ap.error("--min-delay must be finite and nonnegative")
    checks.THRESH_PATH = a.thresholds.resolve()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.free_tier_confirmed and (a.model != "gemini" or a.dry_run or a.yes_paid):
        raise SystemExit("--free-tier-confirmed requires a live Gemini run without --yes-paid")
    if a.model != "stub" and not a.dry_run and not a.yes_paid and not a.free_tier_confirmed:
        raise SystemExit("Refusing to make paid API calls without --yes-paid")
    if not a.dry_run and a.model != "stub" and not a.free_tier_confirmed and (a.budget_usd is None or a.reserve_usd is None):
        raise SystemExit("Live API calls require --budget-usd and --reserve-usd")
    budget_limit = a.budget_usd if a.budget_usd is not None else "0"
    reserve = Decimal(a.reserve_usd if a.reserve_usd is not None else "0")
    if a.free_tier_confirmed and (Decimal(budget_limit) != 0 or reserve != 0):
        raise SystemExit("Free-tier mode requires a zero-dollar budget and reservation")
    if not a.dry_run and a.model != "stub" and not a.free_tier_confirmed and reserve <= 0:
        raise SystemExit("Live API calls require a positive per-request reservation")
    model = load_model(a.model, dry_run=a.dry_run)
    if a.dry_run or a.free_tier_confirmed:
        model.cfg = dict(model.cfg, price_per_mtok={"input": 0.0, "output": 0.0})
    if not a.dry_run and a.model == "gemini":
        model = PacedModel(model, a.min_delay)
    items = load_items()
    if a.limit:
        items = items[: a.limit]
    metadata_path = out / "run_meta.json"
    identity = dict(model=a.model, model_id=model.cfg["model_id"], model_config=model.cfg,
                    dry_run=a.dry_run, free_tier_attested=a.free_tier_confirmed,
                    reps=a.reps, max_attempts=a.max_attempts, limit=a.limit,
                    threshold_sha256=hashlib.sha256(checks.THRESH_PATH.read_bytes()).hexdigest(),
                    condition_c_guidance_sha256=hashlib.sha256((ROOT / "prompts/physics_guidance_c.txt").read_bytes()).hexdigest(),
                    prompt_files_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                         for path in sorted((ROOT / "prompts").glob("*.txt"))},
                    items_sha256=hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest())
    if a.resume and metadata_path.exists():
        if json.loads(metadata_path.read_text(encoding="utf-8")) != identity:
            raise SystemExit("Run metadata changed; refusing resume")
    else:
        if any((out / name).exists() for name in ("calls.jsonl", "items.jsonl", "run_meta.json")):
            raise SystemExit("Run metadata missing or output already exists; refusing to overwrite")
        with metadata_path.open("x", encoding="utf-8") as metadata:
            json.dump(identity, metadata, indent=2)
    budget = PilotBudget(a.budget_dir or out, budget_limit)
    calls = ResumeCallLog(out / "calls.jsonl", budget, reserve)
    rows_path = out / "items.jsonl"
    existing = scan_jsonl(rows_path, ("variant_id", "condition", "rep"))
    rows_path.touch(exist_ok=True)

    def save_row(row):
        key = (row["variant_id"], row["condition"], row["rep"])
        if key in existing:
            raise ValueError("Duplicate item row")
        with rows_path.open("a", encoding="utf-8", newline="\n") as output:
            output.write(json.dumps(row) + "\n")
            output.flush()
            os.fsync(output.fileno())
        existing[key] = row

    for it in items:
        vid, code, lab = it["variant_id"], it["code"], it["label"]
        base = score_code(code)
        if (vid, "A", 0) not in existing:
            save_row(dict(variant_id=vid, condition="A", rep=0, has_error=False, final_code=None,
                          conventional_pass=run_conventional(ROOT / f"benchmarks/fisher_kpp/variants/{vid}.py")["passed"]))
        if (vid, "E", 0) not in existing:
            e = condition_E(code)
            save_row(dict(variant_id=vid, condition="E", rep=0, has_error=e["has_error"], failed=e["failed"]))
        for rep in range(a.reps):
            for cond in "DBCS":
                if (vid, cond, rep) in existing:
                    continue
                d_calls = existing[(vid, "D", rep)]["calls"] if cond == "S" else None
                r = evaluate_item(model, vid, cond, code, rep, a.max_attempts if cond in "DS" else 1,
                                  calls, budget_calls=max(1, d_calls) if d_calls is not None else None)
                after = score_code(r["final_code"])
                r.update(dict(has_error=(r["verdict"] or {}).get("has_error"), category=(r["verdict"] or {}).get("category"),
                              location=(r["verdict"] or {}).get("location"),
                              heldout_pass_after=after["heldout_pass"], heldout_failed_after=after["heldout_failed"],
                              heldout_failed_before=base["heldout_failed"],
                              new_failures=[c for c in after["heldout_failed"] if c not in base["heldout_failed"]]))
                r.pop("final_code")
                save_row(r)
    print(f"wrote {len(existing)} item rows and {len(calls)} calls to {out}")


if __name__ == "__main__":
    main()
