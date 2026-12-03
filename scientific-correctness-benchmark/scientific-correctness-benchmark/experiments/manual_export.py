"""Manual workflow for Claude Pro (no API). Generates one self contained prompt file per fresh conversation.

Round 1: python -m experiments.manual_export --round 1 --reps 1 --seed 0
Round 2: python -m experiments.manual_export --round 2      (after round 1 responses are saved)
Files: manual/prompts/<pid>.txt (paste into a FRESH conversation), manual/responses/<pid>.txt (paste reply here).
manual/key.json maps opaque pid to variant and condition. DO NOT open it or paste it into any conversation.
Matched budget in manual mode: D and S both get exactly one correction round after the first review.
"""
import argparse
import json
import pathlib
import random

from evaluators.constraint_aware_evaluator import score_code  # noqa: F401
from evaluators.model_evaluator import build_prompt, format_report, _t
from evaluators.parsing import parse_response
from verification import checks as C
from experiments.run_pilot import load_items
from mutations.generate import ROOT

M = ROOT / "manual"


def _tmp(code):
    import tempfile
    f = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
    f.write(code)
    f.close()
    return pathlib.Path(f.name)


def round1(reps, seed):
    (M / "prompts").mkdir(parents=True, exist_ok=True)
    (M / "responses").mkdir(exist_ok=True)
    rng = random.Random(seed)
    jobs = []
    for it in load_items():
        for rep in range(reps):
            for cond in ["B", "C", "D", "S"]:
                jobs.append((it, rep, cond))
    rng.shuffle(jobs)
    key = {}
    for n, (it, rep, cond) in enumerate(jobs):
        pid = f"p{n:04d}"
        report = format_report(C.run_set(_tmp(it["code"]), C.FEEDBACK)) if cond == "D" else None
        prompt = build_prompt("C" if cond == "S" else cond, it["code"], report)
        (M / "prompts" / f"{pid}.txt").write_text(prompt)
        key[pid] = dict(variant_id=it["variant_id"], condition=cond, rep=rep, round=1)
    (M / "key.json").write_text(json.dumps(key, indent=2))
    print(f"wrote {len(jobs)} prompts to manual/prompts (order randomized, seed {seed})")


def round2():
    key = json.loads((M / "key.json").read_text())
    items = {i["variant_id"]: i for i in load_items()}
    new = {}
    n0 = len(key)
    for pid, k in list(key.items()):
        if k["round"] != 1 or k["condition"] not in ("D", "S"):
            continue
        rp = M / "responses" / f"{pid}.txt"
        if not rp.exists():
            continue
        v, code, err = parse_response(rp.read_text())
        if err:
            continue
        code0 = items[k["variant_id"]]["code"]
        base = build_prompt("D" if k["condition"] == "D" else "C", code0) + "\n\nPrevious corrected module:\n```python\n" + code + "\n```\n"
        if k["condition"] == "D":
            rep_txt = format_report(C.run_set(_tmp(code), C.FEEDBACK))
            tail = _t("retry_with_feedback.txt").format(report=rep_txt)
        else:
            tail = _t("retry_self_review.txt")
        npid = f"p{n0 + len(new):04d}"
        (M / "prompts" / f"{npid}.txt").write_text(base + tail + "\n" + _t("format.txt"))
        new[npid] = dict(k, round=2, parent=pid)
    key.update(new)
    (M / "key.json").write_text(json.dumps(key, indent=2))
    print(f"wrote {len(new)} round 2 prompts")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    round1(a.reps, a.seed) if a.round == 1 else round2()
