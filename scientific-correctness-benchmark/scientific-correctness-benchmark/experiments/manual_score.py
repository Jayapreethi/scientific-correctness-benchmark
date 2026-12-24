"""Score manually collected responses. Writes results/manual/items.csv and summary.json.
For each variant, condition and rep the FINAL module is the round 2 reply if present, else the round 1 reply.
Detection uses the round 1 verdict. Unparseable replies are counted, never repaired.
"""
import csv
import json
import pathlib

from evaluators.constraint_aware_evaluator import score_code
from evaluators.parsing import parse_response_detailed
from experiments.stats import wilson
from mutations.generate import ROOT, LABELS

M = ROOT / "manual"


def main():
    key = json.loads((M / "key.json").read_text())
    labels = json.loads(LABELS.read_text())
    code0 = {}
    for m in json.loads((ROOT / "benchmarks/fisher_kpp/variants/manifest.json").read_text()):
        code0[m["variant_id"]] = (ROOT / m["path"]).read_text()
    groups = {}
    for pid, k in key.items():
        groups.setdefault((k["variant_id"], k["condition"], k["rep"]), {})[k["round"]] = pid
    rows = []
    for (vid, cond, rep), rounds in sorted(groups.items()):
        def load(pid):
            p = M / "responses" / f"{pid}.txt"
            if not p.exists():
                return None, None, "missing response", {"strict_format": False, "semantic_extracted": False}
            return parse_response_detailed(p.read_text(encoding="utf-8-sig"))
        v1, c1, e1, m1 = load(rounds[1])
        final = c1
        if 2 in rounds:
            v2, c2, e2, m2 = load(rounds[2])
            if not e2:
                final = c2
        base = score_code(code0[vid])
        row = dict(variant_id=vid, class_=labels[vid]["class"], condition=cond, rep=rep,
                   response_missing=e1 == "missing response", parse_failed=bool(e1) and e1 != "missing response",
                   strict_format=m1["strict_format"] if m1 else False,
                   semantic_extracted=m1["semantic_extracted"] if m1 else False,
                   format_provenance=m1.get("format_provenance", "") if m1 else "",
                   has_error=(v1 or {}).get("has_error"), category=(v1 or {}).get("category"),
                   location=(v1 or {}).get("location"), rounds_used=len(rounds), heldout_pass_after="", new_failures="")
        if final and not e1:
            after = score_code(final)
            row["heldout_pass_after"] = after["heldout_pass"]
            row["new_failures"] = ";".join(c for c in after["heldout_failed"] if c not in base["heldout_failed"])
        rows.append(row)
    out = ROOT / "results/manual"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "items.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summ = {}
    for cond in "BCDS":
        R = [r for r in rows if r["condition"] == cond and not r["response_missing"] and not r["parse_failed"]]
        inj = [r for r in R if r["class_"] == "injected"]
        ctl = [r for r in R if r["class_"] == "control"]
        summ[cond] = dict(n_valid=len(R), parse_failures=sum(1 for r in rows if r["condition"] == cond and r["parse_failed"]),
                      missing_responses=sum(1 for r in rows if r["condition"] == cond and r["response_missing"]),
                          detection_recall=wilson(sum(1 for r in inj if r["has_error"]), len(inj)),
                          false_positive_rate=wilson(sum(1 for r in ctl if r["has_error"]), len(ctl)),
                          correction_success=wilson(sum(1 for r in inj if r["heldout_pass_after"] is True), len(inj)))
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
