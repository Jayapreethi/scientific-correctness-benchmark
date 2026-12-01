"""Aggregate a run directory into results/<run>/summary.json. Fails loudly if logs are missing.
Metrics are computed on INJECTED variants (positives) and CLEAN controls (negatives). Near misses are
reported separately and never enter precision, recall or F1.
"""
import argparse
import json
import pathlib
from collections import defaultdict

import numpy as np

from experiments.stats import wilson, paired_bootstrap_diff, mcnemar_exact
from mutations.generate import LABELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    a = ap.parse_args()
    d = pathlib.Path(a.run_dir)
    items_p, calls_p = d / "items.jsonl", d / "calls.jsonl"
    if not items_p.exists() or not calls_p.exists():
        raise SystemExit(f"missing logs in {d}")
    rows = [json.loads(l) for l in items_p.read_text().splitlines() if l.strip()]
    calls = [json.loads(l) for l in calls_p.read_text().splitlines() if l.strip()]
    labels = json.loads(LABELS.read_text())
    cls = {v: labels[v]["class"] for v in labels}
    summary = {"conditions": {}}
    for cond in ["B", "C", "D", "S"]:
        R = [r for r in rows if r["condition"] == cond]
        if not R:
            continue
        parse_fail = sum(r["parse_failed"] for r in R)
        valid = [r for r in R if not r["parse_failed"]]
        tp = sum(1 for r in valid if cls[r["variant_id"]] == "injected" and r["has_error"])
        fn = sum(1 for r in valid if cls[r["variant_id"]] == "injected" and not r["has_error"])
        fp = sum(1 for r in valid if cls[r["variant_id"]] == "control" and r["has_error"])
        tn = sum(1 for r in valid if cls[r["variant_id"]] == "control" and not r["has_error"])
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else float("nan")
        inj = [r for r in valid if cls[r["variant_id"]] == "injected"]
        corr = sum(1 for r in inj if r["heldout_pass_after"])
        newf = sum(1 for r in valid if r["new_failures"])
        resid = [r for r in valid]
        summary["conditions"][cond] = dict(
            n=len(R), parse_failures=parse_fail,
            detection_recall=wilson(tp, tp + fn), false_positive_rate=wilson(fp, fp + tn),
            precision=prec, recall=rec, f1=f1,
            correction_success=wilson(corr, len(inj)),
            items_with_new_heldout_failures=newf,
            mean_calls=float(np.mean([r["calls"] for r in valid])) if valid else None)
    # cost and tokens per condition
    byc = defaultdict(lambda: dict(inp=0, out=0, cost=0.0, lat=0.0, n=0))
    for c in calls:
        b = byc[c["condition"]]
        b["inp"] += c["input_tokens"]; b["out"] += c["output_tokens"]; b["cost"] += c["cost_usd"]
        b["lat"] += c["latency_s"]; b["n"] += 1
    summary["usage"] = dict(byc)
    # paired by mutant (cluster means of correction success), D versus S and D versus C
    def per_mutant(cond):
        m = defaultdict(list)
        for r in rows:
            if r["condition"] == cond and cls[r["variant_id"]] == "injected" and not r["parse_failed"]:
                m[r["variant_id"]].append(1.0 if r["heldout_pass_after"] else 0.0)
        return {k: float(np.mean(v)) for k, v in m.items()}
    pm = {c: per_mutant(c) for c in ["C", "D", "S"]}
    comps = {}
    for x, y in [("D", "S"), ("D", "C")]:
        keys = sorted(set(pm[x]) & set(pm[y]))
        if keys:
            comps[f"{x}_minus_{y}_correction"] = paired_bootstrap_diff([pm[x][k] for k in keys], [pm[y][k] for k in keys])
            b01 = sum(1 for k in keys if pm[x][k] > pm[y][k]); b10 = sum(1 for k in keys if pm[x][k] < pm[y][k])
            comps[f"{x}_vs_{y}_mcnemar_p"] = mcnemar_exact(b01, b10)
    summary["paired"] = comps
    summary["note"] = "Dry run outputs are pipeline tests only." if json.loads((d / "run_meta.json").read_text()).get("dry_run") else ""
    (d / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2)[:3000])


if __name__ == "__main__":
    main()
