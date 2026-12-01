"""Run every variant through both verifier sets and write results/variant_validation.json."""
import json

from mutations.generate import ROOT, LABELS
from verification import checks as C


def main():
    manifest = json.loads((ROOT / "benchmarks/fisher_kpp/variants/manifest.json").read_text())
    labels = json.loads(LABELS.read_text())
    rows = []
    for m in manifest:
        fb = C.run_set(ROOT / m["path"], C.FEEDBACK)
        ho = C.run_set(ROOT / m["path"], C.HELDOUT)
        lab = labels[m["variant_id"]]
        rows.append({"variant_id": m["variant_id"], "key": lab["key"], "class": lab["class"],
                     "feedback_pass": C.all_passed(fb), "heldout_pass": C.all_passed(ho),
                     "feedback_failed": [r["check"] for r in fb if not r["passed"]],
                     "heldout_failed": [r["check"] for r in ho if not r["passed"]],
                     "feedback": fb, "heldout": ho})
    (ROOT / "results/variant_validation.json").write_text(json.dumps(rows, indent=2))
    for r in sorted(rows, key=lambda r: (r["class"], r["key"])):
        print(f'{r["class"]:9s} {r["key"]:30s} FB_fail={r["feedback_failed"]} HO_fail={r["heldout_failed"]}')


if __name__ == "__main__":
    main()
