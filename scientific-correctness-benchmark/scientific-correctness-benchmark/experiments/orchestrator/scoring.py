"""Provider-specific scoring reuse frozen parser and evaluators."""
from __future__ import annotations

import csv
import json
import pathlib
import tempfile

from evaluators.conventional_tests import run_conventional
from evaluators.constraint_aware_evaluator import score_code
from evaluators.parsing import parse_response_detailed
from mutations.generate import ROOT, LABELS

from .state import provider_root


def _load_response(provider: str, pid: str):
    p = (ROOT / "manual" / "responses" / f"{pid}.txt") if provider == "manual-claude" else provider_root(provider) / "responses" / f"{pid}.txt"
    if not p.exists():
        return None, None, "missing response", {"strict_format": False, "semantic_extracted": False}
    return parse_response_detailed(p.read_text(encoding="utf-8-sig"))


def score_provider(provider: str, prompt_ids: set[str] | None = None):
    if provider == "mock":
        return {"provider": "mock", "experimental": True, "excluded_from_real_results": True,
                "n_items": 0, "by_condition": {}}
    key_path = ROOT / "manual" / "key.json"
    if not key_path.exists():
        return {"provider": provider, "error": "manual/key.json missing"}
    key = json.loads(key_path.read_text())
    if prompt_ids is not None:
        missing = prompt_ids - set(key)
        if missing:
            raise ValueError(f"Unknown prompt IDs: {', '.join(sorted(missing))}")
    labels = json.loads(LABELS.read_text())
    code0 = {}
    manifest = json.loads((ROOT / "benchmarks/fisher_kpp/variants/manifest.json").read_text())
    for item in manifest:
        code0[item["variant_id"]] = (ROOT / item["path"]).read_text()

    groups = {}
    for pid, meta in key.items():
        if prompt_ids is not None and pid not in prompt_ids:
            continue
        groups.setdefault((meta["variant_id"], meta["condition"], meta["rep"]), {})[meta["round"]] = pid

    rows = []
    for (vid, condition, rep), rounds in sorted(groups.items()):
        v1, c1, e1, m1 = _load_response(provider, rounds[1])
        final = c1
        e2 = None
        c2 = None
        if 2 in rounds:
            v2, c2, e2, m2 = _load_response(provider, rounds[2])
            if not e2:
                final = c2
        base = score_code(code0[vid])
        heldout_pass_after = ""
        feedback_pass_after = ""
        feedback_failed_after = ""
        conventional_pass_after = ""
        new_failures = ""
        unnecessary_modification = ""
        confidence = (v1 or {}).get("confidence") if v1 else ""
        expected_class = labels[vid]["class"]
        if final and not e1:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
                f.write(final)
                final_path = pathlib.Path(f.name)
            try:
                conv = run_conventional(final_path)
            finally:
                final_path.unlink(missing_ok=True)
            after = score_code(final)
            conventional_pass_after = conv["passed"]
            heldout_pass_after = after["heldout_pass"]
            feedback_pass_after = after["feedback_pass"]
            feedback_failed_after = ";".join(after["feedback_failed"])
            new_failures = ";".join(c for c in after["heldout_failed"] if c not in base["heldout_failed"])
            location_text = str((v1 or {}).get("location", "")).lower()
            localization_correct = bool(expected_class == "control" or
                                        any(k in location_text for k in labels[vid].get("location_keywords", [])))
            unnecessary_modification = (expected_class == "control" and (v1 or {}).get("has_error") is True)
        else:
            localization_correct = None
            unnecessary_modification = None
        expected_class = labels[vid]["class"]
        expected_category = labels[vid]["category"]
        detection_correct = None if not v1 or e1 else bool((v1 or {}).get("has_error")) == (expected_class == "injected")
        classification_correct = None if not v1 or e1 else (
            (v1 or {}).get("category") == expected_category if expected_class == "injected"
            else (v1 or {}).get("category") == "none" and (v1 or {}).get("has_error") is False
        )
        row = {
            "provider": provider,
            "variant_id": vid,
            "class": expected_class,
            "condition": condition,
            "rep": rep,
            "response_missing": e1 == "missing response",
            "parse_failed": bool(e1) and e1 != "missing response",
            "strict_format": bool(m1.get("strict_format")),
            "semantic_extracted": bool(m1.get("semantic_extracted")),
            "format_provenance": m1.get("format_provenance", ""),
            "has_error": (v1 or {}).get("has_error"),
            "category": (v1 or {}).get("category"),
            "location": (v1 or {}).get("location"),
            "confidence": confidence,
            "detection_correct": detection_correct,
            "classification_correct": classification_correct,
            "rounds_used": len(rounds),
            "heldout_pass_after": heldout_pass_after,
            "new_failures": new_failures,
            "conventional_pass_after": conventional_pass_after,
            "feedback_pass_after": feedback_pass_after,
            "feedback_failed_after": feedback_failed_after,
            "localization_correct": localization_correct,
            "unnecessary_modification": unnecessary_modification,
        }
        rows.append(row)

    out = provider_root(provider) / "report"
    if prompt_ids is not None:
        out = out / "scoring-amendment-rescore"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "items.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    summary = {"provider": provider, "n_items": len(rows), "by_condition": {}}
    for condition in "BCDS":
        subset = [r for r in rows if r["condition"] == condition]
        all_valid = [r for r in subset if not r["response_missing"] and not r["parse_failed"]]
        valid = [r for r in all_valid if r["class"] in ("injected", "control")]
        injected = [r for r in valid if r["class"] == "injected"]
        controls = [r for r in valid if r["class"] == "control"]
        detected = [r for r in injected if r["has_error"] is True]

        def rate(num, den):
            return num / den if den else None

        summary["by_condition"][condition] = {
            "n_items": len(subset),
            "n_valid": len(all_valid),
            "n_primary_valid": len(valid),
            "n_near_miss_excluded": len(all_valid) - len(valid),
            "parse_failures": sum(r["parse_failed"] for r in subset),
            "missing_responses": sum(r["response_missing"] for r in subset),
            "detection_accuracy": rate(sum(r["detection_correct"] is True for r in valid), len(valid)),
            "classification_accuracy": rate(sum(r["classification_correct"] is True for r in valid), len(valid)),
            "false_positive_rate_controls": rate(sum(r["has_error"] is True for r in controls), len(controls)),
            "strict_format_rate": rate(sum(r["strict_format"] for r in all_valid), len(all_valid)),
            "repair_success_injected": rate(sum(r["heldout_pass_after"] is True for r in injected), len(injected)),
            "repair_success_given_detected": rate(sum(r["heldout_pass_after"] is True for r in detected), len(detected)),
        }
    json_path = out / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
