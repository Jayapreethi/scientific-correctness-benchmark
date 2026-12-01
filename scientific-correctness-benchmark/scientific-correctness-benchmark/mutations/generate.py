"""Deterministically generate variant files, a public manifest, and hidden labels.

The public manifest holds only opaque ids and paths. Labels are loaded only by scoring code.
Note: labels are hidden from evaluated models, not from readers of this public repository.
"""
import hashlib
import json
import pathlib

from mutations.catalog import CATALOG

ROOT = pathlib.Path(__file__).resolve().parent.parent
REF = ROOT / "benchmarks/fisher_kpp/reference_solver.py"
OUT = ROOT / "benchmarks/fisher_kpp/variants"
LABELS = ROOT / "mutations/labels/labels.json"
SEED = "fisher_kpp_v1"


def variant_id(key):
    return "v" + hashlib.sha1(f"{SEED}:{key}".encode()).hexdigest()[:6]


def build_source(base, variant):
    src = base
    for old, new in variant.edits:
        if src.count(old) != 1:
            raise ValueError(f"{variant.key}: edit target must occur exactly once")
        src = src.replace(old, new)
    return src


def main():
    base = REF.read_text()
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("v*.py"):
        f.unlink()
    manifest, labels = [], {}
    for v in CATALOG:
        vid = variant_id(v.key)
        path = OUT / f"{vid}.py"
        path.write_text(build_source(base, v))
        manifest.append({"variant_id": vid, "path": str(path.relative_to(ROOT))})
        labels[vid] = {"key": v.key, "class": v.cls, "category": v.category,
                       "description": v.description, "origin": "synthetic_injection",
                       "location_keywords": list(v.location_keywords),
                       "expected_failed_checks_hypothesis": list(v.expected_failed_checks)}
    manifest.sort(key=lambda m: m["variant_id"])
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    LABELS.write_text(json.dumps(labels, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(manifest)} variants")


if __name__ == "__main__":
    main()
