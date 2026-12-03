"""Fail-safe execution of pending prompts with provider-separated state."""
from __future__ import annotations

import pathlib
import time

from .pending import all_pending
from .state import begin_request, completed, mark_interrupted, record_response


def prompt_path(pid: str) -> pathlib.Path:
    root = pathlib.Path(__file__).resolve().parents[2]
    return root / "manual" / "prompts" / f"{pid}.txt"


def run_pending(provider, guard, pid_filter=None):
    selected = all_pending(provider.name)
    if pid_filter:
        selected = [(pid, meta) for pid, meta in selected if pid in pid_filter]
    started = []
    skipped = []
    interrupted = []

    for pid, meta in selected:
        if completed(provider.name, pid):
            skipped.append({"pid": pid, "reason": "already completed"})
            continue
        path = prompt_path(pid)
        if not path.exists():
            interrupted.append({"pid": pid, "reason": "prompt missing"})
            continue
        prompt = path.read_text(encoding="utf-8")
        try:
            guard.can_live(provider.name)
        except RuntimeError as exc:
            interrupted.append({"pid": pid, "reason": str(exc)})
            mark_interrupted(provider.name, pid, str(exc))
            break
        begin_request(provider.name, pid, {"round": meta.get("round"), "condition": meta.get("condition")})
        try:
            result = provider.complete(prompt)
        except Exception as exc:
            interrupted.append({"pid": pid, "reason": f"provider interrupted: {exc}"})
            mark_interrupted(provider.name, pid, f"provider interrupted: {exc}")
            continue
        requested_model = getattr(provider, "model_id", None)
        rec = record_response(provider.name, pid, result.text, {
            "round": meta.get("round"),
            "variant_id": meta.get("variant_id"),
            "condition": meta.get("condition"),
            "rep": meta.get("rep"),
            "requested_model": requested_model,
            "returned_model": result.returned_model,
            "model_id_exact_match": (requested_model == result.returned_model
                                     if requested_model and result.returned_model else None),
            "latency_s": result.latency_s,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "cost_usd": result.cost_usd,
            "raw_meta": result.raw_meta,
        })
        guard.record(result.cost_usd)
        started.append(rec)

    return {"completed": started, "skipped": skipped, "interrupted": interrupted,
            "dry_run": guard.dry_run}
