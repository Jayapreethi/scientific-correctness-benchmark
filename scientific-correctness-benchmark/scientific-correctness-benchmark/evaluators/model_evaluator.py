"""Model-agnostic evaluator (condition B, C, D and matched budget self-review S).

Each call is an isolated single turn plus, for D and S, an explicit retry turn built from a fresh prompt that
contains only the code under review and the previous corrected code. No provider specific state is used.
"""
import json
import pathlib
import tempfile
import time

from evaluators.parsing import parse_response
from verification import checks as C

P = pathlib.Path(__file__).resolve().parent.parent / "prompts"


def _t(name):
    return (P / name).read_text()


def build_prompt(condition, code, report=None):
    base = _t("task_common.txt").format(code=code)
    if condition == "C":
        base += "\n" + _t("physics_guidance_c.txt")
    elif condition == "D":
        base += "\n" + _t("physics_guidance.txt")
    if condition == "D" and report is not None:
        base += "\n" + _t("feedback_report.txt").format(report=report)
    return base + "\n" + _t("format.txt")


def format_report(results):
    lines = []
    for r in results:
        s = "PASS" if r["passed"] else "FAIL"
        lines.append(f"{r['check']}: {s} (value {r['value']:.3e}, limit {r['threshold']:.3e}) {r['detail']}")
    return "\n".join(lines)


def call(model, prompt, log, meta):
    if hasattr(log, "replay"):
        replayed = log.replay(model, prompt, meta)
        if replayed is not None:
            return replayed
        log.reserve(model, prompt, meta)
    t0 = time.time()
    try:
        c = model.complete(_t("system.txt"), prompt)
    except Exception as error:
        if hasattr(log, "request_failed"):
            log.request_failed(meta, error)
        raise
    rec = dict(meta, prompt=prompt, response=c.text, requested_model=model.cfg["model_id"],
               returned_model=c.returned_model, temperature=model.cfg.get("temperature"),
               model_id_exact_match=(c.returned_model == model.cfg["model_id"] if c.returned_model else None),
               input_tokens=c.input_tokens, output_tokens=c.output_tokens, latency_s=c.latency_s,
               cost_usd=model.cost_usd(c), wall_s=time.time() - t0)
    log.append(rec)
    if hasattr(log, "settle"):
        log.settle(meta, rec["cost_usd"])
    return c, rec


def _check_code(code):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
    return pathlib.Path(f.name)


def evaluate_item(model, variant, condition, code, rep, max_attempts, log, budget_calls=None):
    """Returns summary dict. condition in {B, C, D, S}. S uses budget_calls to match D's call count."""
    meta = dict(variant_id=variant, condition=condition, rep=rep)
    cond_prompt = "C" if condition == "S" else condition
    report0 = None
    if condition == "D":
        report0 = format_report(C.run_set(_check_code(code), C.FEEDBACK))
    prompt = build_prompt(cond_prompt, code, report0)
    calls_allowed = 1 if condition in ("B", "C") else (max_attempts if condition == "D" else budget_calls)
    first_verdict, current_code, parse_fail, attempts = None, code, 0, 0
    for k in range(calls_allowed):
        c, rec = call(model, prompt, log, dict(meta, attempt=k + 1))
        verdict, new_code, err = parse_response(c.text)
        if err:
            c, rec = call(model, prompt, log, dict(meta, attempt=k + 1, retry_after_parse_failure=True))
            verdict, new_code, err = parse_response(c.text)
        attempts += 1
        if err:
            parse_fail += 1
            break
        if first_verdict is None:
            first_verdict = verdict
        current_code = new_code
        if k + 1 >= calls_allowed:
            break
        if condition == "D":
            rep_k = format_report(C.run_set(_check_code(current_code), C.FEEDBACK))
            if all(r["passed"] for r in C.run_set(_check_code(current_code), C.FEEDBACK)):
                break
            prompt = build_prompt("D", code) + "\n\nPrevious corrected module:\n```python\n" + current_code + \
                "\n```\n" + _t("retry_with_feedback.txt").format(report=rep_k) + "\n" + _t("format.txt")
        else:  # S
            prompt = build_prompt("C", code) + "\n\nPrevious corrected module:\n```python\n" + current_code + \
                "\n```\n" + _t("retry_self_review.txt") + "\n" + _t("format.txt")
    return dict(variant_id=variant, condition=condition, rep=rep, parse_failed=bool(parse_fail),
                verdict=first_verdict, final_code=current_code, calls=attempts)
