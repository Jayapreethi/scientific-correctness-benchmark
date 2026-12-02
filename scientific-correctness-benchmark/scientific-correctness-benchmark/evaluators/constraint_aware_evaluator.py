"""Condition E (physics aware tests, no model) and the held-out scoring wrapper with a result cache."""
import hashlib
import pathlib
import tempfile

from verification import checks as C

_cache = {}


def score_code(code):
    """Held-out and feedback results for a code string. Cached by content hash."""
    h = hashlib.sha256(code.encode()).hexdigest()
    if h not in _cache:
        with tempfile.TemporaryDirectory() as temp_dir:
            p = pathlib.Path(temp_dir) / "candidate.py"
            p.write_text(code, encoding="utf-8")
            ho = C.run_set(p, C.HELDOUT)
            fb = C.run_set(p, C.FEEDBACK)
            _cache[h] = dict(heldout=ho, feedback=fb, heldout_pass=C.all_passed(ho), feedback_pass=C.all_passed(fb),
                             heldout_failed=[r["check"] for r in ho if not r["passed"]],
                             feedback_failed=[r["check"] for r in fb if not r["passed"]])
    return _cache[h]


def condition_E(code):
    """Domain aware tests without a model: flags an error when either verifier set fails."""
    s = score_code(code)
    return dict(has_error=not (s["heldout_pass"] and s["feedback_pass"]), failed=s["heldout_failed"] + s["feedback_failed"])
