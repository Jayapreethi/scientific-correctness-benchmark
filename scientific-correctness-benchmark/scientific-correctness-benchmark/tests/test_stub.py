"""Regression tests: the offline stub must exercise both the strict-parse success path and the
deliberate parse-failure path of evaluators.parsing."""
import hashlib

from evaluators.parsing import CATS, parse_response_detailed
from models.stub import StubAdapter

# Fixed prompts; sha256 makes the stub's branch choice deterministic for each one.
PROMPTS = [f"stub regression prompt {i}\n```python\ndef solve():\n    return {i}\n```\n" for i in range(40)]
PROMPTS += [f"stub regression prompt without code {i}" for i in range(10)]


def _malformed_branch(prompt):
    return int(hashlib.sha256(prompt.encode()).hexdigest(), 16) % 10 == 0


def test_prompt_set_covers_both_stub_branches():
    branches = {_malformed_branch(p) for p in PROMPTS}
    assert branches == {True, False}


def test_stub_wellformed_responses_satisfy_strict_parser():
    stub = StubAdapter({})
    for prompt in PROMPTS:
        if _malformed_branch(prompt):
            continue
        text = stub.complete("system", prompt).text
        verdict, code, err, meta = parse_response_detailed(text)
        assert err == "", (prompt, err)
        assert meta["strict_format"] is True and meta["semantic_extracted"] is True
        assert verdict["category"] in CATS
        assert (verdict["category"] == "none") == (verdict["has_error"] is False)
        if "```python" in prompt:
            assert code == prompt.split("```python", 1)[1].split("```", 1)[0] + "\n"


def test_stub_malformed_branch_still_fails_parsing():
    stub = StubAdapter({})
    malformed = [p for p in PROMPTS if _malformed_branch(p)]
    assert malformed
    for prompt in malformed:
        verdict, code, err, meta = parse_response_detailed(stub.complete("system", prompt).text)
        assert verdict is None and code is None
        assert err == "missing or ambiguous fenced blocks"
        assert meta["semantic_extracted"] is False


def test_stub_is_deterministic():
    stub = StubAdapter({})
    for prompt in PROMPTS[:5]:
        assert stub.complete("s", prompt).text == stub.complete("s", prompt).text
