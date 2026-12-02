import ast
import json
import re

CATS = {"incorrect_sign", "incorrect_physical_coefficient", "incorrect_boundary_condition",
        "incorrect_numerical_discretization", "missing_physical_constraint", "incorrect_units_or_scaling",
        "numerically_unstable_configuration", "incorrect_assumption_plausible_output", "none"}
_REQUIRED = {"has_error", "category", "location", "consequence", "confidence"}
_FENCE = re.compile(r"```[ \t]*(json|python)?[ \t]*\r?\n(.*?)```", re.I | re.S)


def parse_response_detailed(text):
    normalized = text.lstrip("\ufeff")
    matches = list(_FENCE.finditer(normalized))
    outside = normalized
    for m in reversed(matches):
        outside = outside[:m.start()] + " " + outside[m.end():]

    if len(matches) != 2:
        return None, None, "missing or ambiguous fenced blocks", {
            "strict_format": False, "semantic_extracted": False,
            "format_provenance": "missing or ambiguous original response fences"}
    if outside.strip():
        return None, None, "unexpected additional content", {
            "strict_format": False, "semantic_extracted": False,
            "format_provenance": "original response contains content outside the two blocks"}

    labels = [(m.group(1) or "").lower() for m in matches]
    bodies = [m.group(2) for m in matches]
    strict = labels == ["json", "python"]

    if strict:
        json_body, python_body = bodies
    else:
        if any(labels):
            return None, None, "ambiguous fenced block labels", {
                "strict_format": False, "semantic_extracted": False,
                "format_provenance": "unrecognized mixed fence labels"}
        json_candidates = []
        python_candidates = []
        for body in bodies:
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    json_candidates.append(body)
                    continue
            except json.JSONDecodeError:
                pass
            try:
                ast.parse(body)
                python_candidates.append(body)
            except (SyntaxError, ValueError, TypeError):
                pass
        if len(json_candidates) != 1 or len(python_candidates) != 1:
            return None, None, "missing or ambiguous plain json/python blocks", {
                "strict_format": False, "semantic_extracted": False,
                "format_provenance": "unambiguous plain-fence pairing failed"}
        json_body, python_body = json_candidates[0], python_candidates[0]
        if bodies.index(json_body) >= bodies.index(python_body):
            return None, None, "plain blocks are not in json then python order", {
                "strict_format": False, "semantic_extracted": False,
                "format_provenance": "plain-fence order failed"}

    try:
        verdict = json.loads(json_body)
    except json.JSONDecodeError as e:
        return None, None, f"invalid json: {e}", {
            "strict_format": strict, "semantic_extracted": False,
            "format_provenance": "labeled" if strict else "plain-fence; browser provenance uncertain"}
    if not isinstance(verdict, dict):
        return None, None, "json block must contain an object", {
            "strict_format": strict, "semantic_extracted": False,
            "format_provenance": "labeled" if strict else "plain-fence; browser provenance uncertain"}

    missing = _REQUIRED - set(verdict)
    extra = set(verdict) - _REQUIRED
    if missing or extra:
        return None, None, f"invalid json schema; missing={sorted(missing)}, extra={sorted(extra)}", {
            "strict_format": strict, "semantic_extracted": False,
            "format_provenance": "labeled" if strict else "plain-fence; browser provenance uncertain"}
    if not isinstance(verdict["has_error"], bool):
        return None, None, "has_error must be boolean", {
            "strict_format": strict, "semantic_extracted": False,
            "format_provenance": "labeled" if strict else "plain-fence; browser provenance uncertain"}
    if verdict["category"] not in CATS:
        return None, None, "invalid category", {
            "strict_format": strict, "semantic_extracted": False,
            "format_provenance": "labeled" if strict else "plain-fence; browser provenance uncertain"}
    if not isinstance(verdict["location"], str) or not isinstance(verdict["consequence"], str):
        return None, None, "location and consequence must be strings", {
            "strict_format": strict, "semantic_extracted": False,
            "format_provenance": "labeled" if strict else "plain-fence; browser provenance uncertain"}
    confidence = verdict["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        return None, None, "confidence must be a number from 0 to 1", {
            "strict_format": strict, "semantic_extracted": False,
            "format_provenance": "labeled" if strict else "plain-fence; browser provenance uncertain"}

    try:
        ast.parse(python_body)
    except (SyntaxError, ValueError, TypeError) as e:
        return None, None, f"invalid python: {e}", {
            "strict_format": strict, "semantic_extracted": False,
            "format_provenance": "labeled" if strict else "plain-fence; browser provenance uncertain"}

    meta = {"strict_format": strict, "semantic_extracted": True,
            "format_provenance": "labeled" if strict else "plain-fence; original browser provenance uncertain"}
    return verdict, python_body, "", meta


def parse_response(text):
    verdict, code, err, _ = parse_response_detailed(text)
    return verdict, code, err
