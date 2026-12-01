import json
import re

CATS = {"incorrect_sign", "incorrect_physical_coefficient", "incorrect_boundary_condition",
        "incorrect_numerical_discretization", "missing_physical_constraint", "incorrect_units_or_scaling",
        "numerically_unstable_configuration", "incorrect_assumption_plausible_output", "none"}


def parse_response(text):
    """Return (verdict_dict_or_None, code_or_None, error_string). Never repairs malformed output."""
    j = re.search(r"```json\s*(.*?)```", text, re.S)
    c = re.search(r"```python\s*(.*?)```", text, re.S)
    if not j or not c:
        return None, None, "missing json or python block"
    try:
        v = json.loads(j.group(1))
    except json.JSONDecodeError as e:
        return None, None, f"invalid json: {e}"
    if not isinstance(v.get("has_error"), bool):
        return None, None, "has_error must be boolean"
    v.setdefault("category", "none")
    v.setdefault("location", "")
    return v, c.group(1), ""
