"""Compatibility alias required by the repository layout. The evaluator is provider neutral;
see evaluators/model_evaluator.py. Claude is selected only through configs/models.yaml."""
from evaluators.model_evaluator import evaluate_item  # noqa: F401
