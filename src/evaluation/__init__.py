# src/evaluation/__init__.py
from .evaluator     import evaluate_and_report
from .shap_explainer import SHAPExplainer

__all__ = ["evaluate_and_report", "SHAPExplainer"]
