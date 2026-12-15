"""Small, offline-first evaluation helpers for retrieval-augmented generation."""

from .core import EvaluationError, evaluate, load_cases, load_outputs

__all__ = ["EvaluationError", "evaluate", "load_cases", "load_outputs"]
__version__ = "0.1.0"
