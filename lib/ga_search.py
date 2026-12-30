"""Compatibility shim for the archived legacy GA implementation.

The implementation has moved to ``lib.archive.ga_search``. New work should use
``lib.pymoo_search``.
"""

from lib.archive.ga_search import (
    HIGH,
    LOW,
    Evaluate,
    GAConfig,
    GAResult,
    GASearch,
    Genome,
    GenerationRecord,
)

__all__ = [
    "HIGH",
    "LOW",
    "Evaluate",
    "GAConfig",
    "GAResult",
    "GASearch",
    "Genome",
    "GenerationRecord",
]
