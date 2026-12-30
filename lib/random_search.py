"""Compatibility shim for the archived legacy random-search implementation.

The implementation has moved to ``lib.archive.random_search``. New work should
use ``lib.pymoo_search``.
"""

from lib.archive.random_search import (
    Evaluate,
    Genome,
    RandomSearch,
    RandomSearchConfig,
    RandomSearchResult,
)

__all__ = [
    "Evaluate",
    "Genome",
    "RandomSearch",
    "RandomSearchConfig",
    "RandomSearchResult",
]
