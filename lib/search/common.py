"""Shared helpers for the pymoo-backed search algorithms.

The search classes operate on flat normalized genomes in ``[0, 1]`` and call
an injected scalar ``evaluate(genome) -> float`` objective. Every candidate is
evaluated and counted once; no fitness cache or duplicate filtering is applied.
"""

from __future__ import annotations

from collections.abc import Callable
import math

import numpy as np
from pymoo.core.problem import Problem

LOW = 0.0
HIGH = 1.0
DEFAULT_BUDGET = 40_000

Evaluate = Callable[[np.ndarray], float]
Genome = np.ndarray


def _validate_n_genes(n_genes: object) -> None:
    if (
        isinstance(n_genes, bool)
        or not isinstance(n_genes, (int, np.integer))
        or int(n_genes) <= 0
    ):
        raise ValueError("n_genes must be a positive integer")


def _validate_positive_int(name: str, value: object, minimum: int = 1) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or int(value) < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _validate_probability(name: str, value: object, *, allow_zero: bool) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.floating))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be finite")
    low_ok = float(value) >= 0.0 if allow_zero else float(value) > 0.0
    if not low_ok or float(value) > 1.0:
        bound = "[0, 1]" if allow_zero else "(0, 1]"
        raise ValueError(f"{name} must be in {bound}")


def _validate_eta(name: str, value: object, *, upper: float | None = None) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.floating))
        or not math.isfinite(float(value))
        or float(value) <= 1.0
    ):
        raise ValueError(f"{name} must be finite and > 1")
    if upper is not None and float(value) > upper:
        raise ValueError(f"{name} must be <= {upper}")


class _ObjectiveProblem(Problem):
    """Elementwise pymoo problem wrapping the injected scalar objective."""

    def __init__(self, evaluate: Evaluate, n_genes: int) -> None:
        super().__init__(
            n_var=int(n_genes),
            n_obj=1,
            xl=LOW,
            xu=HIGH,
            vtype=float,
            elementwise=True,
        )
        self._evaluate_candidate = evaluate

    def _evaluate(self, x, out, *args, **kwargs):  # noqa: ANN001
        genome = np.asarray(x, dtype=float).copy()
        if not np.all(np.isfinite(genome)):
            raise RuntimeError("algorithm produced non-finite candidate")
        if np.any(genome < LOW - 1e-9) or np.any(genome > HIGH + 1e-9):
            raise RuntimeError(
                "algorithm produced out-of-bounds candidate: "
                f"[{float(np.min(genome))!r}, {float(np.max(genome))!r}]"
            )
        genome = np.clip(genome, LOW, HIGH)
        value = float(self._evaluate_candidate(genome))
        if not math.isfinite(value):
            raise ValueError(f"objective returned non-finite fitness: {value!r}")
        out["F"] = [value]


def _validate_search_init(
    evaluate: Evaluate,
    rng: object,
    n_genes: object,
) -> None:
    if not callable(evaluate):
        raise TypeError("evaluate must be callable")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    _validate_n_genes(n_genes)


def _extract_result(res) -> tuple[Genome, float]:  # noqa: ANN001
    genome = np.asarray(res.X, dtype=float).copy()
    values = np.asarray(res.F, dtype=float).ravel()
    if values.size != 1:
        raise RuntimeError(f"expected one objective value, got {values.shape}")
    return genome, float(values[0])


def _require_evaluations(res, expected: int) -> None:  # noqa: ANN001
    actual = int(res.algorithm.evaluator.n_eval)
    if actual != int(expected):
        raise RuntimeError(
            f"expected {expected} evaluations, pymoo made {actual}"
        )

