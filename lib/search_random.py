"""Pymoo-backed uniform random search over normalized genomes."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from pymoo.algorithms.soo.nonconvex.random_search import (
    RandomSearch as _PymooRandomSearch,
)
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from lib.search_common import (
    DEFAULT_BUDGET,
    Evaluate,
    Genome,
    _ObjectiveProblem,
    _extract_result,
    _require_evaluations,
    _validate_n_genes,
    _validate_positive_int,
    _validate_search_init,
)


@dataclass(frozen=True)
class RandomSearchConfig:
    """Configuration for pymoo uniform random search."""

    n_evaluations: int = DEFAULT_BUDGET

    def validate(self, n_genes: int) -> None:
        _validate_n_genes(n_genes)
        _validate_positive_int("n_evaluations", self.n_evaluations)


@dataclass(frozen=True)
class RandomSearchResult:
    best_genome: np.ndarray
    best_fitness: float
    n_evaluations: int


class RandomSearch:
    """Uniform random search using pymoo's ``RandomSearch`` algorithm."""

    def __init__(
        self,
        evaluate: Evaluate,
        n_genes: int,
        config: RandomSearchConfig,
        rng: np.random.Generator,
    ) -> None:
        _validate_search_init(evaluate, rng, n_genes)
        config.validate(n_genes)

        self._evaluate = evaluate
        self._n_genes = int(n_genes)
        self._config = config
        self._rng = rng

    def run(self) -> RandomSearchResult:
        cfg = self._config
        budget = int(cfg.n_evaluations)
        problem = _ObjectiveProblem(self._evaluate, self._n_genes)

        # Pick a batch size that divides the budget exactly. The default 100
        # matches GA's initial population size and keeps iteration overhead low
        # for 4,000 and 40,000 evaluation campaigns.
        points_per_iteration = math.gcd(budget, 100)
        algorithm = _PymooRandomSearch(
            n_points_per_iteration=points_per_iteration,
            sampling=FloatRandomSampling(),
        )
        res = minimize(
            problem,
            algorithm,
            get_termination("n_eval", budget),
            seed=self._rng,
            verbose=False,
            progress=False,
        )
        _require_evaluations(res, budget)
        best_genome, best_fitness = _extract_result(res)
        return RandomSearchResult(
            best_genome=best_genome,
            best_fitness=best_fitness,
            n_evaluations=budget,
        )

