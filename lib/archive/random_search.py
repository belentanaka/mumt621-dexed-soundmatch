"""Budget-matched uniform random search over normalized genomes.

Like ``GASearch``, the search operates only on flat float genomes and scalar
fitness values. Decoding, rendering, loss calculation, and evaluation logging
belong in an injected objective callable shared with ``GASearch``.

Candidates are drawn i.i.d. from Uniform(0, 1)^N via ``rng.random(n_genes)``,
matching both the GA's initial population distribution and the uniform
random-search baseline used in the Lean GA calibration campaign
(``lib.ga_calibration``). Default budget matches the frozen ``GAConfig``
budget of 20,100 evaluations (``mu=100``, ``lam=50``, ``n_gen=400``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Evaluate = Callable[[np.ndarray], float]
Genome = np.ndarray


@dataclass(frozen=True)
class RandomSearchConfig:
    """Search configuration for uniform random search.

    ``n_evaluations`` is the exact number of objective calls per run. The
    default equals ``GAConfig().n_evaluations`` (20,100); runners can also set
    it explicitly from a given ``GAConfig.n_evaluations`` to budget-match.
    """

    n_evaluations: int = 20_100

    def validate(self, n_genes: int) -> None:
        if (
            isinstance(n_genes, bool)
            or not isinstance(n_genes, (int, np.integer))
            or n_genes <= 0
        ):
            raise ValueError("n_genes must be a positive integer")
        if (
            isinstance(self.n_evaluations, bool)
            or not isinstance(self.n_evaluations, (int, np.integer))
            or self.n_evaluations <= 0
        ):
            raise ValueError("n_evaluations must be a positive integer")


@dataclass(frozen=True)
class RandomSearchResult:
    best_genome: np.ndarray
    best_fitness: float
    n_evaluations: int


class RandomSearch:
    """Uniform random search using i.i.d. normalized draws in [0, 1].

    No fitness cache or duplicate filtering is applied: every candidate is
    evaluated and consumes one objective call, matching ``GASearch`` and
    ``TargetEvaluator``. Given the same seed and ``n_genes`` as a ``GASearch``
    run, the first ``mu`` candidates equal the GA's initial population
    (common random numbers pairing).
    """

    def __init__(
        self,
        evaluate: Evaluate,
        n_genes: int,
        config: RandomSearchConfig,
        rng: np.random.Generator,
    ) -> None:
        if not callable(evaluate):
            raise TypeError("evaluate must be callable")
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        config.validate(n_genes)

        self._evaluate = evaluate
        self._n_genes = int(n_genes)
        self._config = config
        self._rng = rng

        self._n_evaluations = 0
        self._best_genome: Genome | None = None
        self._best_fitness = np.inf

    def run(self) -> RandomSearchResult:
        """Evaluate ``config.n_evaluations`` draws and return the best found."""
        cfg = self._config
        self._n_evaluations = 0
        self._best_genome = None
        self._best_fitness = np.inf

        for _ in range(cfg.n_evaluations):
            genome = self._rng.random(self._n_genes)
            value = float(self._evaluate(genome.copy()))
            if not np.isfinite(value):
                raise ValueError(
                    f"objective returned non-finite fitness: {value!r}"
                )

            self._n_evaluations += 1
            if value < self._best_fitness:
                self._best_fitness = value
                self._best_genome = genome.copy()

        if self._n_evaluations != cfg.n_evaluations:
            raise RuntimeError(
                f"expected {cfg.n_evaluations} evaluations, "
                f"made {self._n_evaluations}"
            )
        if self._best_genome is None:
            raise RuntimeError("search produced no best candidate")

        return RandomSearchResult(
            best_genome=self._best_genome.copy(),
            best_fitness=float(self._best_fitness),
            n_evaluations=self._n_evaluations,
        )
