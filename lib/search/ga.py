"""Pymoo-backed real-coded genetic algorithm over normalized genomes."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from pymoo.algorithms.soo.nonconvex.ga import (
    FitnessSurvival,
    GA,
    comp_by_cv_and_fitness,
)
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from lib.search.common import (
    DEFAULT_BUDGET,
    Evaluate,
    Genome,
    _ObjectiveProblem,
    _extract_result,
    _require_evaluations,
    _validate_eta,
    _validate_n_genes,
    _validate_positive_int,
    _validate_probability,
    _validate_search_init,
)


@dataclass(frozen=True)
class GAConfig:
    """Configuration for the pymoo real-coded GA.

    ``n_evaluations`` must equal ``pop_size + n_generations * n_offsprings``
    for a non-negative integer generation count, ensuring the pymoo run uses
    the exact configured budget. The default 40,000 budget therefore gives
    200 + 199 * 200 evaluations with the default population settings.
    """

    n_evaluations: int = DEFAULT_BUDGET
    pop_size: int = 200
    n_offsprings: int = 200
    tournament_pressure: int = 2
    crossover_prob_var: float = 0.5
    sbx_eta: float = 15.0
    mutation_prob: float = 1.0
    mutation_prob_var: float | None = None
    mutation_eta: float = 20.0

    def validate(self, n_genes: int) -> None:
        _validate_n_genes(n_genes)
        _validate_positive_int("n_evaluations", self.n_evaluations)
        _validate_positive_int("pop_size", self.pop_size, minimum=2)
        _validate_positive_int("n_offsprings", self.n_offsprings, minimum=2)
        _validate_positive_int(
            "tournament_pressure", self.tournament_pressure, minimum=2
        )
        _validate_probability(
            "crossover_prob_var", self.crossover_prob_var, allow_zero=True
        )
        _validate_eta("sbx_eta", self.sbx_eta)
        _validate_probability(
            "mutation_prob", self.mutation_prob, allow_zero=False
        )
        if self.mutation_prob_var is not None:
            _validate_probability(
                "mutation_prob_var", self.mutation_prob_var, allow_zero=False
            )
        _validate_eta("mutation_eta", self.mutation_eta, upper=100.0)

        pop_size = int(self.pop_size)
        offspring = int(self.n_offsprings)
        budget = int(self.n_evaluations)
        if budget < pop_size or (budget - pop_size) % offspring != 0:
            raise ValueError(
                "n_evaluations must equal pop_size + n_generations * "
                "n_offsprings; use a compatible budget or population settings"
            )


@dataclass(frozen=True)
class GAGenerationRecord:
    generation: int
    population_size: int
    population_best: float
    population_mean: float
    archive_best: float


@dataclass(frozen=True)
class GAResult:
    best_genome: np.ndarray
    best_fitness: float
    n_evaluations: int
    history: tuple[GAGenerationRecord, ...]


class GASearch:
    """Real-coded GA using pymoo's synchronous GA components."""

    def __init__(
        self,
        evaluate: Evaluate,
        n_genes: int,
        config: GAConfig,
        rng: np.random.Generator,
    ) -> None:
        _validate_search_init(evaluate, rng, n_genes)
        config.validate(n_genes)

        self._evaluate = evaluate
        self._n_genes = int(n_genes)
        self._config = config
        self._rng = rng

    def run(self) -> GAResult:
        cfg = self._config
        budget = int(cfg.n_evaluations)
        problem = _ObjectiveProblem(self._evaluate, self._n_genes)

        selection = TournamentSelection(
            func_comp=comp_by_cv_and_fitness,
            pressure=int(cfg.tournament_pressure),
        )
        crossover = SBX(
            prob_var=float(cfg.crossover_prob_var),
            eta=float(cfg.sbx_eta),
            n_offsprings=2,
        )
        mutation = PM(
            prob=float(cfg.mutation_prob),
            eta=float(cfg.mutation_eta),
            prob_var=(
                None
                if cfg.mutation_prob_var is None
                else float(cfg.mutation_prob_var)
            ),
            at_least_once=False,
        )
        algorithm = GA(
            pop_size=int(cfg.pop_size),
            n_offsprings=int(cfg.n_offsprings),
            sampling=FloatRandomSampling(),
            selection=selection,
            crossover=crossover,
            mutation=mutation,
            survival=FitnessSurvival(),
            eliminate_duplicates=False,
        )

        history: list[GAGenerationRecord] = []
        archive_best = math.inf

        def record_generation(alg) -> None:  # noqa: ANN001
            nonlocal archive_best
            fitness = np.asarray(alg.pop.get("F"), dtype=float)[:, 0]
            pop_best = float(np.min(fitness))
            archive_best = min(archive_best, pop_best)
            history.append(
                GAGenerationRecord(
                    generation=len(history),
                    population_size=int(len(fitness)),
                    population_best=pop_best,
                    population_mean=float(np.mean(fitness)),
                    archive_best=float(archive_best),
                )
            )

        res = minimize(
            problem,
            algorithm,
            get_termination("n_eval", budget),
            seed=self._rng,
            verbose=False,
            progress=False,
            callback=record_generation,
        )
        _require_evaluations(res, budget)
        best_genome, best_fitness = _extract_result(res)
        return GAResult(
            best_genome=best_genome,
            best_fitness=best_fitness,
            n_evaluations=budget,
            history=tuple(history),
        )

