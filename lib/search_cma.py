"""Pymoo-protocol CMA-ES over normalized genomes.

The numerical engine is pycma, which pymoo's own CMA-ES wrapper also uses.
The pymoo ``Algorithm`` adapter enforces exact evaluation budgets, partial
final generations, and optional IPOP restarts.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cma
from cma.boundary_handler import BoundTransform
import numpy as np
from pymoo.core.algorithm import Algorithm
from pymoo.core.population import Population
from pymoo.core.termination import NoTermination
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from lib.search_common import (
    DEFAULT_BUDGET,
    HIGH,
    LOW,
    Evaluate,
    Genome,
    _ObjectiveProblem,
    _extract_result,
    _require_evaluations,
    _validate_n_genes,
    _validate_positive_int,
    _validate_search_init,
)

_RESTART_POLICIES = ("none", "ipop")


@dataclass(frozen=True)
class CMAConfig:
    """Configuration for the pymoo-protocol CMA-ES search."""

    n_evaluations: int = DEFAULT_BUDGET
    population_size: int | None = None
    sigma0: float = 0.1
    restart_policy: str = "none"

    def validate(self, n_genes: int) -> None:
        _validate_n_genes(n_genes)
        _validate_positive_int("n_evaluations", self.n_evaluations)
        if self.population_size is not None:
            _validate_positive_int(
                "population_size", self.population_size, minimum=2
            )
        if (
            isinstance(self.sigma0, bool)
            or not isinstance(self.sigma0, (int, float, np.floating))
            or not math.isfinite(float(self.sigma0))
            or float(self.sigma0) <= 0.0
        ):
            raise ValueError("sigma0 must be finite and positive")
        if self.restart_policy not in _RESTART_POLICIES:
            raise ValueError(
                "restart_policy must be one of "
                f"{_RESTART_POLICIES}, got {self.restart_policy!r}"
            )


@dataclass(frozen=True)
class CMAGenerationRecord:
    generation: int
    restart: int
    population_size: int
    population_best: float
    population_mean: float
    archive_best: float
    sigma: float


@dataclass(frozen=True)
class CMAResult:
    best_genome: np.ndarray
    best_fitness: float
    n_evaluations: int
    n_restarts: int
    history: tuple[CMAGenerationRecord, ...]


class _BudgetCMAES(Algorithm):
    """Pymoo algorithm adapter with exact-budget CMA-ES generations.

    Pymoo's stock ``CMAES`` evaluates whole generations and stops on internal
    convergence criteria, so it cannot in general stop at an exact arbitrary
    evaluation budget or enforce our IPOP-until-budget rule. This class uses
    the pymoo algorithm/evaluation loop while delegating the numerical update
    to pycma, and truncates only the final evaluation batch.
    """

    def __init__(self, config: CMAConfig) -> None:
        super().__init__(output=None)
        self.termination = NoTermination()
        self._config = config

    def _setup(self, problem, **kwargs) -> None:  # noqa: ANN001
        self._strategy = None
        self._population_size = self._config.population_size
        self._restart_index = 0
        self._generation = 0
        self._best_fitness: float | None = None
        self._best_genome: Genome | None = None
        self._pending: tuple[np.ndarray, bool] | None = None
        self.cma_history: list[CMAGenerationRecord] = []

    @property
    def restart_count(self) -> int:
        return int(self._restart_index)

    def _initialize_infill(self):  # noqa: ANN202
        return self._next_generation()

    def _infill(self):  # noqa: ANN202
        return self._next_generation()

    def _next_generation(self):  # noqa: ANN202
        if self._strategy is None:
            if self._restart_index == 0:
                initial_mean = np.full(self.problem.n_var, 0.5, dtype=float)
            else:
                initial_mean = self.random_state.uniform(
                    LOW, HIGH, size=self.problem.n_var
                )
            options: dict[str, object] = {
                "bounds": [LOW, HIGH],
                "BoundaryHandler": BoundTransform,
                "verbose": -9,
                "verb_log": 0,
                "verb_disp": 0,
                "randn": self._standard_normal,
            }
            if self._population_size is not None:
                options["popsize"] = int(self._population_size)
            self._strategy = cma.CMAEvolutionStrategy(
                initial_mean,
                float(self._config.sigma0),
                options,
            )
            if self._population_size is None:
                self._population_size = int(self._strategy.sp.popsize)

        candidates = self._strategy.ask()
        remaining = int(self._config.n_evaluations) - int(
            self.evaluator.n_eval
        )
        count = min(len(candidates), remaining)
        selected = np.asarray(candidates[:count], dtype=float).copy()
        if not np.all(np.isfinite(selected)):
            raise RuntimeError("CMA-ES produced non-finite candidate")
        if np.any(selected < LOW - 1e-9) or np.any(selected > HIGH + 1e-9):
            raise RuntimeError(
                "CMA-ES produced out-of-bounds candidate: "
                f"[{float(np.min(selected))!r}, {float(np.max(selected))!r}]"
            )
        selected = np.clip(selected, LOW, HIGH)
        self._pending = (selected, count == len(candidates))
        return Population.new("X", selected)

    def _standard_normal(self, rows: int, cols: int) -> np.ndarray:
        return self.random_state.standard_normal((int(rows), int(cols)))

    def _initialize_advance(self, infills=None, **kwargs) -> None:  # noqa: ANN001
        self._process_generation(infills)

    def _advance(self, infills=None, **kwargs) -> None:  # noqa: ANN001
        self._process_generation(infills)

    def _process_generation(self, infills) -> None:  # noqa: ANN001
        if infills is None or self._pending is None:
            raise RuntimeError("CMA-ES received no evaluated population")
        selected, full_batch = self._pending
        self._pending = None

        X = np.asarray(infills.get("X"), dtype=float)
        F = np.asarray(infills.get("F"), dtype=float)[:, 0]
        population_best = float(np.min(F))
        best_index = int(np.argmin(F))

        if self._best_fitness is None or population_best < self._best_fitness:
            self._best_fitness = population_best
            self._best_genome = X[best_index].copy()

        if full_batch:
            self._strategy.tell(list(selected), F.tolist())

        self.cma_history.append(
            CMAGenerationRecord(
                generation=int(self._generation),
                restart=int(self._restart_index),
                population_size=int(len(X)),
                population_best=population_best,
                population_mean=float(np.mean(F)),
                archive_best=float(self._best_fitness),
                sigma=float(self._strategy.sigma),
            )
        )
        self._generation += 1
        self.pop = infills

        should_restart = (
            full_batch
            and self._config.restart_policy == "ipop"
            and int(self.evaluator.n_eval) < int(self._config.n_evaluations)
            and bool(self._strategy.stop())
        )
        if should_restart:
            self._restart_index += 1
            if self._population_size is not None:
                self._population_size = max(
                    2, 2 * int(self._population_size)
                )
            self._strategy = None

    def _set_optimum(self) -> None:
        if self._best_genome is None or self._best_fitness is None:
            self.opt = None
            return
        self.opt = Population.new(
            "X",
            self._best_genome.reshape(1, -1),
            F=[[self._best_fitness]],
        )


class CMASearch:
    """CMA-ES with pymoo's problem/evaluation protocol and exact budget."""

    def __init__(
        self,
        evaluate: Evaluate,
        n_genes: int,
        config: CMAConfig,
        rng: np.random.Generator,
    ) -> None:
        _validate_search_init(evaluate, rng, n_genes)
        config.validate(n_genes)

        self._evaluate = evaluate
        self._n_genes = int(n_genes)
        self._config = config
        self._rng = rng

    def run(self) -> CMAResult:
        cfg = self._config
        budget = int(cfg.n_evaluations)
        problem = _ObjectiveProblem(self._evaluate, self._n_genes)
        algorithm = _BudgetCMAES(cfg)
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
        alg = res.algorithm
        return CMAResult(
            best_genome=best_genome,
            best_fitness=best_fitness,
            n_evaluations=budget,
            n_restarts=int(alg.restart_count),
            history=tuple(alg.cma_history),
        )
