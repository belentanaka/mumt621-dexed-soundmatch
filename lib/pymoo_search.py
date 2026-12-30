"""Pymoo-backed search algorithms over normalized genomes.

Random search and GA use pymoo's single-objective algorithms directly. CMA-ES
uses a small pymoo ``Algorithm`` subclass so the fixed evaluation budget,
partial final generation, and optional IPOP restart can be controlled exactly;
the numerical CMA-ES engine remains pycma, which pymoo's own CMA-ES wrapper
also uses.

All searches operate on flat float genomes in ``[0, 1]`` and call only an
injected ``evaluate(genome) -> float`` objective. Decoding, rendering, loss
calculation, and per-evaluation logging remain outside these classes. Every
candidate is evaluated and counted once with no fitness cache or duplicate
filtering.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

import cma
from cma.boundary_handler import BoundTransform
import numpy as np
from pymoo.algorithms.soo.nonconvex.ga import (
    FitnessSurvival,
    GA,
    comp_by_cv_and_fitness,
)
from pymoo.algorithms.soo.nonconvex.random_search import (
    RandomSearch as _PymooRandomSearch,
)
from pymoo.core.algorithm import Algorithm
from pymoo.core.population import Population
from pymoo.core.problem import Problem
from pymoo.core.termination import NoTermination
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.optimize import minimize
from pymoo.termination import get_termination

LOW = 0.0
HIGH = 1.0
DEFAULT_BUDGET = 40_000
_RESTART_POLICIES = ("none", "ipop")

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


# ---------------------------------------------------------------------------
# Random search
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Genetic algorithm
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# CMA-ES
# ---------------------------------------------------------------------------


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
