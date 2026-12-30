"""Execute one search run using the shared evaluator and search classes."""

from __future__ import annotations

import numpy as np

from lib.evaluation.evaluator import BestSoFarLogger, TargetEvaluator
from lib.experiment.spec import RawRunResult, RunSpec
from lib.experiment.targets import ResolvedTarget
from lib.search.cma import CMAConfig, CMASearch
from lib.search.ga import GAConfig, GASearch
from lib.search.random import RandomSearch, RandomSearchConfig


def execute_run(
    spec: RunSpec,
    target: ResolvedTarget,
    *,
    device: str,
) -> RawRunResult:
    """Run one exact-budget search and return its raw per-evaluation record."""
    if target.ref != spec.target:
        raise ValueError("resolved target does not match the run specification")

    evaluator = TargetEvaluator(
        target.active_ops,
        target.audio,
        device=device,
    )
    n_genes = int(evaluator.n_params)
    if isinstance(
        spec.search_config, (GAConfig, CMAConfig, RandomSearchConfig)
    ):
        spec.search_config.validate(n_genes)
    else:
        raise TypeError("unsupported search configuration")

    logger = BestSoFarLogger(evaluator, spec.search_config.n_evaluations)
    rng = np.random.default_rng(np.random.SeedSequence(spec.seed_entropy))

    if isinstance(spec.search_config, GAConfig):
        result = GASearch(
            logger,
            n_genes,
            spec.search_config,
            rng,
        ).run()
    elif isinstance(spec.search_config, CMAConfig):
        result = CMASearch(
            logger,
            n_genes,
            spec.search_config,
            rng,
        ).run()
    else:
        result = RandomSearch(
            logger,
            n_genes,
            spec.search_config,
            rng,
        ).run()

    fitness, best_so_far = logger.finalize(spec.search_config.n_evaluations)
    if result.n_evaluations != spec.search_config.n_evaluations:
        raise RuntimeError("search returned the wrong evaluation count")
    if float(result.best_fitness) != float(best_so_far[-1]):
        raise RuntimeError("search best fitness does not match the evaluator trace")

    return RawRunResult(
        spec=spec,
        silence_loss=float(evaluator.silence_loss),
        best_fitness=float(result.best_fitness),
        best_genome=np.asarray(result.best_genome, dtype=np.float64),
        fitness=fitness,
        best_so_far=best_so_far,
    )
