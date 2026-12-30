"""Unit tests for the pymoo-backed random search."""

import unittest

import numpy as np

from lib.evaluation.evaluator import BestSoFarLogger
from lib.search.random import RandomSearch, RandomSearchConfig


class SearchRandomConfigTests(unittest.TestCase):
    def test_defaults_use_new_study_budget(self):
        config = RandomSearchConfig()
        self.assertEqual(config.n_evaluations, 40_000)
        for n_genes in (12, 24, 36, 48):
            config.validate(n_genes)

    def test_rejects_invalid_random_search_configuration(self):
        for bad_budget in (0, -5, True, False, 10.5, float("nan")):
            with self.assertRaises(ValueError, msg=repr(bad_budget)):
                RandomSearchConfig(n_evaluations=bad_budget).validate(24)
        for bad_genes in (0, -1, True, False, 24.0):
            with self.assertRaises(ValueError, msg=repr(bad_genes)):
                RandomSearchConfig().validate(bad_genes)
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            RandomSearch(None, 24, RandomSearchConfig(), rng)
        with self.assertRaises(TypeError):
            RandomSearch(lambda g: 0.0, 24, RandomSearchConfig(), rng=123)
        with self.assertRaises(TypeError):
            RandomSearch(
                lambda g: 0.0,
                24,
                RandomSearchConfig(),
                rng=np.random.RandomState(0),
            )


class PymooRandomSearchTests(unittest.TestCase):
    def make_search(self, evaluate, n_genes=24, seed=7, **overrides):
        return RandomSearch(
            evaluate=evaluate,
            n_genes=n_genes,
            config=RandomSearchConfig(**overrides),
            rng=np.random.default_rng(seed),
        )

    def test_exact_budget_returns_best_and_bounds_candidates(self):
        evaluated = []

        def objective(genome):
            evaluated.append(genome.copy())
            return float(np.sum((genome - 0.3) ** 2))

        result = self.make_search(
            objective, n_evaluations=257
        ).run()

        self.assertEqual(len(evaluated), 257)
        self.assertEqual(result.n_evaluations, 257)
        fitnesses = [float(np.sum((g - 0.3) ** 2)) for g in evaluated]
        best_index = int(np.argmin(fitnesses))
        self.assertEqual(result.best_fitness, fitnesses[best_index])
        np.testing.assert_array_equal(result.best_genome, evaluated[best_index])

        stacked = np.stack(evaluated)
        self.assertEqual(stacked.shape, (257, 24))
        self.assertTrue(np.all(np.isfinite(stacked)))
        self.assertTrue(np.all((stacked >= 0.0) & (stacked <= 1.0)))

    def test_determinism_and_global_rng_independence(self):
        def run(seed, global_seed):
            np.random.seed(global_seed)
            state_before = np.random.get_state()
            evaluated = []

            def objective(genome):
                evaluated.append(genome.copy())
                return float(np.sum(np.abs(genome - 0.4)))

            result = self.make_search(
                objective, seed=seed, n_evaluations=150
            ).run()
            state_after = np.random.get_state()
            self.assertTrue(
                np.array_equal(state_before[1], state_after[1])
            )
            self.assertEqual(state_before[2:], state_after[2:])
            return result, np.stack(evaluated)

        first, first_genomes = run(seed=123, global_seed=111)
        second, second_genomes = run(seed=123, global_seed=999)
        other, other_genomes = run(seed=124, global_seed=111)

        np.testing.assert_array_equal(first_genomes, second_genomes)
        np.testing.assert_array_equal(first.best_genome, second.best_genome)
        self.assertEqual(first.best_fitness, second.best_fitness)
        self.assertFalse(np.array_equal(first_genomes, other_genomes))
        self.assertFalse(np.array_equal(first.best_genome, other.best_genome))

    def test_hostile_objective_cannot_mutate_best_and_nonfinite_rejected(self):
        seen = []

        def hostile(genome):
            seen.append(genome.copy())
            genome[:] = 99.0
            return 1.0

        result = self.make_search(hostile, n_evaluations=40).run()
        stacked = np.stack(seen)
        self.assertTrue(np.all((stacked >= 0.0) & (stacked <= 1.0)))
        self.assertEqual(result.best_fitness, 1.0)
        self.assertTrue(
            np.all((result.best_genome >= 0.0) & (result.best_genome <= 1.0))
        )
        self.assertTrue(
            any(np.array_equal(result.best_genome, g) for g in seen)
        )
        for bad_value in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                self.make_search(
                    lambda g, value=bad_value: value, n_evaluations=20
                ).run()

    def test_integrates_with_best_so_far_logger(self):
        n_evaluations = 120
        logger = BestSoFarLogger(
            lambda g: float(np.sum((g - 0.25) ** 2)),
            max_evaluations=n_evaluations,
        )
        result = RandomSearch(
            logger,
            n_genes=24,
            config=RandomSearchConfig(n_evaluations=n_evaluations),
            rng=np.random.default_rng(99),
        ).run()

        self.assertTrue(logger.is_complete)
        self.assertEqual(logger.count, n_evaluations)
        fitness, best_so_far = logger.finalize(n_evaluations)
        self.assertEqual(float(best_so_far[-1]), result.best_fitness)
        self.assertEqual(float(np.min(fitness)), result.best_fitness)


if __name__ == "__main__":
    unittest.main()
