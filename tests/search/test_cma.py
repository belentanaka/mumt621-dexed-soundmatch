"""Unit tests for the pymoo-protocol CMA-ES search."""

import unittest

import numpy as np

from lib.evaluation.evaluator import BestSoFarLogger
from lib.search.cma import CMAConfig, CMASearch


def make_cma_config(**overrides):
    values = dict(
        n_evaluations=200,
        population_size=8,
        sigma0=0.3,
        restart_policy="none",
    )
    values.update(overrides)
    return CMAConfig(**values)


class SearchCMAConfigTests(unittest.TestCase):
    def test_defaults_use_new_study_budget(self):
        cma = CMAConfig()
        self.assertEqual(cma.n_evaluations, 40_000)
        self.assertIsNone(cma.population_size)
        self.assertEqual(cma.sigma0, 0.1)
        self.assertEqual(cma.restart_policy, "none")
        for n_genes in (12, 24, 36, 48):
            cma.validate(n_genes)

    def test_rejects_invalid_cma_configuration(self):
        for overrides in (
            dict(n_evaluations=0),
            dict(n_evaluations=True),
            dict(n_evaluations=10.5),
            dict(population_size=1),
            dict(population_size=True),
            dict(sigma0=0.0),
            dict(sigma0=-0.1),
            dict(sigma0=True),
            dict(sigma0=float("nan")),
            dict(sigma0=float("inf")),
            dict(restart_policy="bipop"),
        ):
            with self.assertRaises(ValueError, msg=repr(overrides)):
                make_cma_config(**overrides).validate(24)
        for bad_genes in (0, -1, True, False, 24.0):
            with self.assertRaises(ValueError, msg=repr(bad_genes)):
                make_cma_config().validate(bad_genes)

        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            CMASearch(None, 24, make_cma_config(), rng)
        with self.assertRaises(TypeError):
            CMASearch(lambda g: 0.0, 24, make_cma_config(), rng=123)


class PymooCMASearchTests(unittest.TestCase):
    def make_search(self, evaluate, n_genes=24, seed=7, **overrides):
        return CMASearch(
            evaluate=evaluate,
            n_genes=n_genes,
            config=make_cma_config(**overrides),
            rng=np.random.default_rng(seed),
        )

    def test_exact_budget_with_partial_final_generation(self):
        evaluated = []

        def objective(genome):
            evaluated.append(genome.copy())
            return float(np.sum((genome - 0.3) ** 2))

        # 257 = 19 full generations * 13 + 10 remaining for 24 genes.
        result = self.make_search(
            objective,
            n_genes=24,
            seed=7,
            n_evaluations=257,
            population_size=None,
        ).run()

        self.assertEqual(len(evaluated), 257)
        self.assertEqual(result.n_evaluations, 257)
        self.assertEqual(result.n_restarts, 0)
        self.assertEqual(sum(r.population_size for r in result.history), 257)
        self.assertEqual(len(result.history), 20)
        self.assertEqual(result.history[0].population_size, 13)
        self.assertEqual(result.history[-1].population_size, 10)

        fitnesses = [float(np.sum((g - 0.3) ** 2)) for g in evaluated]
        best_index = int(np.argmin(fitnesses))
        self.assertEqual(result.best_fitness, fitnesses[best_index])
        np.testing.assert_array_equal(result.best_genome, evaluated[best_index])

        stacked = np.stack(evaluated)
        self.assertEqual(stacked.shape, (257, 24))
        self.assertTrue(np.all(np.isfinite(stacked)))
        self.assertTrue(np.all((stacked >= 0.0) & (stacked <= 1.0)))
        archive = [record.archive_best for record in result.history]
        self.assertEqual(archive, sorted(archive, reverse=True))
        self.assertEqual(result.best_fitness, archive[-1])

    def test_ipop_restarts_and_consumes_budget(self):
        result = self.make_search(
            lambda genome: 1.0,
            n_genes=24,
            n_evaluations=40,
            population_size=4,
            restart_policy="ipop",
        ).run()
        self.assertEqual(result.n_evaluations, 40)
        self.assertEqual(result.n_restarts, 3)
        self.assertEqual(sum(r.population_size for r in result.history), 40)
        self.assertEqual(
            [(r.restart, r.population_size) for r in result.history],
            [(0, 4), (1, 8), (2, 16), (3, 12)],
        )
        self.assertEqual(result.best_fitness, 1.0)

    def test_no_restart_policy_consumes_full_budget_on_constant_objective(self):
        result = self.make_search(
            lambda genome: 1.0,
            n_genes=24,
            n_evaluations=40,
            population_size=4,
            restart_policy="none",
        ).run()
        self.assertEqual(result.n_evaluations, 40)
        self.assertEqual(result.n_restarts, 0)
        self.assertEqual(len(result.history), 10)
        self.assertTrue(
            all(r.population_size == 4 for r in result.history)
        )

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
        self.assertEqual(first.history, second.history)
        self.assertFalse(np.array_equal(first_genomes, other_genomes))
        self.assertFalse(np.array_equal(first.best_genome, other.best_genome))

    def test_improves_synthetic_sphere_objective(self):
        target = np.full(24, 0.5)
        evaluated = []

        def objective(genome):
            evaluated.append(genome.copy())
            return float(np.sum((genome - target) ** 2))

        result = self.make_search(
            objective,
            n_genes=24,
            seed=1,
            n_evaluations=1000,
            population_size=None,
        ).run()
        initial_best = float(
            np.min([np.sum((g - target) ** 2) for g in evaluated[:13]])
        )
        self.assertLess(result.best_fitness, 0.05)
        self.assertLess(result.best_fitness, initial_best)
        self.assertEqual(result.n_evaluations, 1000)

    def test_hostile_objective_and_nonfinite_rejection(self):
        seen = []

        def hostile(genome):
            seen.append(genome.copy())
            genome[:] = 99.0
            return 1.0

        result = self.make_search(hostile, n_evaluations=80).run()
        stacked = np.stack(seen)
        self.assertTrue(np.all((stacked >= 0.0) & (stacked <= 1.0)))
        self.assertEqual(result.best_fitness, 1.0)
        self.assertTrue(
            np.all((result.best_genome >= 0.0) & (result.best_genome <= 1.0))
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
        result = CMASearch(
            logger,
            n_genes=24,
            config=make_cma_config(n_evaluations=n_evaluations),
            rng=np.random.default_rng(99),
        ).run()

        self.assertTrue(logger.is_complete)
        self.assertEqual(logger.count, n_evaluations)
        fitness, best_so_far = logger.finalize(n_evaluations)
        self.assertEqual(float(best_so_far[-1]), result.best_fitness)
        self.assertEqual(float(np.min(fitness)), result.best_fitness)


if __name__ == "__main__":
    unittest.main()
