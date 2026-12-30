"""Unit tests for the pymoo-backed search algorithms."""

import unittest

import numpy as np

from lib.evaluator import BestSoFarLogger
from lib.pymoo_search import (
    CMAConfig,
    CMASearch,
    GAConfig,
    GASearch,
    RandomSearch,
    RandomSearchConfig,
)


def make_ga_config(**overrides):
    values = dict(
        n_evaluations=200,
        pop_size=10,
        n_offsprings=10,
        tournament_pressure=2,
        crossover_prob_var=0.5,
        sbx_eta=15.0,
        mutation_prob=1.0,
        mutation_prob_var=None,
        mutation_eta=20.0,
    )
    values.update(overrides)
    return GAConfig(**values)


def make_cma_config(**overrides):
    values = dict(
        n_evaluations=200,
        population_size=8,
        sigma0=0.3,
        restart_policy="none",
    )
    values.update(overrides)
    return CMAConfig(**values)


class PymooSearchConfigTests(unittest.TestCase):
    def test_defaults_use_new_study_budget(self):
        self.assertEqual(RandomSearchConfig().n_evaluations, 40_000)
        ga = GAConfig()
        self.assertEqual(ga.n_evaluations, 40_000)
        self.assertEqual(ga.pop_size, 200)
        self.assertEqual(ga.n_offsprings, 200)
        self.assertEqual(ga.tournament_pressure, 2)
        self.assertEqual(ga.crossover_prob_var, 0.5)
        self.assertEqual(ga.sbx_eta, 15.0)
        self.assertEqual(ga.mutation_prob, 1.0)
        self.assertIsNone(ga.mutation_prob_var)
        self.assertEqual(ga.mutation_eta, 20.0)
        cma = CMAConfig()
        self.assertEqual(cma.n_evaluations, 40_000)
        self.assertIsNone(cma.population_size)
        self.assertEqual(cma.sigma0, 0.1)
        self.assertEqual(cma.restart_policy, "none")
        for n_genes in (12, 24, 36, 48):
            RandomSearchConfig().validate(n_genes)
            ga.validate(n_genes)
            cma.validate(n_genes)

    def test_screening_budget_is_compatible_with_default_ga(self):
        config = GAConfig(n_evaluations=4_000)
        config.validate(24)
        config.validate(48)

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

    def test_rejects_invalid_ga_configuration(self):
        for overrides in (
            dict(n_evaluations=0),
            dict(n_evaluations=True),
            dict(pop_size=1),
            dict(pop_size=True),
            dict(n_offsprings=1),
            dict(tournament_pressure=1),
            dict(crossover_prob_var=-0.1),
            dict(crossover_prob_var=1.1),
            dict(crossover_prob_var=float("nan")),
            dict(sbx_eta=1.0),
            dict(sbx_eta=float("nan")),
            dict(mutation_prob=0.0),
            dict(mutation_prob=1.1),
            dict(mutation_prob_var=0.0),
            dict(mutation_prob_var=1.1),
            dict(mutation_eta=1.0),
            dict(mutation_eta=101.0),
            dict(mutation_eta=float("nan")),
        ):
            with self.assertRaises(ValueError, msg=repr(overrides)):
                make_ga_config(**overrides).validate(24)

        # n_evaluations must equal pop_size + n_generations * n_offsprings.
        with self.assertRaises(ValueError):
            make_ga_config(n_evaluations=201).validate(24)
        with self.assertRaises(ValueError):
            make_ga_config(n_evaluations=5, pop_size=10, n_offsprings=5).validate(24)
        for bad_genes in (0, -1, True, False, 24.0):
            with self.assertRaises(ValueError, msg=repr(bad_genes)):
                make_ga_config().validate(bad_genes)

        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            GASearch(None, 24, make_ga_config(), rng)
        with self.assertRaises(TypeError):
            GASearch(lambda g: 0.0, 24, make_ga_config(), rng=123)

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


class PymooGASearchTests(unittest.TestCase):
    def make_search(self, evaluate, n_genes=24, seed=7, **overrides):
        return GASearch(
            evaluate=evaluate,
            n_genes=n_genes,
            config=make_ga_config(**overrides),
            rng=np.random.default_rng(seed),
        )

    def test_exact_budget_returns_best_and_history(self):
        evaluated = []

        def objective(genome):
            evaluated.append(genome.copy())
            return float(np.sum((genome - 0.3) ** 2))

        # 8 initial + 8 generations * 6 offspring = 56 evaluations.
        result = self.make_search(
            objective,
            n_genes=24,
            n_evaluations=56,
            pop_size=8,
            n_offsprings=6,
        ).run()

        self.assertEqual(len(evaluated), 56)
        self.assertEqual(result.n_evaluations, 56)
        self.assertEqual(len(result.history), 9)
        self.assertEqual(
            [record.generation for record in result.history],
            list(range(9)),
        )
        self.assertTrue(
            all(record.population_size == 8 for record in result.history)
        )
        archive = [record.archive_best for record in result.history]
        self.assertEqual(archive, sorted(archive, reverse=True))
        self.assertEqual(result.best_fitness, archive[-1])

        fitnesses = [float(np.sum((g - 0.3) ** 2)) for g in evaluated]
        best_index = int(np.argmin(fitnesses))
        self.assertEqual(result.best_fitness, fitnesses[best_index])
        np.testing.assert_array_equal(result.best_genome, evaluated[best_index])

        stacked = np.stack(evaluated)
        self.assertEqual(stacked.shape, (56, 24))
        self.assertTrue(np.all(np.isfinite(stacked)))
        self.assertTrue(np.all((stacked >= 0.0) & (stacked <= 1.0)))

    def test_crn_first_population_matches_random_search(self):
        for pop_size in (100, 200):
            n_genes = 24
            entropy = [20270601, 1, 3, 0]
            rs_draws = []
            RandomSearch(
                lambda g: rs_draws.append(g.copy()) or float(np.sum(g)),
                n_genes,
                RandomSearchConfig(n_evaluations=pop_size),
                np.random.default_rng(np.random.SeedSequence(entropy)),
            ).run()

            ga_draws = []
            GASearch(
                lambda g: ga_draws.append(g.copy()) or float(np.sum(g)),
                n_genes,
                GAConfig(
                    n_evaluations=pop_size * 2,
                    pop_size=pop_size,
                    n_offsprings=pop_size,
                ),
                np.random.default_rng(np.random.SeedSequence(entropy)),
            ).run()

            self.assertEqual(len(ga_draws), pop_size * 2)
            np.testing.assert_array_equal(
                np.stack(rs_draws[:pop_size]),
                np.stack(ga_draws[:pop_size]),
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
                objective, seed=seed, n_evaluations=120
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
            seed=1,
            n_evaluations=1000,
            pop_size=20,
            n_offsprings=20,
        ).run()
        initial_best = float(
            np.min([np.sum((g - target) ** 2) for g in evaluated[:20]])
        )
        self.assertLess(result.best_fitness, 0.1)
        self.assertLess(result.best_fitness, initial_best)
        self.assertEqual(result.n_evaluations, 1000)

    def test_hostile_objective_and_nonfinite_rejection(self):
        seen = []

        def hostile(genome):
            seen.append(genome.copy())
            genome[:] = 99.0
            return 1.0

        result = self.make_search(hostile, n_evaluations=120).run()
        stacked = np.stack(seen)
        self.assertTrue(np.all((stacked >= 0.0) & (stacked <= 1.0)))
        self.assertEqual(result.best_fitness, 1.0)
        self.assertTrue(
            np.all((result.best_genome >= 0.0) & (result.best_genome <= 1.0))
        )
        for bad_value in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                self.make_search(
                    lambda g, value=bad_value: value, n_evaluations=120
                ).run()

    def test_integrates_with_best_so_far_logger(self):
        n_evaluations = 120
        logger = BestSoFarLogger(
            lambda g: float(np.sum((g - 0.25) ** 2)),
            max_evaluations=n_evaluations,
        )
        result = GASearch(
            logger,
            n_genes=24,
            config=make_ga_config(n_evaluations=n_evaluations),
            rng=np.random.default_rng(99),
        ).run()

        self.assertTrue(logger.is_complete)
        self.assertEqual(logger.count, n_evaluations)
        fitness, best_so_far = logger.finalize(n_evaluations)
        self.assertEqual(float(best_so_far[-1]), result.best_fitness)
        self.assertEqual(float(np.min(fitness)), result.best_fitness)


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
