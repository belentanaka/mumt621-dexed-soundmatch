"""Unit tests for budget-matched uniform random search."""

import unittest

import numpy as np

from lib.base_preset import make_base_preset
from lib.evaluator import BestSoFarLogger, TargetEvaluator
from lib.ga_search import GAConfig, GASearch
from lib.param_space import ParamSpace
from lib.random_search import RandomSearch, RandomSearchConfig
from lib.synth import Synth


def make_config(**overrides):
    values = dict(n_evaluations=150)
    values.update(overrides)
    return RandomSearchConfig(**values)


class RandomSearchTests(unittest.TestCase):
    def make_search(self, evaluate, n_genes=24, seed=7, **overrides):
        return RandomSearch(
            evaluate=evaluate,
            n_genes=n_genes,
            config=make_config(**overrides),
            rng=np.random.default_rng(seed),
        )

    def test_default_config_matches_frozen_ga_budget(self):
        config = RandomSearchConfig()
        self.assertEqual(config.n_evaluations, 20_100)
        self.assertEqual(config.n_evaluations, GAConfig().n_evaluations)
        for n_genes in (12, 24, 36, 48):
            config.validate(n_genes)

    def test_rejects_invalid_configuration(self):
        for bad_budget in (0, -5, True, False, 10.5, float("nan")):
            with self.assertRaises(ValueError, msg=repr(bad_budget)):
                RandomSearchConfig(n_evaluations=bad_budget).validate(24)

        config = make_config()
        for bad_genes in (0, -1, True, False, 24.0):
            with self.assertRaises(ValueError, msg=repr(bad_genes)):
                config.validate(bad_genes)

        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            RandomSearch(None, 24, config, rng)
        with self.assertRaises(TypeError):
            RandomSearch(lambda g: 0.0, 24, config, rng=123)
        with self.assertRaises(TypeError):
            RandomSearch(
                lambda g: 0.0, 24, config, rng=np.random.RandomState(0)
            )

    def test_run_uses_exact_budget_and_returns_best(self):
        evaluated = []

        def objective(genome):
            evaluated.append(genome.copy())
            return float(np.sum((genome - 0.3) ** 2))

        # Deliberately not a multiple of mu/lam: RS has no generational rounding.
        config = make_config(n_evaluations=257)
        result = RandomSearch(
            objective, 24, config, np.random.default_rng(7)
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

    def test_draws_are_bit_identical_to_calibration_uniform_loop(self):
        n_genes = 36
        n_evaluations = 150
        seed = 42
        evaluated = []
        result = self.make_search(
            lambda g: evaluated.append(g.copy()) or float(np.sum(g)),
            n_genes=n_genes,
            seed=seed,
            n_evaluations=n_evaluations,
        ).run()

        # Mirrors the inline calibration baseline in lib.ga_calibration.
        cal_rng = np.random.default_rng(seed)
        expected = np.stack(
            [cal_rng.random(n_genes) for _ in range(n_evaluations)]
        )
        np.testing.assert_array_equal(np.stack(evaluated), expected)

        batch_expected = np.random.default_rng(seed).random(
            (n_evaluations, n_genes)
        )
        np.testing.assert_array_equal(np.stack(evaluated), batch_expected)
        np.testing.assert_array_equal(
            result.best_genome, evaluated[int(np.argmin(np.sum(expected, axis=1)))]
        )

    def test_crn_first_mu_draws_match_ga_initial_population(self):
        n_genes = 24
        mu = 100
        seed = 20261226
        entropy = [seed, 1, 3, 2]

        rs_draws = []
        RandomSearch(
            lambda g: rs_draws.append(g.copy()) or float(np.sum(g)),
            n_genes,
            make_config(n_evaluations=250),
            np.random.default_rng(np.random.SeedSequence(entropy)),
        ).run()

        ga_draws = []
        ga_config = GAConfig(mu=mu, lam=50, n_gen=1)
        GASearch(
            lambda g: ga_draws.append(g.copy()) or float(np.sum(g)),
            n_genes,
            ga_config,
            np.random.default_rng(np.random.SeedSequence(entropy)),
        ).run()

        self.assertEqual(len(ga_draws), ga_config.n_evaluations)
        np.testing.assert_array_equal(
            np.stack(rs_draws[:mu]), np.stack(ga_draws[:mu])
        )

    def test_same_seed_reproduces_run(self):
        def objective(genome):
            return float(np.sum(np.abs(genome - 0.4)))

        first = self.make_search(objective, seed=123).run()
        second = self.make_search(objective, seed=123).run()
        other = self.make_search(objective, seed=124).run()

        np.testing.assert_array_equal(first.best_genome, second.best_genome)
        self.assertEqual(first.best_fitness, second.best_fitness)
        self.assertFalse(np.array_equal(first.best_genome, other.best_genome))

    def test_ties_keep_first_draw_and_objective_cannot_mutate_best(self):
        first_seen = []

        def hostile_objective(genome):
            first_seen.append(genome.copy())
            genome[:] = 99.0
            return 1.0

        result = self.make_search(
            hostile_objective, n_genes=12, seed=5, n_evaluations=20
        ).run()

        self.assertEqual(result.best_fitness, 1.0)
        np.testing.assert_array_equal(result.best_genome, first_seen[0])
        self.assertTrue(np.all((result.best_genome >= 0.0) & (result.best_genome <= 1.0)))

    def test_nonfinite_fitness_is_rejected(self):
        for bad_value in (float("nan"), float("inf"), float("-inf")):
            search = self.make_search(lambda g: bad_value)
            with self.assertRaises(ValueError):
                search.run()

    def test_integrates_with_best_so_far_logger(self):
        n_evaluations = 120
        logger = BestSoFarLogger(
            lambda g: float(np.sum((g - 0.25) ** 2)),
            max_evaluations=n_evaluations,
        )
        result = RandomSearch(
            logger,
            n_genes=12,
            config=make_config(n_evaluations=n_evaluations),
            rng=np.random.default_rng(99),
        ).run()

        self.assertTrue(logger.is_complete)
        self.assertEqual(logger.count, n_evaluations)
        fitness, best_so_far = logger.finalize(n_evaluations)
        self.assertEqual(float(best_so_far[-1]), result.best_fitness)
        self.assertEqual(float(np.min(fitness)), result.best_fitness)

    def test_end_to_end_with_target_evaluator_preserves_fixed_fields(self):
        active_ops = (0, 1)
        base = make_base_preset()
        base_before = np.asarray(base.to_array(), dtype=float).copy()
        space = ParamSpace.for_operators(base, active_ops)

        target_rng = np.random.default_rng(1234)
        target_preset = space.decode(target_rng.random(24))
        synth = Synth()
        synth.load_preset(target_preset)
        target_audio = synth.render()

        evaluator = TargetEvaluator(
            active_ops,
            target_audio,
            device="cpu",
            synth=synth,
        )
        self.assertEqual(evaluator.n_params, 24)

        n_evaluations = 16
        logger = BestSoFarLogger(evaluator.evaluate, n_evaluations)
        result = RandomSearch(
            logger,
            evaluator.n_params,
            make_config(n_evaluations=n_evaluations),
            np.random.default_rng(77),
        ).run()
        _, best_so_far = logger.finalize(n_evaluations)

        self.assertEqual(result.n_evaluations, n_evaluations)
        self.assertEqual(float(best_so_far[-1]), result.best_fitness)
        self.assertGreaterEqual(result.best_fitness, 0.0)

        best_preset = space.decode(result.best_genome)
        # Operators 3..6 (indices 2..5) are inactive and must stay silent.
        self.assertTrue(
            np.all(np.asarray(best_preset.op_output_level)[2:] == 0.0)
        )
        self.assertEqual(int(best_preset.algorithm), 0)
        self.assertEqual(float(best_preset.feedback), 0.0)

        base_after = np.asarray(base.to_array(), dtype=float)
        np.testing.assert_array_equal(base_after, base_before)


if __name__ == "__main__":
    unittest.main()
