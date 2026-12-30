"""Integration tests for executing one shared experiment run."""

import unittest
from unittest.mock import patch

import numpy as np

from lib.experiment.execute import execute_run
from lib.experiment.spec import RunSpec, TargetRef
from lib.search.cma import CMAConfig
from lib.search.ga import GAConfig
from lib.search.random import RandomSearchConfig


class FakeEvaluator:
    def __init__(self, active_ops, audio, loss_spec=None, device="cpu"):
        self.n_params = 2 * len(active_ops)
        self.silence_loss = 2.5

    def __call__(self, genome):
        return float(np.sum((np.asarray(genome) - 0.25) ** 2))


class ExecuteRunTests(unittest.TestCase):
    def make_run(self, config):
        return RunSpec(
            run_id="run",
            config_id="config",
            search_config=config,
            target=TargetRef(2, 0),
            seed_entropy=(201, 1, 2, 0, 0),
        )

    def run_with_fake(self, config):
        spec = self.make_run(config)
        target = type(
            "Target",
            (),
            {"ref": spec.target, "active_ops": (0, 1), "audio": np.zeros(8)},
        )()
        with patch("lib.experiment.execute.TargetEvaluator", FakeEvaluator):
            result = execute_run(spec, target, device="cpu")
        return result

    def test_ga_run_has_exact_budget_and_raw_trace(self):
        config = GAConfig(n_evaluations=8, pop_size=4, n_offsprings=4)
        first = self.run_with_fake(config)
        second = self.run_with_fake(config)
        self.assertEqual(first.fitness.size, 8)
        self.assertEqual(first.best_fitness, float(first.best_so_far[-1]))
        self.assertEqual(first.silence_loss, 2.5)
        np.testing.assert_array_equal(first.fitness, second.fitness)

    def test_cma_run_has_exact_budget(self):
        result = self.run_with_fake(CMAConfig(n_evaluations=8, sigma0=0.2))
        self.assertEqual(result.fitness.size, 8)
        self.assertEqual(result.best_fitness, float(result.best_so_far[-1]))

    def test_random_search_run_has_exact_budget(self):
        result = self.run_with_fake(RandomSearchConfig(n_evaluations=8))
        self.assertEqual(result.fitness.size, 8)
        self.assertEqual(result.best_fitness, float(result.best_so_far[-1]))

    def test_target_mismatch_is_rejected(self):
        spec = self.make_run(CMAConfig(n_evaluations=8))
        target = type(
            "Target",
            (),
            {"ref": TargetRef(4, 0), "active_ops": (0, 1), "audio": np.zeros(8)},
        )()
        with self.assertRaises(ValueError):
            execute_run(spec, target, device="cpu")


if __name__ == "__main__":
    unittest.main()
