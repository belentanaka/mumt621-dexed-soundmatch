"""Tests for atomic run storage and resume verification."""

import tempfile
from pathlib import Path
import unittest

import numpy as np

from lib.experiment.spec import RawRunResult, RunSpec, TargetRef
from lib.experiment.store import read_run, verify_run, write_run
from lib.search.ga import GAConfig


def make_result(run_id="run", seed=7.0):
    spec = RunSpec(
        run_id=run_id,
        config_id="ga",
        search_config=GAConfig(
            n_evaluations=8, pop_size=4, n_offsprings=4
        ),
        target=TargetRef(2, 0),
        seed_entropy=(201, 1, 2, 0, 0),
    )
    fitness = np.arange(1, 9, dtype=np.float64) + seed
    best = np.minimum.accumulate(fitness)
    return RawRunResult(
        spec=spec,
        silence_loss=3.0,
        best_fitness=float(best[-1]),
        best_genome=np.linspace(0.1, 0.9, 24),
        fitness=fitness,
        best_so_far=best,
    )


class StoreTests(unittest.TestCase):
    def test_roundtrip_and_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, digest = write_run(Path(tmp), make_result())
            loaded, checked = read_run(path)
            self.assertEqual(checked, digest)
            self.assertEqual(loaded.spec, make_result().spec)
            np.testing.assert_array_equal(loaded.fitness, make_result().fitness)
            verify_run(path, loaded.spec)
            with self.assertRaises(FileExistsError):
                write_run(Path(tmp), make_result())

    def test_corruption_and_spec_mismatch_are_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = write_run(Path(tmp), make_result())
            with (path / "trace.npz").open("ab") as handle:
                handle.write(b"corrupt")
            with self.assertRaises(ValueError):
                read_run(path)

        with tempfile.TemporaryDirectory() as tmp:
            result = make_result()
            path, _ = write_run(Path(tmp), result)
            other_spec = RunSpec(
                run_id=result.spec.run_id,
                config_id="other_config",
                search_config=result.spec.search_config,
                target=result.spec.target,
                seed_entropy=result.spec.seed_entropy,
            )
            with self.assertRaises(ValueError):
                verify_run(path, other_spec)


if __name__ == "__main__":
    unittest.main()
