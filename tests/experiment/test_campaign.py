"""Tests for campaign execution and verified resume."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from lib.experiment.campaign import execute_campaign
from lib.experiment.spec import (
    CampaignSpec,
    RawRunResult,
    RunSpec,
    TargetRef,
)
from lib.experiment.store import write_run
from lib.search.ga import GAConfig


class FakeSuite:
    digest = "suite-digest"

    def active_ops(self, test_idx):
        return (0, 1)

    def resolve(self, ref):
        return ref


def make_spec():
    config = GAConfig(n_evaluations=8, pop_size=4, n_offsprings=4)
    runs = tuple(
        RunSpec(
            run_id=f"run_{target_idx}",
            config_id="ga",
            search_config=config,
            target=TargetRef(2, target_idx),
            seed_entropy=(201, 1, 2, target_idx, 0),
        )
        for target_idx in (0, 1)
    )
    return CampaignSpec(
        campaign_id="test_campaign",
        runs=runs,
        target_suite_dir="unused",
        target_manifest_digest=FakeSuite.digest,
        device="cpu",
    )


def fake_job(spec, suite_dir, output_dir, device):
    fitness = np.linspace(2.0, 1.0, 8)
    result = RawRunResult(
        spec=spec,
        silence_loss=3.0,
        best_fitness=1.0,
        best_genome=np.zeros(24),
        fitness=fitness,
        best_so_far=np.minimum.accumulate(fitness),
    )
    _, digest = write_run(Path(output_dir) / "runs", result)
    return spec.run_id, digest


class CampaignTests(unittest.TestCase):
    def test_execute_and_resume_without_rerunning(self):
        spec = make_spec()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "campaign"
            with patch(
                "lib.experiment.campaign.TargetSuite.load",
                return_value=FakeSuite(),
            ), patch(
                "lib.experiment.campaign._run_job", side_effect=fake_job
            ):
                result = execute_campaign(spec, output, workers=1)
            self.assertEqual(len(result.run_directories), 2)

            with patch(
                "lib.experiment.campaign.TargetSuite.load",
                return_value=FakeSuite(),
            ), patch(
                "lib.experiment.campaign._run_job",
                side_effect=AssertionError("completed runs must not rerun"),
            ):
                resumed = execute_campaign(
                    spec, output, workers=1, resume=True
                )
            self.assertEqual(resumed.run_directories, result.run_directories)

    def test_resume_rejects_corrupt_artifact(self):
        spec = make_spec()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "campaign"
            with patch(
                "lib.experiment.campaign.TargetSuite.load",
                return_value=FakeSuite(),
            ), patch(
                "lib.experiment.campaign._run_job", side_effect=fake_job
            ):
                execute_campaign(spec, output, workers=1)
            trace = output / "runs" / "run_0" / "trace.npz"
            with trace.open("ab") as handle:
                handle.write(b"damage")
            with patch(
                "lib.experiment.campaign.TargetSuite.load",
                return_value=FakeSuite(),
            ):
                with self.assertRaises(ValueError):
                    execute_campaign(spec, output, workers=1, resume=True)


if __name__ == "__main__":
    unittest.main()
