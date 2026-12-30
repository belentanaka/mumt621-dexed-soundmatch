"""Unit tests for experiment specifications."""

import unittest

from lib.experiment.spec import (
    CampaignSpec,
    RunSpec,
    TargetRef,
    search_config_from_dict,
    search_config_to_dict,
)
from lib.search.cma import CMAConfig
from lib.search.ga import GAConfig
from lib.search.random import RandomSearchConfig


class ExperimentSpecTests(unittest.TestCase):
    def test_search_config_roundtrip(self):
        for config in (
            GAConfig(n_evaluations=8, pop_size=4, n_offsprings=4),
            CMAConfig(n_evaluations=8, sigma0=0.2, restart_policy="ipop"),
            RandomSearchConfig(n_evaluations=8),
        ):
            self.assertEqual(
                search_config_from_dict(search_config_to_dict(config)),
                config,
            )
        with self.assertRaises(ValueError):
            search_config_from_dict({"method": "other"})

    def test_run_spec_roundtrip_preserves_entropy(self):
        spec = RunSpec(
            run_id="screen__cfg__test02__target00__rep0",
            config_id="cfg",
            search_config=GAConfig(
                n_evaluations=8, pop_size=4, n_offsprings=4
            ),
            target=TargetRef(2, 0),
            seed_entropy=(201, 1, 2, 0, 0),
        )
        self.assertEqual(RunSpec.from_dict(spec.to_dict()), spec)
        self.assertEqual(spec.method, "ga")
        with self.assertRaises(ValueError):
            RunSpec(
                run_id="bad/id",
                config_id="cfg",
                search_config=spec.search_config,
                target=spec.target,
                seed_entropy=(1,),
            )
        with self.assertRaises(ValueError):
            RunSpec(
                run_id="ok",
                config_id="cfg",
                search_config=spec.search_config,
                target=spec.target,
                seed_entropy=(),
            )

    def test_campaign_rejects_duplicate_run_ids(self):
        spec = RunSpec(
            run_id="same",
            config_id="cfg",
            search_config=CMAConfig(n_evaluations=8),
            target=TargetRef(2, 0),
            seed_entropy=(201, 2, 2, 0, 0),
        )
        with self.assertRaises(ValueError):
            CampaignSpec(
                campaign_id="campaign",
                runs=(spec, spec),
                target_suite_dir="targets",
                target_manifest_digest="abc",
                device="cpu",
            )


if __name__ == "__main__":
    unittest.main()
