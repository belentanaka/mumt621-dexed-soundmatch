"""Build the fixed 240-run main-study campaign from a frozen protocol."""

from __future__ import annotations

from lib.experiment.spec import CampaignSpec, RunSpec, TargetRef
from lib.experiment.targets import TargetSuite
from lib.main_study.protocol import (
    MAIN_METHODS,
    MAIN_REP_INDICES,
    MAIN_TARGET_INDICES,
    MAIN_TEST_NUMBERS,
    MainProtocol,
)

CMA_METHOD_TAG = 2


def _seed_entropy(
    protocol: MainProtocol,
    method: str,
    test_idx: int,
    target_idx: int,
    rep_idx: int,
) -> tuple[int, ...]:
    if method == "cma":
        return (
            protocol.run_seed,
            CMA_METHOD_TAG,
            test_idx,
            target_idx,
            rep_idx,
        )
    return (protocol.run_seed, test_idx, target_idx, rep_idx)


def build_main_campaign(protocol: MainProtocol) -> CampaignSpec:
    suite = TargetSuite.load(protocol.target_suite_dir)
    if suite.digest != protocol.target_suite_digest:
        raise ValueError("target suite digest does not match the main protocol")
    if suite.test_numbers != MAIN_TEST_NUMBERS:
        raise ValueError("main target suite tests do not match the protocol")
    for test_idx in MAIN_TEST_NUMBERS:
        if suite.target_count(test_idx) < len(MAIN_TARGET_INDICES):
            raise ValueError("main target suite has fewer than eight targets per test")

    configs = {
        "ga": protocol.ga_config,
        "random": protocol.random_config,
        "cma": protocol.cma_config,
    }
    runs: list[RunSpec] = []
    for method in MAIN_METHODS:
        config = configs[method]
        for test_idx in MAIN_TEST_NUMBERS:
            for target_idx in MAIN_TARGET_INDICES:
                for rep_idx in MAIN_REP_INDICES:
                    run_id = (
                        f"main__{method}__test{test_idx:02d}"
                        f"__target{target_idx:02d}__rep{rep_idx}"
                    )
                    runs.append(
                        RunSpec(
                            run_id=run_id,
                            config_id=method,
                            search_config=config,
                            target=TargetRef(test_idx, target_idx),
                            seed_entropy=_seed_entropy(
                                protocol,
                                method,
                                test_idx,
                                target_idx,
                                rep_idx,
                            ),
                        )
                    )

    return CampaignSpec(
        campaign_id="main_uniform_study",
        runs=tuple(runs),
        target_suite_dir=protocol.target_suite_dir,
        target_manifest_digest=protocol.target_suite_digest,
        device=protocol.device,
        provenance=(
            ("protocol_digest", protocol.digest),
            ("target_seed", str(protocol.target_seed)),
            ("run_seed", str(protocol.run_seed)),
            (
                "confirmation_report_digest",
                protocol.calibration.confirmation_report_digest,
            ),
        ),
    )
