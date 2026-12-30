"""Generate uniform-range target presets for tests 2 and 4.

Pilot runs use non-main seeds and fresh output directories. Existing target
suites and results are never overwritten.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.targets.config import (
    RESERVED_CALIBRATION_AND_V1_MAIN_SEEDS,
    RESERVED_PILOT_SEEDS,
    TargetGenConfig,
)
from lib.targets.generation import TargetGenerationError, generate_target_suite


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate uniform-range target presets for the two- and "
            "four-operator Dexed tests."
        )
    )
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        help="Non-negative master seed; the target set is reproducible from it.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Fresh output directory (must not already exist).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Optional JSON config file; defaults to TargetGenConfig defaults."
        ),
    )
    parser.add_argument(
        "--no-mrstft",
        action="store_true",
        help="Skip optional MRSTFT reference diagnostics for faster pilot runs.",
    )
    return parser.parse_args(argv)


def load_config(config_path: Path | None) -> TargetGenConfig:
    if config_path is None:
        return TargetGenConfig()
    with config_path.open("r", encoding="utf-8") as handle:
        return TargetGenConfig.from_dict(json.load(handle))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_config(args.config)
        manifest = generate_target_suite(
            master_seed=args.seed,
            config=config,
            out_dir=args.out_dir,
            include_mrstft_diagnostics=not args.no_mrstft,
        )
    except (
        ValueError,
        FileExistsError,
        json.JSONDecodeError,
        TargetGenerationError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote target suite to {args.out_dir}")
    print(
        f"Config version: {config.config_version}; seed: {args.seed}; "
        f"targets/test: {config.n_per_test}"
    )
    print(
        "Protected calibration/v1-main seeds: "
        f"{RESERVED_CALIBRATION_AND_V1_MAIN_SEEDS}; "
        f"reserved pilot seeds: {RESERVED_PILOT_SEEDS}"
    )
    for test in manifest["tests"]:
        print(
            f"  {test['label']}: active proposal ops "
            f"{test['active_ops_proposal']} (zero-based "
            f"{test['active_ops_zero_based']}), "
            f"{test['n_candidates_evaluated']} candidates evaluated, "
            f"{test['n_selected']} selected"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
