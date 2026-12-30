"""Render listening audio for the stored best genomes of the main study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.main_study.audio import (
    DEFAULT_AUDITION_PEAK,
    DEFAULT_LOSS_ATOL,
    render_main_audio_artifacts,
)
from lib.main_study.protocol import MAIN_PROTOCOL_PATH, load_protocol


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render WAV/NPY audio for each main-study run's stored best genome."
        )
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=None,
        help="Completed main results directory (defaults to protocol output_dir).",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=MAIN_PROTOCOL_PATH,
        help="Frozen main-study protocol JSON.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Fresh output directory for rendered audio artifacts.",
    )
    parser.add_argument(
        "--audition-peak",
        type=float,
        default=DEFAULT_AUDITION_PEAK,
        help="Peak for normalized audition copies; use 0 to disable them.",
    )
    parser.add_argument(
        "--no-verify-loss",
        action="store_true",
        help="Skip checking re-rendered MRSTFT loss against stored best_fitness.",
    )
    parser.add_argument(
        "--loss-atol",
        type=float,
        default=DEFAULT_LOSS_ATOL,
        help="Absolute tolerance for the re-rendered loss check.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        protocol = load_protocol(args.protocol)
        results_dir = (
            Path(protocol.output_dir) if args.results is None else args.results
        )
        audition_peak = (
            None if args.audition_peak == 0 else args.audition_peak
        )
        manifest = render_main_audio_artifacts(
            results_dir,
            args.out_dir,
            protocol,
            audition_peak=audition_peak,
            verify_loss=not args.no_verify_loss,
            loss_atol=args.loss_atol,
        )
    except (
        ValueError,
        TypeError,
        FileNotFoundError,
        FileExistsError,
        KeyError,
        RuntimeError,
        json.JSONDecodeError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Wrote {manifest['n_runs']} run renders and "
        f"{manifest['n_targets']} target references to {args.out_dir}"
    )
    if manifest["loss_check"]["enabled"]:
        print(
            "Re-rendered MRSTFT loss max abs diff: "
            f"{manifest['loss_check']['max_abs_diff']:.3g}"
        )
    if manifest["audition_peak"] is not None:
        print(
            f"Audition copies normalized to peak {manifest['audition_peak']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
