"""Build the static audio demo site for the completed main study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.main_study.demo import build_demo_site
from lib.main_study.protocol import MAIN_PROTOCOL_PATH, load_protocol


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the static GitHub Pages audio demo from the completed "
            "main-study results."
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
        help="Fresh output directory for the generated static site.",
    )
    parser.add_argument(
        "--audition-peak",
        type=float,
        default=0.8,
        help="Peak for listening/visualization normalization (default: 0.8).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        protocol = load_protocol(args.protocol)
        results_dir = (
            Path(protocol.output_dir) if args.results is None else args.results
        )
        manifest = build_demo_site(
            results_dir,
            args.out_dir,
            protocol,
            audition_peak=args.audition_peak,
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
        f"Wrote demo site with {manifest['n_targets']} targets and "
        f"{manifest['n_runs']} campaign runs to {args.out_dir}"
    )
    for test, summary in manifest["summary"].items():
        parts = ", ".join(
            f"{method}={value:.3f}" for method, value in summary.items()
        )
        print(f"  test {test}: mean MRSTFT {parts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
