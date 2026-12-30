"""Freeze the main-study protocol after calibration has selected configs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.main_study.protocol import (
    MAIN_PROTOCOL_PATH,
    build_main_protocol,
    write_protocol,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create an immutable main-study protocol from calibration."
    )
    parser.add_argument("--calibration-confirm", type=Path, required=True)
    parser.add_argument("--target-suite", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--protocol", type=Path, default=MAIN_PROTOCOL_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        protocol = build_main_protocol(
            args.calibration_confirm,
            args.target_suite,
            args.output_dir,
            device=args.device,
        )
        write_protocol(args.protocol, protocol)
    except (ValueError, FileNotFoundError, FileExistsError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote frozen protocol to {args.protocol}")
    print(f"Protocol digest: {protocol.digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
