"""Execute a campaign of independent experiment runs."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import multiprocessing
from pathlib import Path
import traceback

from lib.experiment.execute import execute_run
from lib.experiment.spec import CampaignSpec, RunSpec
from lib.experiment.store import (
    CAMPAIGN_SCHEMA_VERSION,
    load_campaign_spec,
    verify_run,
    write_campaign_manifest,
    write_campaign_spec,
    write_run,
)
from lib.experiment.targets import TargetSuite


class CampaignExecutionError(RuntimeError):
    """Raised when one or more campaign cells fail."""

    def __init__(self, failures: dict[str, str]) -> None:
        self.failures = dict(failures)
        super().__init__(
            f"{len(self.failures)} campaign run(s) failed: "
            + ", ".join(sorted(self.failures))
        )


@dataclass(frozen=True)
class CampaignResult:
    spec: CampaignSpec
    output_dir: Path
    run_directories: tuple[Path, ...]

    def run_directory(self, run_id: str) -> Path:
        for path in self.run_directories:
            if path.name == run_id:
                return path
        raise KeyError(run_id)


def _worker_init() -> None:
    import torch

    torch.set_num_threads(1)


def _run_job(
    spec: RunSpec,
    suite_dir: str,
    output_dir: str,
    device: str,
) -> tuple[str, str]:
    suite = TargetSuite.load(suite_dir)
    target = suite.resolve(spec.target)
    result = execute_run(spec, target, device=device)
    _, digest = write_run(Path(output_dir) / "runs", result)
    return spec.run_id, digest


def _validate_target_suite(spec: CampaignSpec, suite: TargetSuite) -> None:
    if suite.digest != spec.target_manifest_digest:
        raise ValueError(
            "target suite digest does not match the campaign specification"
        )
    for run in spec.runs:
        suite.active_ops(run.target.test_idx)
        suite.resolve(run.target)


def execute_campaign(
    spec: CampaignSpec,
    output_dir: str | Path,
    *,
    workers: int,
    resume: bool = False,
) -> CampaignResult:
    """Execute missing runs, verify completed ones, and write a manifest."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    output_path = Path(output_dir)
    if output_path.exists():
        if not resume:
            raise FileExistsError(
                f"output directory already exists; use resume: {output_path}"
            )
        if not output_path.is_dir():
            raise ValueError(f"output path is not a directory: {output_path}")
        if not (output_path / "campaign_spec.json").is_file():
            raise ValueError(
                f"cannot resume a directory without campaign_spec.json: {output_path}"
            )
    output_path.mkdir(parents=True, exist_ok=True)

    write_campaign_spec(output_path, spec)
    stored_spec = load_campaign_spec(output_path)
    if stored_spec.digest != spec.digest:
        raise ValueError("campaign specification does not match stored specification")

    suite = TargetSuite.load(spec.target_suite_dir)
    _validate_target_suite(spec, suite)
    runs_root = output_path / "runs"
    runs_root.mkdir(exist_ok=True)

    completed: dict[str, str] = {}
    pending: list[RunSpec] = []
    expected_ids = {run.run_id for run in spec.runs}
    for entry in runs_root.iterdir():
        if entry.name.startswith("."):
            continue
        if entry.name not in expected_ids:
            raise ValueError(f"unexpected run directory in campaign: {entry}")
        if not entry.is_dir():
            raise ValueError(f"unexpected file in runs directory: {entry}")

    for run in spec.runs:
        run_dir = runs_root / run.run_id
        if run_dir.exists():
            _, digest = verify_run(run_dir, run)
            completed[run.run_id] = digest
        else:
            pending.append(run)

    failures: dict[str, str] = {}

    def record_failure(run_id: str, exc: BaseException) -> None:
        failures[run_id] = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        )

    if workers == 1:
        for run in pending:
            try:
                _, digest = _run_job(
                    run,
                    str(spec.target_suite_dir),
                    str(output_path),
                    spec.device,
                )
                completed[run.run_id] = digest
            except BaseException as exc:  # noqa: BLE001
                record_failure(run.run_id, exc)
    elif pending:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=_worker_init,
        ) as executor:
            future_to_run = {
                executor.submit(
                    _run_job,
                    run,
                    str(spec.target_suite_dir),
                    str(output_path),
                    spec.device,
                ): run
                for run in pending
            }
            for future in as_completed(future_to_run):
                run = future_to_run[future]
                try:
                    _, digest = future.result()
                    completed[run.run_id] = digest
                except BaseException as exc:  # noqa: BLE001
                    record_failure(run.run_id, exc)

    manifest = {
        "schema_version": CAMPAIGN_SCHEMA_VERSION,
        "campaign_id": spec.campaign_id,
        "campaign_spec_digest": spec.digest,
        "target_manifest_digest": spec.target_manifest_digest,
        "device": spec.device,
        "workers": workers,
        "complete": not failures and len(completed) == len(spec.runs),
        "runs": [
            {
                "run_id": run.run_id,
                "artifact_digest": completed.get(run.run_id),
                "status": "complete" if run.run_id in completed else "failed",
            }
            for run in spec.runs
        ],
        "failures": failures,
    }
    write_campaign_manifest(output_path, manifest)
    if not manifest["complete"]:
        raise CampaignExecutionError(failures)

    return CampaignResult(
        spec=spec,
        output_dir=output_path,
        run_directories=tuple(runs_root / run.run_id for run in spec.runs),
    )


def load_campaign_result(output_dir: str | Path) -> CampaignResult:
    output_path = Path(output_dir)
    spec = load_campaign_spec(output_path)
    result = CampaignResult(
        spec=spec,
        output_dir=output_path,
        run_directories=tuple(
            output_path / "runs" / run.run_id for run in spec.runs
        ),
    )
    for run, path in zip(spec.runs, result.run_directories):
        verify_run(path, run)
    return result
