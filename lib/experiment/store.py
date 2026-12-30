"""Atomic storage and verification for experiment run artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np

from lib.experiment.spec import (
    CampaignSpec,
    RawRunResult,
    RunSpec,
    canonical_json_bytes,
)

RUN_SCHEMA_VERSION = 1
CAMPAIGN_SCHEMA_VERSION = 1


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, sort_keys=True).encode("utf-8")
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def artifact_digest(run_dir: Path) -> str:
    hasher = hashlib.sha256()
    for name in ("summary.json", "trace.npz"):
        hasher.update(name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update((run_dir / name).read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def write_run(output_root: Path, result: RawRunResult) -> tuple[Path, str]:
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / result.spec.run_id
    if destination.exists():
        raise FileExistsError(f"run directory already exists: {destination}")

    temp_dir = Path(
        tempfile.mkdtemp(prefix=f".{result.spec.run_id}.tmp-", dir=output_root)
    )
    try:
        summary = {
            "schema_version": RUN_SCHEMA_VERSION,
            "run_id": result.spec.run_id,
            "spec": result.spec.to_dict(),
            "n_evaluations": int(result.fitness.size),
            "silence_loss": float(result.silence_loss),
            "best_fitness": float(result.best_fitness),
        }
        (temp_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        with (temp_dir / "trace.npz").open("wb") as handle:
            np.savez_compressed(
                handle,
                fitness=result.fitness,
                best_so_far=result.best_so_far,
                best_genome=result.best_genome,
            )
        digest = artifact_digest(temp_dir)
        (temp_dir / "sha256").write_text(digest + "\n", encoding="ascii")
        os.rename(temp_dir, destination)
        return destination, digest
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


def read_run(run_dir: Path) -> tuple[RawRunResult, str]:
    run_dir = Path(run_dir)
    digest_path = run_dir / "sha256"
    if not digest_path.is_file():
        raise ValueError(f"run artifact has no digest: {run_dir}")
    expected_digest = digest_path.read_text(encoding="ascii").strip()
    actual_digest = artifact_digest(run_dir)
    if actual_digest != expected_digest:
        raise ValueError(f"run artifact digest mismatch: {run_dir}")

    summary = _read_json(run_dir / "summary.json")
    if summary.get("schema_version") != RUN_SCHEMA_VERSION:
        raise ValueError(f"unsupported run schema in {run_dir}")
    spec = RunSpec.from_dict(summary["spec"])
    if spec.run_id != run_dir.name:
        raise ValueError(f"run directory name does not match run_id: {run_dir}")

    with np.load(run_dir / "trace.npz", allow_pickle=False) as arrays:
        fitness = np.asarray(arrays["fitness"], dtype=np.float64)
        best_so_far = np.asarray(arrays["best_so_far"], dtype=np.float64)
        best_genome = np.asarray(arrays["best_genome"], dtype=np.float64)

    result = RawRunResult(
        spec=spec,
        silence_loss=float(summary["silence_loss"]),
        best_fitness=float(summary["best_fitness"]),
        best_genome=best_genome,
        fitness=fitness,
        best_so_far=best_so_far,
    )
    if result.fitness.size != int(summary["n_evaluations"]):
        raise ValueError(f"evaluation count mismatch in {run_dir}")
    return result, actual_digest


def verify_run(run_dir: Path, expected_spec: RunSpec) -> tuple[RawRunResult, str]:
    result, digest = read_run(run_dir)
    if canonical_json_bytes(result.spec.to_dict()) != canonical_json_bytes(
        expected_spec.to_dict()
    ):
        raise ValueError(f"stored run specification mismatch: {run_dir}")
    return result, digest


def write_campaign_spec(output_dir: Path, spec: CampaignSpec) -> None:
    path = Path(output_dir) / "campaign_spec.json"
    if path.exists():
        stored = CampaignSpec.from_dict(_read_json(path))
        if stored.digest != spec.digest:
            raise ValueError(
                f"existing campaign specification mismatch in {output_dir}"
            )
        return
    _write_json_atomic(path, spec.to_dict())


def load_campaign_spec(output_dir: Path) -> CampaignSpec:
    path = Path(output_dir) / "campaign_spec.json"
    if not path.is_file():
        raise FileNotFoundError(f"campaign specification not found: {path}")
    return CampaignSpec.from_dict(_read_json(path))


def write_campaign_manifest(output_dir: Path, manifest: dict[str, Any]) -> None:
    _write_json_atomic(Path(output_dir) / "campaign.json", manifest)


def load_campaign_manifest(output_dir: Path) -> dict[str, Any]:
    path = Path(output_dir) / "campaign.json"
    if not path.is_file():
        raise FileNotFoundError(f"campaign manifest not found: {path}")
    manifest = _read_json(path)
    if manifest.get("schema_version") != CAMPAIGN_SCHEMA_VERSION:
        raise ValueError("unsupported campaign manifest schema")
    return manifest


__all__ = [
    "artifact_digest",
    "load_campaign_manifest",
    "load_campaign_spec",
    "read_run",
    "verify_run",
    "write_campaign_manifest",
    "write_campaign_spec",
    "write_run",
]
