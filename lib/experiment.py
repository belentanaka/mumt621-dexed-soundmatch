"""Main-study experiment runner: 4 operator tests x 8 targets x 5 seeds x 2 methods.

Fitness and every reported score are raw MRSTFT distance computed by
``TargetEvaluator`` with the frozen ``MRSTFTLossSpec``. Every candidate is
evaluated and logged once (no caching or duplicate filtering). GA and random
search on the same ``(test_idx, target_idx, rep_idx)`` cell share
``SeedSequence([run_master_seed, test_idx, target_idx, rep_idx])`` common
random numbers, so random search's first ``mu`` draws equal the GA's initial
population.

Execution logic lives here; statistical reporting lives in
``lib.experiment_analysis`` so analysis tweaks never invalidate run manifests.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import time
from typing import Any
import wave

import numpy as np
from dexed import Preset
import torch

from lib.base_preset import base_preset_hash, make_base_preset
from lib.evaluator import (
    BestSoFarLogger,
    MRSTFTLossSpec,
    TargetEvaluator,
    build_mrstft_loss,
    validate_trace_arrays,
)
from lib.ga_calibration import (
    file_sha256,
    package_versions,
    rng_for_entropy,
    target_audio_filename,
    write_json_atomic,
    write_npz_atomic,
)
from lib.ga_search import GAConfig, GASearch
from lib.param_space import ParamSpace
from lib.random_search import RandomSearch, RandomSearchConfig
from lib.synth import Synth
from lib.target_gen import load_target_manifest
from lib.target_quality import (
    ALL_OPERATORS,
    RenderSpec,
    validate_active_set,
)

# ---------------------------------------------------------------------------
# Main-study design constants
# ---------------------------------------------------------------------------

N_TESTS = 4
TARGETS_PER_TEST = 8
REP_INDICES = (0, 1, 2, 3, 4)
METHODS = ("ga", "random")
CANONICAL_ACTIVE_OPS = ((0,), (0, 1), (0, 1, 2), (0, 1, 2, 3))
N_RUNS_EXPECTED = (
    N_TESTS * TARGETS_PER_TEST * len(REP_INDICES) * len(METHODS)
)

RESERVED_NON_MAIN_TARGET_SEEDS = (
    300,
    666,
    700,
    999,
    20270311,
    20270312,
    20270313,
    20270314,
    20270315,
    20270316,
)
MAIN_TARGET_SEED = 20270401
RUN_MASTER_SEED = 20270402
DEFAULT_TARGET_SUITE = f"results/targets_main_seed{MAIN_TARGET_SEED}"
DEFAULT_REFERENCE_SUITE_RELPATHS = (
    "results/targets_pilot_seed300",
    "results/targets_pilot_seed666",
    "results/targets_pilot_seed700",
    "results/targets_pilot_seed999",
    "results/targets_pilot_v2_seed20270311",
    "results/targets_pilot_v2b_seed20270313",
    "results/targets_pilot_v1min_seed20270314",
    "results/targets_pilot_v1min_seed20270315",
    "results/targets_pilot_v1min_seed20270316",
)
CALIBRATION_REPORT_RELPATH = (
    "results/ga_calibration_short_v2_20261228/calibration_report.json"
)
DEFAULT_CURVE_BUDGETS = (100, 500, 1000, 2000, 5000, 10000, 15000, 20100)

EXECUTION_CODE_PATHS = (
    "lib/experiment.py",
    "lib/ga_search.py",
    "lib/random_search.py",
    "lib/evaluator.py",
    "lib/param_space.py",
    "lib/base_preset.py",
    "lib/synth.py",
)

# Tiny, smoke-only configuration. Main `run` never accepts a budget override.
SMOKE_GA_CONFIG = GAConfig(mu=4, lam=4, n_gen=2)  # 4 + 2*4 = 12 evaluations

JOB_SPEC_FIELDS = (
    "run_id",
    "kind",
    "test_idx",
    "target_idx",
    "rep_idx",
    "active_ops",
    "n_genes",
    "seed_entropy",
    "budget",
    "ga_config",
    "rs_config",
    "device",
    "loss_spec",
    "render_spec",
    "base_preset_sha256",
    "audio_sha256",
    "suite_name",
)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json_sha256(payload: Any) -> str:
    data = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def git_info(repo_root: Path | str) -> tuple[str, bool | None]:
    """Return ``(HEAD commit, dirty)``; dirty is None if git is unavailable."""
    root = str(repo_root)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
        ).decode("utf-8").strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=root,
            stderr=subprocess.DEVNULL,
        ).decode("utf-8")
        return commit or "unknown", bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None


def execution_code_sha256(repo_root: Path | str) -> dict[str, str]:
    root = Path(repo_root)
    return {
        relative: (
            file_sha256(root / relative) if (root / relative).is_file() else "missing"
        )
        for relative in EXECUTION_CODE_PATHS
    }


# ---------------------------------------------------------------------------
# Target suite validation and isolation
# ---------------------------------------------------------------------------


def _generator_config_sha256(manifest: Mapping[str, Any]) -> str:
    return canonical_json_sha256(manifest["generator_config"])


def _audio_sha256_map(
    suite_info: "TargetSuiteInfo",
) -> dict[str, str]:
    result: dict[str, str] = {}
    for (test_idx, target_idx), digest in sorted(suite_info.audio_sha256.items()):
        result[
            f"test{test_idx + 1:02d}_target{target_idx:02d}"
        ] = digest
    return result


class TargetSuiteInfo:
    """Validated main target suite loaded from disk."""

    def __init__(
        self,
        suite_dir: Path,
        manifest: dict[str, Any],
        active_ops_by_test: dict[int, tuple[int, ...]],
        n_params_by_test: dict[int, int],
        audio_paths: dict[tuple[int, int], Path],
        audio_sha256: dict[tuple[int, int], str],
    ) -> None:
        self.suite_dir = suite_dir
        self.manifest = manifest
        self.active_ops_by_test = active_ops_by_test
        self.n_params_by_test = n_params_by_test
        self.audio_paths = audio_paths
        self.audio_sha256 = audio_sha256
        self.manifest_sha256 = file_sha256(suite_dir / "manifest.json")

    @property
    def target_master_seed(self) -> int:
        return int(self.manifest["master_seed"])

    @property
    def generator_config_version(self) -> str:
        return str(self.manifest["generator_config"]["config_version"])

    @property
    def generator_config_sha256(self) -> str:
        return _generator_config_sha256(self.manifest)

    def target_record(self, test_idx: int, target_idx: int) -> dict[str, Any]:
        return self.manifest["tests"][test_idx]["targets"][target_idx]

    def target_genome(self, test_idx: int, target_idx: int) -> list[float]:
        return [float(v) for v in self.target_record(test_idx, target_idx)["genome"]]

    def target_native_key(self, test_idx: int, target_idx: int) -> list[int]:
        return [
            int(v) for v in self.target_record(test_idx, target_idx)["native_key"]
        ]

    def target_silence_loss(self, test_idx: int, target_idx: int) -> float:
        record = self.target_record(test_idx, target_idx)
        if "mr_stft_silence_to_target" not in record:
            raise ValueError(
                "target manifest is missing mr_stft_silence_to_target for "
                f"test {test_idx + 1} target {target_idx}"
            )
        return float(record["mr_stft_silence_to_target"])


def load_main_target_suite(
    suite_dir: str | os.PathLike[str],
    *,
    require_main_seed: bool = True,
) -> TargetSuiteInfo:
    """Load and validate a main target suite against the fixed design."""
    path = Path(suite_dir).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"target suite directory not found: {path}")
    manifest = load_target_manifest(path, check_compatibility=True)

    config_version = manifest.get("generator_config", {}).get("config_version")
    if not isinstance(config_version, str) or not config_version.startswith("main-"):
        raise ValueError(
            "main target suite must use a frozen main-* generator config, got "
            f"{config_version!r}"
        )

    seed = manifest.get("master_seed")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"target suite master_seed must be an integer, got {seed!r}")
    seed = int(seed)
    if seed < 0:
        raise ValueError(f"target suite master_seed must be non-negative, got {seed}")
    if require_main_seed and seed in RESERVED_NON_MAIN_TARGET_SEEDS:
        raise ValueError(
            f"target suite seed {seed} is reserved for pilot/calibration "
            f"({RESERVED_NON_MAIN_TARGET_SEEDS}); choose a fresh main seed"
        )

    order = manifest.get("unlocking_order_zero_based")
    if [int(v) for v in (order or [])] != [0, 1, 2, 3]:
        raise ValueError(
            "target suite unlocking order must be [0, 1, 2, 3], got "
            f"{order!r}"
        )

    tests = manifest.get("tests")
    if not isinstance(tests, list) or len(tests) != N_TESTS:
        raise ValueError(
            f"target suite must contain exactly {N_TESTS} tests, got "
            f"{len(tests) if isinstance(tests, list) else type(tests).__name__}"
        )

    active_ops_by_test: dict[int, tuple[int, ...]] = {}
    n_params_by_test: dict[int, int] = {}
    audio_paths: dict[tuple[int, int], Path] = {}
    audio_sha256: dict[tuple[int, int], str] = {}

    for test_idx, test_record in enumerate(tests):
        if int(test_record.get("test_number", -1)) != test_idx + 1:
            raise ValueError("target suite test numbers must be 1..4 in order")
        active = tuple(
            int(op) for op in test_record.get("active_ops_zero_based", [])
        )
        if active != CANONICAL_ACTIVE_OPS[test_idx]:
            raise ValueError(
                f"test {test_idx + 1}: expected active ops "
                f"{CANONICAL_ACTIVE_OPS[test_idx]}, got {active}"
            )
        validate_active_set(active)
        n_params = int(test_record.get("n_params", -1))
        if n_params != 12 * len(active):
            raise ValueError(
                f"test {test_idx + 1}: expected {12 * len(active)} params, "
                f"got {n_params}"
            )
        targets = test_record.get("targets")
        if not isinstance(targets, list) or len(targets) != TARGETS_PER_TEST:
            raise ValueError(
                f"test {test_idx + 1}: expected {TARGETS_PER_TEST} targets, got "
                f"{len(targets) if isinstance(targets, list) else type(targets).__name__}"
            )
        for target_idx, target_record in enumerate(targets):
            if int(target_record.get("target_index", -1)) != target_idx:
                raise ValueError(
                    f"test {test_idx + 1}: target indices must be 0..7 in order"
                )
            genome = target_record.get("genome")
            if not isinstance(genome, list) or len(genome) != n_params:
                raise ValueError(
                    f"test {test_idx + 1} target {target_idx}: genome must have "
                    f"length {n_params}"
                )
            native_key = target_record.get("native_key")
            if not isinstance(native_key, list) or len(native_key) != n_params:
                raise ValueError(
                    f"test {test_idx + 1} target {target_idx}: native_key must "
                    f"have length {n_params}"
                )
            silence_loss = target_record.get("mr_stft_silence_to_target")
            if (
                isinstance(silence_loss, bool)
                or not isinstance(silence_loss, (int, float, np.floating))
                or not math.isfinite(float(silence_loss))
                or float(silence_loss) <= 0.0
            ):
                raise ValueError(
                    f"test {test_idx + 1} target {target_idx}: missing or invalid "
                    "mr_stft_silence_to_target diagnostic"
                )
            audio_path = (
                path / "audio" / target_audio_filename(test_idx, target_idx)
            )
            if not audio_path.is_file():
                raise FileNotFoundError(
                    f"target audio file not found: {audio_path}"
                )
            audio_paths[(test_idx, target_idx)] = audio_path
            audio_sha256[(test_idx, target_idx)] = file_sha256(audio_path)

        active_ops_by_test[test_idx] = active
        n_params_by_test[test_idx] = n_params

    return TargetSuiteInfo(
        suite_dir=path,
        manifest=manifest,
        active_ops_by_test=active_ops_by_test,
        n_params_by_test=n_params_by_test,
        audio_paths=audio_paths,
        audio_sha256=audio_sha256,
    )


def target_suite_record(suite_info: TargetSuiteInfo) -> dict[str, Any]:
    return {
        "path": str(suite_info.suite_dir),
        "master_seed": suite_info.target_master_seed,
        "config_version": suite_info.generator_config_version,
        "manifest_sha256": suite_info.manifest_sha256,
        "generator_config_sha256": suite_info.generator_config_sha256,
        "base_preset_sha256": str(suite_info.manifest["base_preset_sha256"]),
        "render_spec": dict(suite_info.manifest["render_spec"]),
        "audio_sha256": _audio_sha256_map(suite_info),
    }


def verify_target_suite_record(
    suite_info: TargetSuiteInfo,
    record: Mapping[str, Any],
) -> None:
    expected = target_suite_record(suite_info)
    if dict(record) != expected:
        for key in sorted(set(expected) | set(record)):
            if record.get(key) != expected.get(key):
                raise ValueError(
                    f"target suite record mismatch for {key!r}: "
                    f"manifest={record.get(key)!r}, current={expected.get(key)!r}"
                )
        raise ValueError("target suite record does not match current suite")


def _suite_keys_and_audio(
    suite_dir: Path,
) -> tuple[set[tuple[int, tuple[int, ...]]], set[str], dict[str, Any]]:
    manifest = load_target_manifest(suite_dir, check_compatibility=False)
    keys: set[tuple[int, tuple[int, ...]]] = set()
    audio_hashes: set[str] = set()
    for test_idx, test_record in enumerate(manifest.get("tests", [])):
        for target_record in test_record.get("targets", []):
            keys.add(
                (
                    int(test_idx),
                    tuple(int(v) for v in target_record.get("native_key", [])),
                )
            )
            target_idx = int(target_record.get("target_index", -1))
            if target_idx >= 0:
                audio_path = (
                    suite_dir
                    / "audio"
                    / target_audio_filename(test_idx, target_idx)
                )
                if audio_path.is_file():
                    audio_hashes.add(file_sha256(audio_path))
    return keys, audio_hashes, manifest


def check_target_suite_disjointness(
    suite_info: TargetSuiteInfo,
    reference_suite_dirs: Sequence[str | os.PathLike[str]],
) -> dict[str, Any]:
    """Ensure main targets share no native preset/audio with reference suites."""
    suite_keys, suite_audio, _ = _suite_keys_and_audio(suite_info.suite_dir)
    checked: list[str] = []
    for raw in reference_suite_dirs:
        ref_dir = Path(raw).resolve()
        if ref_dir == suite_info.suite_dir:
            raise ValueError(
                f"target suite {suite_info.suite_dir} cannot be its own reference"
            )
        if not ref_dir.is_dir():
            raise FileNotFoundError(f"reference target suite not found: {ref_dir}")
        ref_keys, ref_audio, ref_manifest = _suite_keys_and_audio(ref_dir)
        key_overlap = suite_keys & ref_keys
        audio_overlap = suite_audio & ref_audio
        if key_overlap:
            raise ValueError(
                f"main target suite shares {len(key_overlap)} target preset(s) "
                f"with reference suite {ref_dir} (seed {ref_manifest.get('master_seed')})"
            )
        if audio_overlap:
            raise ValueError(
                f"main target suite shares {len(audio_overlap)} target audio "
                f"file(s) with reference suite {ref_dir} "
                f"(seed {ref_manifest.get('master_seed')})"
            )
        checked.append(str(ref_dir))
    return {
        "passed": True,
        "checked_reference_suites": checked,
        "n_main_target_keys": int(len(suite_keys)),
        "n_main_audio_hashes": int(len(suite_audio)),
    }


def verify_frozen_ga_config(
    report_path: str | os.PathLike[str],
    ga_config: GAConfig | None = None,
) -> dict[str, Any]:
    """Verify GAConfig defaults still match the frozen calibration report."""
    config = GAConfig() if ga_config is None else ga_config
    path = Path(report_path)
    if not path.is_file():
        raise FileNotFoundError(f"calibration report not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    recommended = report.get("recommended_ga_config")
    if not isinstance(recommended, dict):
        raise ValueError("calibration report has no recommended_ga_config")
    expected_ga = recommended.get("ga_config")
    actual_ga = asdict(config)
    if actual_ga != expected_ga:
        raise ValueError(
            f"GAConfig defaults do not match frozen calibration report: "
            f"current={actual_ga!r}, report={expected_ga!r}"
        )
    n_evals = int(recommended.get("n_evaluations", -1))
    if config.n_evaluations != n_evals:
        raise ValueError(
            f"GAConfig evaluations {config.n_evaluations} != report {n_evals}"
        )
    return {
        "passed": True,
        "report_path": str(path.resolve()),
        "report_sha256": file_sha256(path),
        "ga_config": actual_ga,
        "n_evaluations": int(n_evals),
    }


# ---------------------------------------------------------------------------
# Campaign identity, manifest, and atomic writes
# ---------------------------------------------------------------------------


def build_campaign_identity(
    suite_info: TargetSuiteInfo,
    *,
    run_master_seed: int,
    device: str,
    loss_spec: MRSTFTLossSpec | None = None,
    ga_config: GAConfig | None = None,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    if (
        isinstance(run_master_seed, bool)
        or not isinstance(run_master_seed, (int, np.integer))
        or int(run_master_seed) < 0
    ):
        raise ValueError("run_master_seed must be a non-negative integer")
    if device not in ("cpu", "mps"):
        raise ValueError(f"device must be 'cpu' or 'mps', got {device!r}")
    if loss_spec is None:
        loss_spec = MRSTFTLossSpec()
    loss_spec.validate()
    config = GAConfig() if ga_config is None else ga_config
    for n_genes in (12, 24, 36, 48):
        config.validate(n_genes)
    rs_config = RandomSearchConfig(n_evaluations=config.n_evaluations)
    for n_genes in (12, 24, 36, 48):
        rs_config.validate(n_genes)

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    commit, dirty = git_info(root)
    ga_dict = asdict(config)
    identity: dict[str, Any] = {
        "schema_version": 1,
        "run_master_seed": int(run_master_seed),
        "device": device,
        "torch_threads_per_worker": 1,
        "loss_spec": loss_spec.to_dict(),
        "render_spec": asdict(RenderSpec.from_synth()),
        "base_preset_sha256": base_preset_hash(make_base_preset()),
        "ga_config": ga_dict,
        "ga_config_sha256": canonical_json_sha256(ga_dict),
        "rs_config": asdict(rs_config),
        "budget": int(config.n_evaluations),
        "n_tests": N_TESTS,
        "targets_per_test": TARGETS_PER_TEST,
        "rep_indices": list(REP_INDICES),
        "methods": list(METHODS),
        "n_runs_expected": int(N_RUNS_EXPECTED),
        "total_evaluations_expected": int(
            N_RUNS_EXPECTED * config.n_evaluations
        ),
        "canonical_active_ops": [list(ops) for ops in CANONICAL_ACTIVE_OPS],
        "reserved_non_main_target_seeds": list(RESERVED_NON_MAIN_TARGET_SEEDS),
        "seed_pairing_rule": (
            "SeedSequence([run_master_seed, test_idx, target_idx, rep_idx]); "
            "shared identically by GA and random search (CRN, no method tag)"
        ),
        "evaluation_counting_rule": (
            "every candidate evaluated and logged once; no fitness caching or "
            f"duplicate filtering; budget = {config.n_evaluations} per run"
        ),
        "target_suite": target_suite_record(suite_info),
        "library_versions": package_versions(),
        "git_commit": commit,
        "git_dirty": dirty,
        "code_sha256": execution_code_sha256(root),
    }
    return identity


def ensure_manifest(
    out_dir: str | os.PathLike[str],
    identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Create the campaign manifest or verify strict identity with an existing one."""
    root = Path(out_dir)
    manifest_path = root / "manifest.json"
    strict_keys = [
        key for key in identity if key not in ("git_commit", "git_dirty")
    ]
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        for key in strict_keys:
            if existing.get(key) != identity[key]:
                raise ValueError(
                    f"campaign manifest mismatch for {key!r}: "
                    f"existing={existing.get(key)!r}, current={identity[key]!r}; "
                    "use a fresh --out-dir or restore the recorded settings"
                )
        return existing

    if root.exists():
        if not root.is_dir():
            raise FileExistsError(f"output path is not a directory: {root}")
        if any(root.iterdir()):
            raise FileExistsError(
                f"output directory already exists and is not empty: {root}"
            )
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "created_at_utc": now_utc(),
        "updated_at_utc": now_utc(),
        **dict(identity),
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def update_campaign_manifest(
    out_dir: str | os.PathLike[str],
    key: str,
    record: Mapping[str, Any],
) -> None:
    manifest_path = Path(out_dir) / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    manifest[key] = dict(record)
    manifest["updated_at_utc"] = now_utc()
    write_json_atomic(manifest_path, manifest)


def write_wav_atomic(
    path: str | os.PathLike[str],
    audio: np.ndarray,
    sample_rate: int,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    samples = np.asarray(audio, dtype=np.float64)
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    tmp = target.parent / (target.name + ".tmp")
    with wave.open(str(tmp), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())
    os.replace(tmp, target)


# ---------------------------------------------------------------------------
# Job construction
# ---------------------------------------------------------------------------


def job_spec(job: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "run_id": str(job["run_id"]),
        "kind": str(job["kind"]),
        "test_idx": int(job["test_idx"]),
        "target_idx": int(job["target_idx"]),
        "rep_idx": int(job["rep_idx"]),
        "active_ops": [int(op) for op in job["active_ops"]],
        "n_genes": int(job["n_genes"]),
        "seed_entropy": [int(v) for v in job["seed_entropy"]],
        "budget": int(job["budget"]),
        "ga_config": (
            dict(job["ga_config"]) if job["ga_config"] is not None else None
        ),
        "rs_config": (
            dict(job["rs_config"]) if job["rs_config"] is not None else None
        ),
        "device": str(job["device"]),
        "loss_spec": dict(job["loss_spec"]),
        "render_spec": dict(job["render_spec"]),
        "base_preset_sha256": str(job["base_preset_sha256"]),
        "audio_sha256": str(job["audio_sha256"]),
        "suite_name": str(job["suite_name"]),
    }


def compute_job_spec_sha256(job: Mapping[str, Any]) -> str:
    return canonical_json_sha256(job_spec(job))


def make_job(
    *,
    kind: str,
    test_idx: int,
    target_idx: int,
    rep_idx: int,
    active_ops: Sequence[int],
    seed_entropy: Sequence[int],
    budget: int,
    ga_config: Mapping[str, Any] | None,
    rs_config: Mapping[str, Any] | None,
    device: str,
    loss_spec: Mapping[str, Any],
    render_spec: Mapping[str, Any],
    base_preset_sha256: str,
    suite_name: str,
    suite_dir: str | os.PathLike[str],
    audio_path: str | os.PathLike[str],
    audio_sha256: str,
    target_genome: Sequence[float],
    target_native_key: Sequence[int],
    target_silence_loss: float,
    runs_dir: str | os.PathLike[str],
) -> dict[str, Any]:
    if kind not in METHODS:
        raise ValueError(f"unknown method kind: {kind!r}")
    ops = [int(op) for op in active_ops]
    validate_active_set(ops)
    n_genes = 12 * len(ops)
    job: dict[str, Any] = {
        "run_id": (
            f"{kind}__test{int(test_idx) + 1:02d}"
            f"__target{int(target_idx):02d}__rep{int(rep_idx)}"
        ),
        "kind": kind,
        "test_idx": int(test_idx),
        "test_number": int(test_idx) + 1,
        "target_idx": int(target_idx),
        "rep_idx": int(rep_idx),
        "active_ops": ops,
        "n_genes": int(n_genes),
        "seed_entropy": [int(v) for v in seed_entropy],
        "budget": int(budget),
        "ga_config": dict(ga_config) if ga_config is not None else None,
        "rs_config": dict(rs_config) if rs_config is not None else None,
        "device": str(device),
        "loss_spec": dict(loss_spec),
        "render_spec": dict(render_spec),
        "base_preset_sha256": str(base_preset_sha256),
        "suite_name": str(suite_name),
        "suite_dir": str(suite_dir),
        "audio_path": str(audio_path),
        "audio_sha256": str(audio_sha256),
        "target_genome": [float(v) for v in target_genome],
        "target_native_key": [int(v) for v in target_native_key],
        "target_silence_loss": float(target_silence_loss),
        "runs_dir": str(runs_dir),
    }
    job["job_spec_sha256"] = compute_job_spec_sha256(job)
    return job


def validate_job(job: Mapping[str, Any]) -> None:
    missing = [field for field in JOB_SPEC_FIELDS if field not in job]
    if missing:
        raise ValueError(f"job is missing fields: {missing}")
    kind = str(job["kind"])
    if kind not in METHODS:
        raise ValueError(f"unknown job kind: {kind!r}")
    ops = [int(op) for op in job["active_ops"]]
    validate_active_set(ops)
    n_genes = int(job["n_genes"])
    if n_genes != 12 * len(ops):
        raise ValueError(f"job {job['run_id']}: n_genes {n_genes} != 12 * ops")
    if int(job["test_idx"]) not in range(N_TESTS):
        raise ValueError(f"job {job['run_id']}: test_idx out of range")
    if int(job["target_idx"]) not in range(TARGETS_PER_TEST):
        raise ValueError(f"job {job['run_id']}: target_idx out of range")
    if int(job["rep_idx"]) not in REP_INDICES:
        raise ValueError(f"job {job['run_id']}: rep_idx out of range")
    if len(job["seed_entropy"]) != 4:
        raise ValueError(f"job {job['run_id']}: seed_entropy must have length 4")
    budget = int(job["budget"])
    if budget <= 0:
        raise ValueError(f"job {job['run_id']}: budget must be positive")
    if kind == "ga":
        if job["ga_config"] is None or job["rs_config"] is not None:
            raise ValueError(
                f"job {job['run_id']}: GA job must set ga_config and no rs_config"
            )
        config = GAConfig(**job["ga_config"])
        config.validate(n_genes)
        if config.n_evaluations != budget:
            raise ValueError(
                f"job {job['run_id']}: ga_config evaluates "
                f"{config.n_evaluations} != budget {budget}"
            )
    else:
        if job["ga_config"] is not None or job["rs_config"] is None:
            raise ValueError(
                f"job {job['run_id']}: random job must set rs_config and no ga_config"
            )
        config = RandomSearchConfig(**job["rs_config"])
        config.validate(n_genes)
        if config.n_evaluations != budget:
            raise ValueError(
                f"job {job['run_id']}: rs_config evaluates "
                f"{config.n_evaluations} != budget {budget}"
            )
    expected_sha = compute_job_spec_sha256(job)
    if job.get("job_spec_sha256") != expected_sha:
        raise ValueError(
            f"job {job['run_id']}: job_spec_sha256 does not match job fields"
        )


def build_main_jobs(
    suite_info: TargetSuiteInfo,
    *,
    run_master_seed: int,
    device: str,
    runs_dir: str | os.PathLike[str],
    loss_spec: MRSTFTLossSpec | None = None,
    ga_config: GAConfig | None = None,
) -> list[dict[str, Any]]:
    """Build all 320 deterministic GA + random-search jobs for the main study."""
    if (
        isinstance(run_master_seed, bool)
        or not isinstance(run_master_seed, (int, np.integer))
        or int(run_master_seed) < 0
    ):
        raise ValueError("run_master_seed must be a non-negative integer")
    if loss_spec is None:
        loss_spec = MRSTFTLossSpec()
    loss_spec.validate()
    config = GAConfig() if ga_config is None else ga_config
    for n_genes in (12, 24, 36, 48):
        config.validate(n_genes)
    rs_config = RandomSearchConfig(n_evaluations=config.n_evaluations)
    loss_dict = loss_spec.to_dict()
    render_dict = asdict(RenderSpec.from_synth())
    base_sha = base_preset_hash(make_base_preset())
    ga_dict = asdict(config)
    rs_dict = asdict(rs_config)
    runs_dir_str = str(runs_dir)

    jobs: list[dict[str, Any]] = []
    for rep_idx in REP_INDICES:
        for test_idx in range(N_TESTS):
            active_ops = suite_info.active_ops_by_test[test_idx]
            for target_idx in range(TARGETS_PER_TEST):
                for kind in METHODS:
                    entropy = (int(run_master_seed), test_idx, target_idx, rep_idx)
                    job = make_job(
                        kind=kind,
                        test_idx=test_idx,
                        target_idx=target_idx,
                        rep_idx=rep_idx,
                        active_ops=active_ops,
                        seed_entropy=entropy,
                        budget=config.n_evaluations,
                        ga_config=ga_dict if kind == "ga" else None,
                        rs_config=rs_dict if kind == "random" else None,
                        device=device,
                        loss_spec=loss_dict,
                        render_spec=render_dict,
                        base_preset_sha256=base_sha,
                        suite_name="main",
                        suite_dir=suite_info.suite_dir,
                        audio_path=suite_info.audio_paths[(test_idx, target_idx)],
                        audio_sha256=suite_info.audio_sha256[(test_idx, target_idx)],
                        target_genome=suite_info.target_genome(test_idx, target_idx),
                        target_native_key=suite_info.target_native_key(
                            test_idx, target_idx
                        ),
                        target_silence_loss=suite_info.target_silence_loss(
                            test_idx, target_idx
                        ),
                        runs_dir=runs_dir_str,
                    )
                    validate_job(job)
                    jobs.append(job)
    if len(jobs) != N_RUNS_EXPECTED:
        raise RuntimeError(
            f"expected {N_RUNS_EXPECTED} jobs, built {len(jobs)}"
        )
    return jobs


def build_smoke_jobs(
    suite_info: TargetSuiteInfo,
    *,
    run_master_seed: int,
    device: str,
    runs_dir: str | os.PathLike[str],
    loss_spec: MRSTFTLossSpec | None = None,
    ga_config: GAConfig | None = None,
) -> list[dict[str, Any]]:
    """Build tiny GA + random jobs (one cell per test) for smoke testing only."""
    if loss_spec is None:
        loss_spec = MRSTFTLossSpec()
    loss_spec.validate()
    config = SMOKE_GA_CONFIG if ga_config is None else ga_config
    for n_genes in (12, 24, 36, 48):
        config.validate(n_genes)
    rs_config = RandomSearchConfig(n_evaluations=config.n_evaluations)
    loss_dict = loss_spec.to_dict()
    render_dict = asdict(RenderSpec.from_synth())
    base_sha = base_preset_hash(make_base_preset())
    ga_dict = asdict(config)
    rs_dict = asdict(rs_config)
    runs_dir_str = str(runs_dir)

    jobs: list[dict[str, Any]] = []
    for test_idx in range(N_TESTS):
        active_ops = suite_info.active_ops_by_test[test_idx]
        target_idx = 0
        rep_idx = 0
        for kind in METHODS:
            entropy = (int(run_master_seed), test_idx, target_idx, rep_idx)
            job = make_job(
                kind=kind,
                test_idx=test_idx,
                target_idx=target_idx,
                rep_idx=rep_idx,
                active_ops=active_ops,
                seed_entropy=entropy,
                budget=config.n_evaluations,
                ga_config=ga_dict if kind == "ga" else None,
                rs_config=rs_dict if kind == "random" else None,
                device=device,
                loss_spec=loss_dict,
                render_spec=render_dict,
                base_preset_sha256=base_sha,
                suite_name="smoke",
                suite_dir=suite_info.suite_dir,
                audio_path=suite_info.audio_paths[(test_idx, target_idx)],
                audio_sha256=suite_info.audio_sha256[(test_idx, target_idx)],
                target_genome=suite_info.target_genome(test_idx, target_idx),
                target_native_key=suite_info.target_native_key(
                    test_idx, target_idx
                ),
                target_silence_loss=suite_info.target_silence_loss(
                    test_idx, target_idx
                ),
                runs_dir=runs_dir_str,
            )
            validate_job(job)
            jobs.append(job)
    return jobs


# ---------------------------------------------------------------------------
# Worker context and job execution
# ---------------------------------------------------------------------------


_WORKER_CONTEXT: dict[str, Any] = {}


def _init_worker(
    device: str,
    loss_spec_dict: Mapping[str, Any],
    num_threads: int,
) -> None:
    torch.set_num_threads(int(num_threads))
    spec = MRSTFTLossSpec.from_dict(dict(loss_spec_dict))
    loss_fn = build_mrstft_loss(spec, device=device)
    _WORKER_CONTEXT.clear()
    _WORKER_CONTEXT.update(
        {
            "device": device,
            "loss_spec": spec,
            "loss_fn": loss_fn,
            "synth": Synth(),
            "evaluators": {},
            "spaces": {},
        }
    )


def _get_worker_evaluator(
    audio_path: str,
    active_ops: Sequence[int],
) -> TargetEvaluator:
    if not _WORKER_CONTEXT:
        raise RuntimeError("worker context is not initialized")
    ops = tuple(int(op) for op in active_ops)
    key = (str(audio_path), ops)
    evaluators: dict[tuple[str, tuple[int, ...]], TargetEvaluator] = (
        _WORKER_CONTEXT["evaluators"]
    )
    evaluator = evaluators.get(key)
    if evaluator is None:
        audio = np.load(audio_path, allow_pickle=False)
        evaluator = TargetEvaluator(
            ops,
            audio,
            loss_spec=_WORKER_CONTEXT["loss_spec"],
            device=_WORKER_CONTEXT["device"],
            synth=_WORKER_CONTEXT["synth"],
            loss_fn=_WORKER_CONTEXT["loss_fn"],
        )
        evaluators[key] = evaluator
    return evaluator


def _get_worker_space(active_ops: Sequence[int]) -> ParamSpace:
    if not _WORKER_CONTEXT:
        raise RuntimeError("worker context is not initialized")
    ops = tuple(int(op) for op in active_ops)
    spaces: dict[tuple[int, ...], ParamSpace] = _WORKER_CONTEXT["spaces"]
    space = spaces.get(ops)
    if space is None:
        space = ParamSpace.for_operators(make_base_preset(), ops)
        spaces[ops] = space
    return space


def fixed_field_mismatches(preset: Preset, space: ParamSpace) -> tuple[str, ...]:
    """Check that every frozen slot still equals the base preset value."""
    base = space.base_preset
    free_keys = {
        key if isinstance(key, tuple) else (key,)
        for key in space.free_keys
    }
    mismatches: list[str] = []
    for field in Preset.DATA_FIELDS:
        values = np.asarray(getattr(preset, field))
        base_values = np.asarray(getattr(base, field))
        if values.shape == ():
            if (field,) not in free_keys and values.item() != base_values.item():
                mismatches.append(field)
            continue
        for index in np.ndindex(values.shape):
            if (field, *index) not in free_keys and values[index] != base_values[index]:
                mismatches.append(f"{field}{list(index)}")
                break
    return tuple(mismatches)


def inactive_output_level_mismatches(
    preset: Preset,
    active_ops: Sequence[int],
) -> tuple[str, ...]:
    active = validate_active_set(active_ops)
    patch = preset.to_patch()
    failures: list[str] = []
    for op in ALL_OPERATORS:
        if op not in active and int(patch.op[op].output_level) != 0:
            failures.append(f"inactive_output_level:{op}")
    return tuple(failures)


def candidate_structure_failures(
    preset: Preset,
    space: ParamSpace,
    active_ops: Sequence[int],
) -> tuple[str, ...]:
    """Candidate-appropriate checks (active ops may legally have output=0)."""
    return (
        fixed_field_mismatches(preset, space)
        + inactive_output_level_mismatches(preset, active_ops)
    )


def native_key_for_preset(
    preset: Preset,
    active_ops: Sequence[int],
) -> tuple[int, ...]:
    active = validate_active_set(active_ops)
    patch = preset.to_patch()
    key: list[int] = []
    for op in active:
        operator = patch.op[op]
        key.extend(int(value) for value in operator.envelope.rates)
        key.extend(int(value) for value in operator.envelope.levels)
        key.append(int(operator.output_level))
        key.append(int(operator.frequency_coarse))
        key.append(int(operator.frequency_fine))
        key.append(int(operator.detune))
    return tuple(key)


def _run_job_task(job: Mapping[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    started_at = now_utc()
    validate_job(job)

    evaluator = _get_worker_evaluator(
        str(job["audio_path"]),
        [int(op) for op in job["active_ops"]],
    )
    n_genes = int(evaluator.n_params)
    if n_genes != int(job["n_genes"]):
        raise RuntimeError(
            f"job {job['run_id']}: expected {job['n_genes']} genes from "
            f"active_ops, got {n_genes}"
        )
    budget = int(job["budget"])
    rng = rng_for_entropy(job["seed_entropy"])
    kind = str(job["kind"])
    logger = BestSoFarLogger(evaluator.evaluate, budget)

    ga_config_dict: dict[str, Any] | None = None
    rs_config_dict: dict[str, Any] | None = None
    history: list[dict[str, Any]] | None = None

    if kind == "ga":
        ga_config = GAConfig(**job["ga_config"])
        ga_config.validate(n_genes)
        if ga_config.n_evaluations != budget:
            raise RuntimeError(
                f"job {job['run_id']}: GA budget mismatch "
                f"({ga_config.n_evaluations} != {budget})"
            )
        result = GASearch(logger, n_genes, ga_config, rng).run()
        if result.n_evaluations != budget:
            raise RuntimeError(
                f"job {job['run_id']}: GASearch made {result.n_evaluations} "
                f"evaluations, expected {budget}"
            )
        ga_config_dict = asdict(ga_config)
        history = [
            {
                "generation": int(record.generation),
                "population_best": float(record.population_best),
                "population_mean": float(record.population_mean),
                "archive_best": float(record.archive_best),
            }
            for record in result.history
        ]
    else:
        rs_config = RandomSearchConfig(**job["rs_config"])
        rs_config.validate(n_genes)
        if rs_config.n_evaluations != budget:
            raise RuntimeError(
                f"job {job['run_id']}: RS budget mismatch "
                f"({rs_config.n_evaluations} != {budget})"
            )
        result = RandomSearch(logger, n_genes, rs_config, rng).run()
        if result.n_evaluations != budget:
            raise RuntimeError(
                f"job {job['run_id']}: RandomSearch made {result.n_evaluations} "
                f"evaluations, expected {budget}"
            )
        rs_config_dict = asdict(rs_config)

    fitness, best_so_far = logger.finalize(budget)
    if float(result.best_fitness) != float(best_so_far[-1]):
        raise RuntimeError(
            f"job {job['run_id']}: logged best {best_so_far[-1]!r} != "
            f"search best {result.best_fitness!r}"
        )
    if float(np.min(fitness)) != float(result.best_fitness):
        raise RuntimeError(
            f"job {job['run_id']}: trace minimum != search best"
        )

    best_genome = np.asarray(result.best_genome, dtype=np.float64).copy()
    if (
        best_genome.shape != (n_genes,)
        or not np.all(np.isfinite(best_genome))
        or np.any(best_genome < 0.0)
        or np.any(best_genome > 1.0)
    ):
        raise RuntimeError(f"job {job['run_id']}: invalid best genome")

    active_ops = [int(op) for op in job["active_ops"]]
    space = _get_worker_space(active_ops)
    preset = space.decode(best_genome)
    quantized_genome = np.asarray(space.encode(preset), dtype=np.float32)
    structure_failures = candidate_structure_failures(preset, space, active_ops)
    if structure_failures:
        raise RuntimeError(
            f"job {job['run_id']}: best preset violates fixed structure: "
            f"{structure_failures}"
        )

    # Post-search verification render/score outside the logged budget.
    verification_loss = float(evaluator.evaluate(best_genome))
    verification_abs_diff = abs(verification_loss - float(result.best_fitness))
    if verification_abs_diff > 1e-6:
        raise RuntimeError(
            f"job {job['run_id']}: re-evaluating best genome gave "
            f"{verification_loss!r}, expected {result.best_fitness!r}"
        )

    synth: Synth = _WORKER_CONTEXT["synth"]
    synth.load_preset(preset)
    best_audio = np.ascontiguousarray(synth.render(), dtype=np.float32)
    expected_samples = RenderSpec.from_synth().sample_count
    if best_audio.shape != (expected_samples,) or not np.all(
        np.isfinite(best_audio)
    ):
        raise RuntimeError(
            f"job {job['run_id']}: invalid best audio shape/value"
        )

    first_best_evaluation = (
        int(np.flatnonzero(best_so_far == best_so_far[-1])[0]) + 1
    )
    patch = preset.to_patch()
    zero_output_ops = [
        op for op in active_ops if int(patch.op[op].output_level) == 0
    ]
    best_native_key = [
        int(value) for value in native_key_for_preset(preset, active_ops)
    ]

    runs_dir = Path(job["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_id = str(job["run_id"])
    trace_path = runs_dir / f"{run_id}_trace.npz"
    best_npz_path = runs_dir / f"{run_id}_best.npz"
    best_wav_path = runs_dir / f"{run_id}_best.wav"
    summary_path = runs_dir / f"{run_id}.json"

    write_npz_atomic(
        trace_path,
        fitness=fitness,
        best_so_far=best_so_far,
    )
    write_npz_atomic(
        best_npz_path,
        best_genome=best_genome,
        best_genome_quantized=quantized_genome,
        best_preset_array=np.asarray(preset.to_array(), dtype=np.float32),
        best_audio=best_audio,
    )
    write_wav_atomic(
        best_wav_path,
        best_audio,
        sample_rate=RenderSpec.from_synth().sample_rate,
    )

    summary: dict[str, Any] = {
        "run_id": run_id,
        "kind": kind,
        "suite_name": str(job.get("suite_name", "")),
        "suite_dir": str(job["suite_dir"]),
        "audio_path": str(job["audio_path"]),
        "runs_dir": str(runs_dir),
        "test_idx": int(job["test_idx"]),
        "test_number": int(job["test_idx"]) + 1,
        "target_idx": int(job["target_idx"]),
        "rep_idx": int(job["rep_idx"]),
        "seed_entropy": [int(v) for v in job["seed_entropy"]],
        "active_ops": active_ops,
        "n_genes": int(n_genes),
        "budget": budget,
        "budget_target": budget,
        "n_evaluations": int(len(fitness)),
        "best_fitness": float(result.best_fitness),
        "best_at_budget": float(result.best_fitness),
        "first_best_evaluation": int(first_best_evaluation),
        "verification_loss": float(verification_loss),
        "verification_abs_diff": float(verification_abs_diff),
        "best_native_key": best_native_key,
        "active_output_level_zero_ops": zero_output_ops,
        "ga_config": ga_config_dict,
        "rs_config": rs_config_dict,
        "history": history,
        "device": str(_WORKER_CONTEXT["device"]),
        "loss_spec": _WORKER_CONTEXT["loss_spec"].to_dict(),
        "render_spec": dict(job["render_spec"]),
        "base_preset_sha256": str(job["base_preset_sha256"]),
        "audio_sha256": str(job["audio_sha256"]),
        "job_spec_sha256": str(job["job_spec_sha256"]),
        "trace_sha256": file_sha256(trace_path),
        "best_npz_sha256": file_sha256(best_npz_path),
        "best_wav_sha256": file_sha256(best_wav_path),
        "started_at_utc": started_at,
        "completed_at_utc": now_utc(),
        "wall_time_seconds": float(time.perf_counter() - started),
    }
    # Summary JSON is the completion marker and is written last.
    write_json_atomic(summary_path, summary)
    return summary


# ---------------------------------------------------------------------------
# Verified resume and stage runner
# ---------------------------------------------------------------------------


def load_verified_run(job: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return a verified completed summary, None if pending, or raise if invalid.

    A missing summary JSON means the run never completed (or was interrupted);
    it is treated as pending. Once a summary exists, every artifact and field
    must match the job, otherwise a ValueError is raised instead of silently
    overwriting raw logs.
    """
    runs_dir = Path(job["runs_dir"])
    run_id = str(job["run_id"])
    summary_path = runs_dir / f"{run_id}.json"
    trace_path = runs_dir / f"{run_id}_trace.npz"
    best_npz_path = runs_dir / f"{run_id}_best.npz"
    best_wav_path = runs_dir / f"{run_id}_best.wav"

    if not summary_path.exists():
        return None

    def fail(message: str) -> None:
        raise ValueError(
            f"completed run {run_id} failed verification: {message}; refusing "
            "to overwrite raw logs (inspect or move the files manually)"
        )

    if not (
        trace_path.is_file() and best_npz_path.is_file() and best_wav_path.is_file()
    ):
        fail("missing trace/best artifact files")
    try:
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        fail(f"unreadable summary JSON ({exc})")
    if not isinstance(summary, dict):
        fail("summary JSON is not an object")

    if summary.get("run_id") != run_id:
        fail("run_id mismatch")
    if summary.get("kind") != job["kind"]:
        fail("kind mismatch")
    if summary.get("job_spec_sha256") != job.get("job_spec_sha256"):
        fail("job_spec_sha256 mismatch")
    if summary.get("seed_entropy") != [int(v) for v in job["seed_entropy"]]:
        fail("seed_entropy mismatch")
    if summary.get("active_ops") != [int(op) for op in job["active_ops"]]:
        fail("active_ops mismatch")
    if summary.get("device") != job["device"]:
        fail("device mismatch")
    if summary.get("loss_spec") != dict(job["loss_spec"]):
        fail("loss_spec mismatch")
    if summary.get("render_spec") != dict(job["render_spec"]):
        fail("render_spec mismatch")
    if summary.get("base_preset_sha256") != job["base_preset_sha256"]:
        fail("base_preset_sha256 mismatch")
    if summary.get("audio_sha256") != job["audio_sha256"]:
        fail("audio_sha256 mismatch")
    budget = int(job["budget"])
    try:
        n_evaluations = int(summary["n_evaluations"])
        summary_budget = int(summary["budget"])
        best_fitness = float(summary["best_fitness"])
    except (KeyError, TypeError, ValueError) as exc:
        fail(f"invalid numeric summary field ({exc})")
    if n_evaluations != budget:
        fail("n_evaluations mismatch")
    if summary_budget != budget:
        fail("budget mismatch")

    if summary.get("trace_sha256") != file_sha256(trace_path):
        fail("trace_sha256 does not match trace file")
    if summary.get("best_npz_sha256") != file_sha256(best_npz_path):
        fail("best_npz_sha256 does not match best artifact")
    if summary.get("best_wav_sha256") != file_sha256(best_wav_path):
        fail("best_wav_sha256 does not match best WAV")

    try:
        with np.load(trace_path, allow_pickle=False) as data:
            fitness = np.asarray(data["fitness"], dtype=np.float64)
            best_so_far = np.asarray(data["best_so_far"], dtype=np.float64)
        validate_trace_arrays(fitness, best_so_far)
    except (OSError, KeyError, ValueError) as exc:
        fail(f"invalid trace arrays ({exc})")
    if fitness.size != int(job["budget"]):
        fail(f"trace length {fitness.size} != budget {job['budget']}")
    if float(best_so_far[-1]) != best_fitness:
        fail("best_so_far[-1] != summary best_fitness")
    if float(np.min(fitness)) != best_fitness:
        fail("min(fitness) != summary best_fitness")
    return summary


def run_jobs(
    jobs: Sequence[Mapping[str, Any]],
    *,
    workers: int,
    device: str = "cpu",
    loss_spec: MRSTFTLossSpec | None = None,
    num_threads: int = 1,
    resume: bool = False,
    progress_every: int = 0,
    progress_label: str = "",
) -> list[dict[str, Any]]:
    """Run all jobs (or verified-missing jobs with resume=True) in a process pool."""
    if (
        isinstance(workers, bool)
        or not isinstance(workers, (int, np.integer))
        or int(workers) <= 0
    ):
        raise ValueError("workers must be a positive integer")
    if device not in ("cpu", "mps"):
        raise ValueError(f"device must be 'cpu' or 'mps', got {device!r}")
    if (
        isinstance(num_threads, bool)
        or not isinstance(num_threads, (int, np.integer))
        or int(num_threads) <= 0
    ):
        raise ValueError("num_threads must be a positive integer")
    if (
        isinstance(progress_every, bool)
        or not isinstance(progress_every, (int, np.integer))
        or int(progress_every) < 0
    ):
        raise ValueError("progress_every must be a non-negative integer")
    if loss_spec is None:
        loss_spec = MRSTFTLossSpec()
    loss_spec.validate()
    job_list = [dict(job) for job in jobs]
    if not job_list:
        return []

    for job in job_list:
        validate_job(job)
    runs_dirs = {str(job["runs_dir"]) for job in job_list}
    if len(runs_dirs) != 1:
        raise ValueError("all jobs in a stage must share one runs_dir")
    runs_dir = Path(next(iter(runs_dirs)))
    if runs_dir.exists():
        if not runs_dir.is_dir():
            raise FileExistsError(f"runs path is not a directory: {runs_dir}")
        if any(runs_dir.iterdir()) and not resume:
            raise FileExistsError(
                f"runs directory already exists with results: {runs_dir}; "
                "pass --resume to reuse completed runs or use a fresh output dir"
            )
    runs_dir.mkdir(parents=True, exist_ok=True)

    results_by_id: dict[str, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    for job in job_list:
        loaded = load_verified_run(job) if resume else None
        if loaded is not None:
            results_by_id[str(job["run_id"])] = loaded
        else:
            pending.append(job)

    skipped = len(job_list) - len(pending)
    if skipped:
        print(
            f"[{progress_label or 'stage'}] reused {skipped} verified completed "
            f"run(s); {len(pending)} pending",
            flush=True,
        )

    stage_start = time.perf_counter()
    completed_count = 0
    total_pending = len(pending)

    def report_progress(summary: Mapping[str, Any]) -> None:
        nonlocal completed_count
        completed_count += 1
        if progress_every > 0 and (
            completed_count % int(progress_every) == 0
            or completed_count == total_pending
        ):
            elapsed = time.perf_counter() - stage_start
            rate = completed_count / elapsed if elapsed > 0 else 0.0
            remaining = total_pending - completed_count
            eta = remaining / rate if rate > 0 else 0.0
            print(
                f"[{progress_label or 'stage'}] {completed_count}/"
                f"{total_pending} pending runs complete "
                f"(last {summary['run_id']}; elapsed {elapsed:.0f}s, "
                f"eta {eta:.0f}s)",
                flush=True,
            )

    if pending:
        if int(workers) == 1 or total_pending == 1:
            _init_worker(device, loss_spec.to_dict(), int(num_threads))
            for job in pending:
                summary = _run_job_task(job)
                results_by_id[summary["run_id"]] = summary
                report_progress(summary)
        else:
            max_workers = min(int(workers), total_pending)
            with ProcessPoolExecutor(
                max_workers=max_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker,
                initargs=(device, loss_spec.to_dict(), int(num_threads)),
            ) as executor:
                future_to_job = {
                    executor.submit(_run_job_task, job): job
                    for job in pending
                }
                try:
                    for future in as_completed(future_to_job):
                        summary = future.result()
                        results_by_id[summary["run_id"]] = summary
                        report_progress(summary)
                except BaseException:
                    for future in future_to_job:
                        future.cancel()
                    raise

    missing = [
        str(job["run_id"])
        for job in job_list
        if str(job["run_id"]) not in results_by_id
    ]
    if missing:
        raise RuntimeError(f"stage produced no result for runs: {missing[:5]}")
    return [results_by_id[str(job["run_id"])] for job in job_list]


# ---------------------------------------------------------------------------
# Smoke / preflight checks
# ---------------------------------------------------------------------------


def check_loss_spec_matches_default(
    loss_spec: MRSTFTLossSpec,
    sample_audio: np.ndarray,
) -> dict[str, Any]:
    """Verify explicit MRSTFTLossSpec == auraloss default on CPU."""
    import auraloss

    cpu_explicit = build_mrstft_loss(loss_spec, device="cpu")
    cpu_default = auraloss.freq.MultiResolutionSTFTLoss(sample_rate=44100)
    tensor = torch.from_numpy(
        np.ascontiguousarray(sample_audio, dtype=np.float32)
    ).view(1, 1, -1)
    scaled = tensor * 0.7 + 0.001
    with torch.no_grad():
        explicit_value = float(cpu_explicit(tensor, scaled).item())
        default_value = float(cpu_default(tensor, scaled).item())
    return {
        "explicit": explicit_value,
        "default": default_value,
        "abs_diff": abs(explicit_value - default_value),
        "passed": explicit_value == default_value,
    }


def check_target_suite_pixel_parity(
    suite_info: TargetSuiteInfo,
    *,
    loss_spec: MRSTFTLossSpec,
    device: str,
) -> dict[str, Any]:
    """Check all 32 targets: silence loss, self-loss, and bit-identical re-render."""
    loss_fn = build_mrstft_loss(loss_spec, device=device)
    synth = Synth()
    spec = RenderSpec.from_synth()
    records: list[dict[str, Any]] = []
    max_silence_diff = 0.0
    max_self_loss = 0.0
    all_render_equal = True
    all_silence_ok = True
    all_self_ok = True

    for test_idx in range(N_TESTS):
        ops = suite_info.active_ops_by_test[test_idx]
        space = ParamSpace.for_operators(make_base_preset(), ops)
        for target_idx in range(TARGETS_PER_TEST):
            audio = np.asarray(
                np.load(
                    suite_info.audio_paths[(test_idx, target_idx)],
                    allow_pickle=False,
                ),
                dtype=np.float32,
            )
            audio = np.ascontiguousarray(audio)
            if audio.shape != (spec.sample_count,) or not np.all(
                np.isfinite(audio)
            ):
                raise ValueError(
                    f"test {test_idx + 1} target {target_idx}: invalid audio array"
                )
            genome = np.asarray(
                suite_info.target_genome(test_idx, target_idx), dtype=np.float32
            )
            preset = space.decode(genome)
            synth.load_preset(preset)
            rendered = np.ascontiguousarray(synth.render(), dtype=np.float32)
            render_equal = bool(np.array_equal(rendered, audio))
            render_diff = float(np.max(np.abs(rendered - audio)))
            all_render_equal = all_render_equal and render_equal

            evaluator = TargetEvaluator(
                ops,
                audio,
                loss_spec=loss_spec,
                device=device,
                synth=synth,
                loss_fn=loss_fn,
            )
            manifest_silence = suite_info.target_silence_loss(
                test_idx, target_idx
            )
            silence_diff = abs(evaluator.silence_loss - manifest_silence)
            max_silence_diff = max(max_silence_diff, silence_diff)
            silence_ok = silence_diff <= 1e-3
            all_silence_ok = all_silence_ok and silence_ok

            target_tensor = (
                torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
                .view(1, 1, -1)
            )
            if device != "cpu":
                target_tensor = target_tensor.to(device)
            with torch.no_grad():
                self_loss = float(loss_fn(target_tensor, target_tensor).item())
            max_self_loss = max(max_self_loss, self_loss)
            self_ok = self_loss <= 1e-5
            all_self_ok = all_self_ok and self_ok

            records.append(
                {
                    "test_idx": test_idx,
                    "target_idx": target_idx,
                    "device_silence_loss": float(evaluator.silence_loss),
                    "manifest_silence_loss": float(manifest_silence),
                    "silence_abs_diff": float(silence_diff),
                    "self_loss": float(self_loss),
                    "render_bit_identical": render_equal,
                    "render_max_abs_diff": render_diff,
                }
            )

    passed = bool(
        all_render_equal and all_silence_ok and all_self_ok
    )
    return {
        "passed": passed,
        "n_targets": len(records),
        "max_silence_abs_diff": float(max_silence_diff),
        "silence_tolerance": 1e-3,
        "max_self_loss": float(max_self_loss),
        "self_loss_tolerance": 1e-5,
        "all_render_bit_identical": bool(all_render_equal),
        "records": records,
    }


def check_cpu_device_loss_parity(
    suite_info: TargetSuiteInfo,
    *,
    loss_spec: MRSTFTLossSpec,
    device: str,
    seed: int = 555,
) -> dict[str, Any]:
    """Compare CPU vs device loss on rendered random candidate presets."""
    cpu_loss = build_mrstft_loss(loss_spec, device="cpu")
    device_loss = build_mrstft_loss(loss_spec, device=device)
    synth = Synth()
    diffs: list[float] = []
    for test_idx in range(N_TESTS):
        ops = suite_info.active_ops_by_test[test_idx]
        space = ParamSpace.for_operators(make_base_preset(), ops)
        rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), test_idx])
        )
        target_audio = np.load(
            suite_info.audio_paths[(test_idx, test_idx % 2)],
            allow_pickle=False,
        )
        target_tensor = torch.from_numpy(
            np.ascontiguousarray(target_audio, dtype=np.float32)
        ).view(1, 1, -1)
        for _ in range(3):
            preset = space.decode(rng.random(space.n_params))
            synth.load_preset(preset)
            audio = np.ascontiguousarray(synth.render(), dtype=np.float32)
            candidate = torch.from_numpy(audio).view(1, 1, -1)
            with torch.no_grad():
                value_cpu = float(cpu_loss(candidate, target_tensor).item())
                candidate_dev = (
                    candidate if device == "cpu" else candidate.to(device)
                )
                target_dev = (
                    target_tensor
                    if device == "cpu"
                    else target_tensor.to(device)
                )
                value_device = float(
                    device_loss(candidate_dev, target_dev).item()
                )
            diffs.append(abs(value_cpu - value_device))
    max_diff = max(diffs)
    return {
        "passed": max_diff <= 1e-3,
        "device": device,
        "n_samples": len(diffs),
        "max_abs_diff": float(max_diff),
        "threshold": 1e-3,
    }


def run_smoke_checks(
    suite_info: TargetSuiteInfo,
    out_dir: str | os.PathLike[str],
    *,
    run_master_seed: int,
    device: str,
    workers: int,
    loss_spec: MRSTFTLossSpec | None = None,
) -> dict[str, Any]:
    """Run pipeline checks and tiny GA/RS smoke runs under ``<out_dir>/smoke``."""
    if loss_spec is None:
        loss_spec = MRSTFTLossSpec()
    loss_spec.validate()
    out_path = Path(out_dir)
    checks: dict[str, Any] = {}

    sample_audio = np.load(
        suite_info.audio_paths[(0, 0)], allow_pickle=False
    )
    checks["explicit_loss_equals_default_cpu"] = check_loss_spec_matches_default(
        loss_spec, sample_audio
    )
    checks["target_suite_pixel_parity"] = check_target_suite_pixel_parity(
        suite_info, loss_spec=loss_spec, device=device
    )
    checks["cpu_device_loss_parity"] = check_cpu_device_loss_parity(
        suite_info, loss_spec=loss_spec, device=device
    )

    smoke_runs_dir = out_path / "smoke" / "runs"
    smoke_jobs = build_smoke_jobs(
        suite_info,
        run_master_seed=run_master_seed,
        device=device,
        runs_dir=smoke_runs_dir,
        loss_spec=loss_spec,
    )
    smoke_summaries = run_jobs(
        smoke_jobs,
        workers=workers,
        device=device,
        loss_spec=loss_spec,
        resume=True,
        progress_every=0,
        progress_label="smoke",
    )
    by_id = {summary["run_id"]: summary for summary in smoke_summaries}
    mu = int(smoke_jobs[0]["ga_config"]["mu"])
    expected_budget = int(smoke_jobs[0]["budget"])
    crn_records: list[dict[str, Any]] = []
    tiny_records: list[dict[str, Any]] = []

    for test_idx in range(N_TESTS):
        ga_id = f"ga__test{test_idx + 1:02d}__target00__rep0"
        rs_id = f"random__test{test_idx + 1:02d}__target00__rep0"
        ga_summary = by_id[ga_id]
        rs_summary = by_id[rs_id]
        with np.load(
            smoke_runs_dir / f"{ga_id}_trace.npz", allow_pickle=False
        ) as data:
            ga_fit = np.asarray(data["fitness"], dtype=np.float64)
            ga_best = np.asarray(data["best_so_far"], dtype=np.float64)
        with np.load(
            smoke_runs_dir / f"{rs_id}_trace.npz", allow_pickle=False
        ) as data:
            rs_fit = np.asarray(data["fitness"], dtype=np.float64)
            rs_best = np.asarray(data["best_so_far"], dtype=np.float64)
        fit_diff = float(np.max(np.abs(ga_fit[:mu] - rs_fit[:mu])))
        best_diff = float(np.max(np.abs(ga_best[:mu] - rs_best[:mu])))
        crn_records.append(
            {
                "test_idx": test_idx,
                "first_mu": mu,
                "fitness_max_abs_diff": fit_diff,
                "best_so_far_max_abs_diff": best_diff,
                "matched": bool(
                    np.allclose(ga_fit[:mu], rs_fit[:mu], rtol=0.0, atol=1e-6)
                    and np.allclose(
                        ga_best[:mu], rs_best[:mu], rtol=0.0, atol=1e-6
                    )
                ),
            }
        )
        for summary in (ga_summary, rs_summary):
            trace_ok = (
                int(summary["n_evaluations"]) == expected_budget
                and summary["verification_abs_diff"] <= 1e-6
            )
            tiny_records.append(
                {
                    "run_id": summary["run_id"],
                    "n_evaluations": int(summary["n_evaluations"]),
                    "best_fitness": float(summary["best_fitness"]),
                    "verification_abs_diff": float(
                        summary["verification_abs_diff"]
                    ),
                    "passed": bool(trace_ok),
                }
            )

    checks["tiny_ga_and_random_end_to_end"] = {
        "passed": bool(
            all(record["matched"] for record in crn_records)
            and all(record["passed"] for record in tiny_records)
        ),
        "expected_budget": expected_budget,
        "mu": mu,
        "crn_first_mu_records": crn_records,
        "records": tiny_records,
    }

    return {
        "created_at_utc": now_utc(),
        "device": device,
        "loss_spec": loss_spec.to_dict(),
        "passed": all(check["passed"] for check in checks.values()),
        "checks": checks,
    }
