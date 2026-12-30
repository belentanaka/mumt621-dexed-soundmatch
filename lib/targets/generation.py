"""Deterministic v1min target-preset generation for the operator-unlocking study.

The generator keeps the frozen v1 role-based native priors and v1 diversity
selection pipeline, but applies the core-only v1min gate stack:

* structural output-level legality,
* peak 0.12-0.95,
* held-note RMS >= 0.02 (no upper bound),
* DC offset <= 0.005,
* relative active-carrier balance >= 0.30,
* isolated-stack modulator spectral TVD >= 0.08.

Main targets must be generated once from a frozen config and seed into a fresh
output directory; pilot runs must use separate non-main seeds and directories.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
import wave

import numpy as np

from lib.base_preset import base_preset_hash, make_base_preset
from lib.param_space import ParamSpace
from lib.targets.config import (
    RESERVED_PILOT_SEEDS,
    TargetGenConfig,
    validate_seed_for_config,
)
from lib.targets.evaluation import evaluate_pool
from lib.targets.quality import (
    RenderSpec,
    SynthRenderer,
    assess_preset,
    validate_active_set,
)
from lib.targets.selection import select_targets, summarize_pool

def compute_mrstft_diagnostics(
    audios: list[np.ndarray],
    spec: RenderSpec,
) -> dict[str, Any]:
    """Record MRSTFT reference diagnostics for selected targets only."""
    import auraloss
    import torch

    loss_fn = auraloss.freq.MultiResolutionSTFTLoss(sample_rate=spec.sample_rate)

    def to_tensor(audio: np.ndarray) -> torch.Tensor:
        array = np.ascontiguousarray(audio, dtype=np.float32)
        return torch.from_numpy(array).view(1, 1, -1)

    silence = torch.zeros((1, 1, spec.sample_count), dtype=torch.float32)
    tensors = [to_tensor(audio) for audio in audios]
    silence_to_target: list[float] = []
    pairwise = [[0.0 for _ in audios] for _ in audios]
    with torch.no_grad():
        for target in tensors:
            silence_to_target.append(float(loss_fn(silence, target).item()))
        for i in range(len(tensors)):
            for j in range(i + 1, len(tensors)):
                forward = float(loss_fn(tensors[i], tensors[j]).item())
                backward = float(loss_fn(tensors[j], tensors[i]).item())
                symmetric = 0.5 * (forward + backward)
                pairwise[i][j] = symmetric
                pairwise[j][i] = symmetric
    return {
        "mr_stft_silence_to_target": silence_to_target,
        "mr_stft_symmetric_pairwise": pairwise,
    }


def load_target_manifest(
    out_dir: str | os.PathLike[str],
    *,
    check_compatibility: bool = True,
) -> dict[str, Any]:
    """Load a suite manifest and optionally verify fixed render/base settings."""
    manifest_path = Path(out_dir) / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("schema_version") != 1:
        raise ValueError(
            f"unsupported target manifest schema version: "
            f"{manifest.get('schema_version')!r}"
        )
    if check_compatibility:
        expected_spec = asdict(RenderSpec.from_synth())
        if manifest.get("render_spec") != expected_spec:
            raise ValueError(
                "target suite render settings do not match current Synth "
                f"constants: manifest={manifest.get('render_spec')!r}, "
                f"current={expected_spec!r}"
            )
        expected_hash = base_preset_hash(make_base_preset())
        if manifest.get("base_preset_sha256") != expected_hash:
            raise ValueError(
                "target suite base preset does not match current "
                "make_base_preset(); regenerate or revalidate targets"
            )
    return manifest


def _write_wav_pcm16(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    samples = np.asarray(audio, dtype=np.float64)
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())


def _validate_generation_args(
    master_seed: int,
    workers: int,
    out_dir: Path | None,
) -> None:
    if (
        isinstance(master_seed, (bool, np.bool_))
        or not isinstance(master_seed, (int, np.integer))
        or int(master_seed) < 0
    ):
        raise ValueError("master_seed must be a non-negative integer")
    if (
        isinstance(workers, (bool, np.bool_))
        or not isinstance(workers, (int, np.integer))
        or int(workers) <= 0
    ):
        raise ValueError("workers must be a positive integer")
    if out_dir is not None and out_dir.exists():
        raise FileExistsError(f"output path already exists: {out_dir}")


def generate_target_suite(
    master_seed: int,
    config: TargetGenConfig | None = None,
    out_dir: str | os.PathLike[str] | None = None,
    *,
    workers: int = 1,
    include_mrstft_diagnostics: bool = True,
) -> dict[str, Any]:
    """Generate all v1min targets and optionally write artifacts atomically."""
    if config is None:
        config = TargetGenConfig()
    seed = validate_seed_for_config(master_seed, config.config_version)
    output_path = Path(out_dir) if out_dir is not None else None
    _validate_generation_args(seed, workers, output_path)

    base = make_base_preset()
    spec = RenderSpec.from_synth()
    renderer = SynthRenderer()
    if renderer.spec != spec:
        raise RuntimeError("renderer and analysis render specs differ")
    for active in config.active_sets:
        validate_active_set(active)

    temp_root: Path | None = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_root = Path(
            tempfile.mkdtemp(
                prefix=f".{output_path.name}.tmp-",
                dir=str(output_path.parent),
            )
        )
        audio_dir = temp_root / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
    else:
        audio_dir = None

    try:
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "generator_config": config.to_dict(),
            "master_seed": int(seed),
            "base_preset_sha256": base_preset_hash(base),
            "render_spec": asdict(spec),
            "unlocking_order_proposal": [
                op + 1 for op in config.unlocking_order_zero_based
            ],
            "unlocking_order_zero_based": list(config.unlocking_order_zero_based),
            "gate_set": config.quality.to_dict(),
            "reserved_pilot_seeds": list(RESERVED_PILOT_SEEDS),
            "tests": [],
        }
        pool_summary: dict[str, Any] = {}
        pool_candidates: dict[str, Any] = {}
        npz_arrays: dict[str, np.ndarray] = {}

        for test_number, raw_active in enumerate(config.active_sets, start=1):
            active = validate_active_set(raw_active)
            test_label = f"test_{test_number:02d}"
            outcomes = evaluate_pool(seed, active, config, int(workers))
            selected, n_unique = select_targets(outcomes, active, config)
            summary = summarize_pool(outcomes, selected, config, n_unique)
            pool_summary[test_label] = summary
            selected_indices = {item.candidate_index for item in selected}
            pool_candidates[test_label] = [
                item.audit_dict(
                    selected=item.candidate_index in selected_indices
                )
                for item in outcomes
            ]

            space = ParamSpace.for_operators(base, active)
            if space.n_params != 12 * len(active):
                raise RuntimeError("unexpected ParamSpace size")

            canonical_targets: list[dict[str, Any]] = []
            target_genomes: list[np.ndarray] = []
            target_preset_arrays: list[np.ndarray] = []
            target_audios: list[np.ndarray] = []

            for target_index, outcome in enumerate(selected):
                if outcome.genome is None:
                    raise RuntimeError("selected target has no genome")
                genome = np.asarray(outcome.genome, dtype=np.float32)
                if genome.shape != (space.n_params,):
                    raise RuntimeError("selected target genome has wrong shape")
                preset = space.decode(genome)
                reencoded = space.encode(preset)
                if not np.array_equal(reencoded, genome):
                    raise RuntimeError(
                        "target genome failed exact encode/decode round-trip"
                    )

                audio = np.asarray(renderer.render(preset), dtype=np.float32)
                audio_repeat = np.asarray(
                    renderer.render(preset), dtype=np.float32
                )
                if not np.array_equal(audio, audio_repeat):
                    raise RuntimeError(
                        "repeated target render is not bit-identical"
                    )
                audio_hash = hashlib.sha256(
                    np.ascontiguousarray(audio, dtype=np.float32).tobytes(
                        order="C"
                    )
                ).hexdigest()
                if audio_hash != outcome.audio_sha256:
                    raise RuntimeError(
                        "selected target audio hash differs from pool audio hash"
                    )

                assessment = assess_preset(
                    renderer, preset, active, spec, config.quality
                )
                if not assessment.passed:
                    raise RuntimeError(
                        "selected target failed canonical re-validation: "
                        f"{assessment.failures}"
                    )

                target_genomes.append(genome)
                target_preset_arrays.append(
                    np.asarray(preset.to_array(), dtype=np.float32)
                )
                target_audios.append(audio)

                if audio_dir is not None:
                    stem = f"{test_label}_target_{target_index:02d}"
                    np.save(audio_dir / f"{stem}.npy", audio)
                    _write_wav_pcm16(
                        audio_dir / f"{stem}.wav", audio, spec.sample_rate
                    )

                canonical_targets.append(
                    {
                        "target_index": target_index,
                        "source_candidate_index": int(
                            outcome.candidate_index
                        ),
                        "genome": [float(v) for v in genome],
                        "preset_array": [
                            float(v) for v in preset.to_array()
                        ],
                        "native_key": [int(v) for v in outcome.native_key],
                        "audio_sha256": audio_hash,
                        "metrics": assessment.to_dict(),
                    }
                )

            diagnostics: dict[str, Any] | None = None
            if include_mrstft_diagnostics:
                diagnostics = compute_mrstft_diagnostics(target_audios, spec)
                for index, value in enumerate(
                    diagnostics["mr_stft_silence_to_target"]
                ):
                    canonical_targets[index]["mr_stft_silence_to_target"] = float(
                        value
                    )

            genome_array = np.stack(target_genomes, axis=0).astype(np.float32)
            preset_array = np.stack(target_preset_arrays, axis=0).astype(np.float32)
            npz_arrays[f"{test_label}_genomes"] = genome_array
            npz_arrays[f"{test_label}_preset_arrays"] = preset_array

            test_record: dict[str, Any] = {
                "test_number": test_number,
                "label": test_label,
                "active_ops_zero_based": list(active),
                "active_ops_proposal": [op + 1 for op in active],
                "n_params": int(space.n_params),
                "pool_size": int(config.pool_size),
                "n_passed": int(summary["n_passed"]),
                "n_unique_passed": int(n_unique),
                "failure_counts": summary["failure_counts"],
                "targets": canonical_targets,
                "mr_stft_symmetric_pairwise": (
                    diagnostics["mr_stft_symmetric_pairwise"]
                    if diagnostics is not None
                    else None
                ),
            }
            manifest["tests"].append(test_record)

        if temp_root is not None:
            with (temp_root / "targets.npz").open("wb") as handle:
                np.savez_compressed(handle, **npz_arrays)
            with (temp_root / "pool_summary.json").open(
                "w", encoding="utf-8"
            ) as handle:
                json.dump(pool_summary, handle, indent=2)
            with (temp_root / "pool_candidates.json").open(
                "w", encoding="utf-8"
            ) as handle:
                json.dump(pool_candidates, handle, indent=2)
            with (temp_root / "manifest.json").open(
                "w", encoding="utf-8"
            ) as handle:
                json.dump(manifest, handle, indent=2)
            os.rename(temp_root, output_path)
            temp_root = None

        return manifest
    finally:
        if temp_root is not None:
            shutil.rmtree(temp_root, ignore_errors=True)
