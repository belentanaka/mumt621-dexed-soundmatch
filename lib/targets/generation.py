"""Uniform-range target generation, manifests, and schema-v2 artifacts."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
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

from lib.core.base_preset import base_preset_hash, make_base_preset
from lib.core.param_space import ParamSpace
from lib.core.synth import Synth
from lib.targets.config import (
    RESERVED_PILOT_SEEDS,
    GateConfig,
    TargetGenConfig,
    validate_active_set,
    validate_seed_for_config,
)
from lib.targets.sampling import (
    candidate_rng,
    native_key,
    sample_native_preset,
)


class TargetGenerationError(RuntimeError):
    """Raised when candidates cannot supply the requested valid targets."""


@dataclass(frozen=True)
class RenderSpec:
    """Fixed render settings copied from ``Synth`` constants."""

    sample_rate: int
    midi_note: int
    velocity: int
    note_duration: float
    render_duration: float

    @classmethod
    def from_synth(cls) -> "RenderSpec":
        return cls(
            sample_rate=Synth.SAMPLE_RATE,
            midi_note=Synth.MIDI_NOTE,
            velocity=Synth.VELOCITY,
            note_duration=Synth.NOTE_DURATION,
            render_duration=Synth.RENDER_DURATION,
        )

    @property
    def note_samples(self) -> int:
        return int(self.sample_rate * self.note_duration)

    @property
    def sample_count(self) -> int:
        return int(self.sample_rate * self.render_duration)


def assess_audio(
    audio: np.ndarray,
    spec: RenderSpec,
    gate: GateConfig,
) -> tuple[tuple[str, ...], dict[str, float] | None]:
    """Apply the finite/peak/held-note-RMS gate to one render."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 1 or len(x) != spec.sample_count:
        raise ValueError(
            f"expected one-dimensional audio of length {spec.sample_count}, "
            f"got shape {x.shape}"
        )
    if not np.all(np.isfinite(x)):
        return ("nonfinite",), None

    peak = float(np.max(np.abs(x))) if x.size else 0.0
    note = x[: spec.note_samples]
    note_rms = float(np.sqrt(np.mean(note**2))) if note.size else 0.0
    failures: list[str] = []
    if peak < float(gate.peak_min):
        failures.append("peak_low")
    if peak > float(gate.peak_max):
        failures.append("peak_high")
    if note_rms < float(gate.note_rms_min):
        failures.append("note_rms_low")
    return tuple(failures), {"peak": peak, "note_rms": note_rms}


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
    if manifest.get("schema_version") not in (1, 2):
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
    out_dir: Path | None,
) -> None:
    if (
        isinstance(master_seed, (bool, np.bool_))
        or not isinstance(master_seed, (int, np.integer))
        or int(master_seed) < 0
    ):
        raise ValueError("master_seed must be a non-negative integer")
    if out_dir is not None and out_dir.exists():
        raise FileExistsError(f"output path already exists: {out_dir}")


def generate_target_suite(
    master_seed: int,
    config: TargetGenConfig | None = None,
    out_dir: str | os.PathLike[str] | None = None,
    *,
    include_mrstft_diagnostics: bool = True,
) -> dict[str, Any]:
    """Generate uniform-range targets and optionally write artifacts atomically."""
    if config is None:
        config = TargetGenConfig()
    seed = validate_seed_for_config(master_seed, config.config_version)
    output_path = Path(out_dir) if out_dir is not None else None
    _validate_generation_args(seed, output_path)

    base = make_base_preset()
    spec = RenderSpec.from_synth()
    synth = Synth()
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
            "schema_version": 2,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "generator_config": config.to_dict(),
            "master_seed": int(seed),
            "base_preset_sha256": base_preset_hash(base),
            "render_spec": asdict(spec),
            "gate_set": config.gate.to_dict(),
            "reserved_pilot_seeds": list(RESERVED_PILOT_SEEDS),
            "tests": [],
        }
        npz_arrays: dict[str, np.ndarray] = {}

        for active in config.active_sets:
            label = f"test_{len(active):02d}"
            space = ParamSpace.for_operators(base, active)
            if space.n_params != 12 * len(active):
                raise RuntimeError("unexpected ParamSpace size")

            selected: list[dict[str, Any]] = []
            seen_keys: set[tuple[int, ...]] = set()
            failure_counts: Counter[str] = Counter()
            index = 0
            evaluated = 0
            while len(selected) < config.n_per_test:
                if index >= config.max_candidates:
                    raise TargetGenerationError(
                        f"only {len(selected)} of {config.n_per_test} valid unique "
                        f"targets for active set {active} after {evaluated} "
                        "candidates"
                    )
                candidate_index = index
                index += 1
                evaluated = index

                rng = candidate_rng(seed, active, candidate_index)
                sampled = sample_native_preset(active, rng, config.ranges)
                genome = space.encode(sampled).astype(np.float32, copy=False)
                preset = space.decode(genome)
                if not np.array_equal(space.encode(preset), genome):
                    raise RuntimeError(
                        "target genome failed exact encode/decode round-trip"
                    )

                synth.load_preset(preset)
                audio = np.asarray(synth.render(), dtype=np.float32)
                failures, metrics = assess_audio(audio, spec, config.gate)
                if failures:
                    for failure in failures:
                        failure_counts[failure] += 1
                    continue

                key = native_key(preset, active)
                if key in seen_keys:
                    failure_counts["duplicate"] += 1
                    continue

                synth.load_preset(preset)
                audio_repeat = np.asarray(synth.render(), dtype=np.float32)
                if not np.array_equal(audio, audio_repeat):
                    raise RuntimeError(
                        "repeated target render is not bit-identical"
                    )

                seen_keys.add(key)
                selected.append(
                    {
                        "source_candidate_index": candidate_index,
                        "genome": genome,
                        "preset": preset,
                        "native_key": key,
                        "audio": audio,
                        "metrics": metrics,
                    }
                )

            canonical_targets: list[dict[str, Any]] = []
            target_genomes: list[np.ndarray] = []
            target_preset_arrays: list[np.ndarray] = []
            target_audios: list[np.ndarray] = []
            for target_index, item in enumerate(selected):
                genome = np.asarray(item["genome"], dtype=np.float32)
                preset = item["preset"]
                audio = np.asarray(item["audio"], dtype=np.float32)
                if audio.shape != (spec.sample_count,):
                    raise RuntimeError("selected target audio has wrong shape")
                audio_hash = hashlib.sha256(
                    np.ascontiguousarray(audio, dtype=np.float32).tobytes(
                        order="C"
                    )
                ).hexdigest()

                target_genomes.append(genome)
                target_preset_arrays.append(
                    np.asarray(preset.to_array(), dtype=np.float32)
                )
                target_audios.append(audio)

                if audio_dir is not None:
                    stem = f"{label}_target_{target_index:02d}"
                    np.save(audio_dir / f"{stem}.npy", audio)
                    _write_wav_pcm16(
                        audio_dir / f"{stem}.wav", audio, spec.sample_rate
                    )

                canonical_targets.append(
                    {
                        "target_index": target_index,
                        "source_candidate_index": int(
                            item["source_candidate_index"]
                        ),
                        "genome": [float(v) for v in genome],
                        "preset_array": [
                            float(v) for v in preset.to_array()
                        ],
                        "native_key": [int(v) for v in item["native_key"]],
                        "audio_sha256": audio_hash,
                        "metrics": {
                            **item["metrics"],
                            "passed": True,
                            "failures": [],
                        },
                    }
                )

            diagnostics: dict[str, Any] | None = None
            if include_mrstft_diagnostics:
                diagnostics = compute_mrstft_diagnostics(target_audios, spec)
                for target_index, value in enumerate(
                    diagnostics["mr_stft_silence_to_target"]
                ):
                    canonical_targets[target_index][
                        "mr_stft_silence_to_target"
                    ] = float(value)

            npz_arrays[f"{label}_genomes"] = np.stack(
                target_genomes, axis=0
            ).astype(np.float32)
            npz_arrays[f"{label}_preset_arrays"] = np.stack(
                target_preset_arrays, axis=0
            ).astype(np.float32)

            manifest["tests"].append(
                {
                    "test_number": int(len(active)),
                    "label": label,
                    "active_ops_zero_based": list(active),
                    "active_ops_proposal": [op + 1 for op in active],
                    "n_params": int(space.n_params),
                    "n_selected": len(selected),
                    "n_passed": len(selected),
                    "n_candidates_evaluated": int(evaluated),
                    "failure_counts": dict(sorted(failure_counts.items())),
                    "targets": canonical_targets,
                    "mr_stft_symmetric_pairwise": (
                        diagnostics["mr_stft_symmetric_pairwise"]
                        if diagnostics is not None
                        else None
                    ),
                }
            )

        if temp_root is not None:
            with (temp_root / "targets.npz").open("wb") as handle:
                np.savez_compressed(handle, **npz_arrays)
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
