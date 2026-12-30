"""Render listening audio for the completed main-study run artifacts."""

from __future__ import annotations

from dataclasses import asdict
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
import wave

import numpy as np

from lib.core.base_preset import make_base_preset
from lib.core.param_space import ParamSpace
from lib.core.synth import Synth
from lib.evaluation.evaluator import MRSTFTLossSpec, build_mrstft_loss
from lib.experiment.campaign import load_campaign_result
from lib.experiment.spec import CampaignSpec
from lib.experiment.store import (
    load_campaign_spec,
    read_run,
)
from lib.experiment.targets import ResolvedTarget, TargetSuite
from lib.main_study.campaign import build_main_campaign
from lib.main_study.protocol import MainProtocol
from lib.targets.generation import RenderSpec

AUDIO_SCHEMA_VERSION = 1
DEFAULT_AUDITION_PEAK = 0.8
DEFAULT_LOSS_ATOL = 1e-3


def peak_normalize(audio: np.ndarray, target_peak: float) -> np.ndarray:
    """Return a copy of ``audio`` scaled so its absolute peak is ``target_peak``."""
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("audio must be non-empty and one-dimensional")
    if not np.all(np.isfinite(samples)):
        raise ValueError("audio contains non-finite samples")
    if not np.isfinite(target_peak) or target_peak <= 0.0:
        raise ValueError("target_peak must be finite and positive")
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak == 0.0:
        return np.zeros_like(samples, dtype=np.float32)
    return np.asarray(
        samples * np.float32(target_peak / peak), dtype=np.float32
    )


def write_wav_pcm16(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write one mono channel of float audio to 16-bit PCM WAV."""
    samples = np.asarray(audio, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("audio must be non-empty and one-dimensional")
    if not np.all(np.isfinite(samples)):
        raise ValueError("audio contains non-finite samples")
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())


def render_best_genome(
    genome: np.ndarray,
    active_ops: tuple[int, ...],
    synth: Synth | None = None,
) -> np.ndarray:
    """Decode one normalized genome and render it with the frozen Synth path."""
    space = ParamSpace.for_operators(make_base_preset(), active_ops)
    preset = space.decode(genome)
    renderer = Synth() if synth is None else synth
    renderer.load_preset(preset)
    audio = np.ascontiguousarray(renderer.render(), dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError(f"rendered audio has invalid shape {audio.shape}")
    if not np.all(np.isfinite(audio)):
        raise ValueError("rendered audio contains non-finite samples")
    expected_samples = int(round(Synth.SAMPLE_RATE * Synth.RENDER_DURATION))
    if audio.size != expected_samples:
        raise ValueError(
            f"rendered audio has {audio.size} samples; expected {expected_samples}"
        )
    return audio


def _save_audio_pair(
    directory: Path,
    stem: str,
    audio: np.ndarray,
) -> tuple[str, str]:
    wav_name = f"{stem}.wav"
    npy_name = f"{stem}.npy"
    write_wav_pcm16(directory / wav_name, audio, Synth.SAMPLE_RATE)
    np.save(directory / npy_name, np.asarray(audio, dtype=np.float32))
    return wav_name, npy_name


def _target_stem(test_idx: int, target_idx: int) -> str:
    return f"test_{test_idx:02d}_target_{target_idx:02d}"


def _render_campaign_audio(
    spec: CampaignSpec,
    suite: TargetSuite,
    results_dir: Path,
    output_dir: Path,
    *,
    protocol_digest: str | None = None,
    audition_peak: float | None = DEFAULT_AUDITION_PEAK,
    verify_loss: bool = True,
    loss_atol: float = DEFAULT_LOSS_ATOL,
) -> dict[str, Any]:
    results_dir = Path(results_dir)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(
            f"output directory already exists; choose a fresh directory: {output_dir}"
        )
    if not results_dir.is_dir():
        raise FileNotFoundError(f"results directory not found: {results_dir}")

    render_spec = RenderSpec.from_synth()
    target_refs = sorted(
        {run.target for run in spec.runs},
        key=lambda ref: (ref.test_idx, ref.target_idx),
    )
    if verify_loss:
        loss_fn = build_mrstft_loss(MRSTFTLossSpec(), "cpu")
        import torch

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent)
    )
    try:
        audio_dir = temp_dir / "audio"
        targets_dir = temp_dir / "targets"
        audio_dir.mkdir()
        targets_dir.mkdir()
        audition_dir = None
        if audition_peak is not None:
            audition_dir = temp_dir / "audition"
            audition_dir.mkdir()

        resolved_targets: dict[tuple[int, int], ResolvedTarget] = {}
        target_tensors: dict[tuple[int, int], Any] = {}
        target_rows: dict[tuple[int, int], dict[str, str]] = {}
        for ref in target_refs:
            target = suite.resolve(ref)
            key = (ref.test_idx, ref.target_idx)
            resolved_targets[key] = target
            if target.audio.shape != (render_spec.sample_count,):
                raise ValueError(
                    f"target {key} audio has shape {target.audio.shape}; "
                    f"expected ({render_spec.sample_count},)"
                )
            stem = _target_stem(ref.test_idx, ref.target_idx)
            _, npy_name = _save_audio_pair(targets_dir, stem, target.audio)
            target_row = {
                "target_npy": f"targets/{npy_name}",
                "target_wav": f"targets/{stem}.wav",
            }
            if audition_dir is not None:
                normalized = peak_normalize(target.audio, audition_peak)
                _, audition_npy = _save_audio_pair(
                    audition_dir, stem, normalized
                )
                target_row["target_audition_wav"] = f"audition/{stem}.wav"
                target_row["target_audition_npy"] = (
                    f"audition/{audition_npy}"
                )
            else:
                target_row["target_audition_wav"] = ""
                target_row["target_audition_npy"] = ""
            target_rows[key] = target_row
            if verify_loss:
                target_tensors[key] = torch.from_numpy(
                    np.ascontiguousarray(target.audio, dtype=np.float32)
                ).view(1, 1, -1)

        synth = Synth()
        rows: list[dict[str, Any]] = []
        max_loss_diff = 0.0
        for run_spec in spec.runs:
            run_dir = results_dir / "runs" / run_spec.run_id
            result, _ = read_run(run_dir)
            if result.spec.to_dict() != run_spec.to_dict():
                raise ValueError(
                    f"stored run specification mismatch: {run_dir}"
                )
            key = (run_spec.target.test_idx, run_spec.target.target_idx)
            target = resolved_targets[key]
            audio = render_best_genome(
                result.best_genome,
                suite.active_ops(run_spec.target.test_idx),
                synth,
            )
            if audio.shape != target.audio.shape:
                raise ValueError(
                    f"rendered audio shape {audio.shape} does not match "
                    f"target audio shape {target.audio.shape} for {run_spec.run_id}"
                )

            peak = float(np.max(np.abs(audio)))
            rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
            clipped = int(np.count_nonzero(np.abs(audio) > 1.0))
            rendered_loss: float | None = None
            loss_abs_diff: float | None = None
            if verify_loss:
                candidate = torch.from_numpy(
                    np.ascontiguousarray(audio, dtype=np.float32)
                ).view(1, 1, -1)
                with torch.no_grad():
                    rendered_loss = float(
                        loss_fn(candidate, target_tensors[key]).item()
                    )
                loss_abs_diff = abs(rendered_loss - float(result.best_fitness))
                max_loss_diff = max(max_loss_diff, loss_abs_diff)
                if loss_abs_diff > loss_atol:
                    raise ValueError(
                        f"re-rendered loss mismatch for {run_spec.run_id}: "
                        f"rendered={rendered_loss!r}, "
                        f"stored={result.best_fitness!r}, diff={loss_abs_diff!r}"
                    )

            wav_name, npy_name = _save_audio_pair(
                audio_dir, run_spec.run_id, audio
            )
            if audition_dir is not None:
                normalized = peak_normalize(audio, audition_peak)
                audition_wav, audition_npy = _save_audio_pair(
                    audition_dir, run_spec.run_id, normalized
                )
                audition_wav_path = f"audition/{audition_wav}"
                audition_npy_path = f"audition/{audition_npy}"
            else:
                audition_wav_path = ""
                audition_npy_path = ""

            target_row = target_rows[key]
            rows.append(
                {
                    "run_id": run_spec.run_id,
                    "method": run_spec.config_id,
                    "test_number": run_spec.target.test_idx,
                    "target_idx": run_spec.target.target_idx,
                    "rep_idx": int(run_spec.seed_entropy[-1]),
                    "active_ops_zero_based": ";".join(
                        str(op)
                        for op in suite.active_ops(run_spec.target.test_idx)
                    ),
                    "n_genes": int(result.best_genome.size),
                    "best_fitness": float(result.best_fitness),
                    "rendered_loss": "" if rendered_loss is None else rendered_loss,
                    "loss_abs_diff": "" if loss_abs_diff is None else loss_abs_diff,
                    "peak": peak,
                    "rms": rms,
                    "clipped_samples": clipped,
                    "n_samples": int(audio.size),
                    "sample_rate": int(render_spec.sample_rate),
                    "wav": f"audio/{wav_name}",
                    "npy": f"audio/{npy_name}",
                    "audition_wav": audition_wav_path,
                    "audition_npy": audition_npy_path,
                    "target_wav": target_row["target_wav"],
                    "target_audition_wav": target_row["target_audition_wav"],
                    "genome_sha256": hashlib.sha256(
                        np.ascontiguousarray(
                            result.best_genome, dtype=np.float64
                        ).tobytes(order="C")
                    ).hexdigest(),
                }
            )

        fieldnames = list(rows[0].keys())
        with (temp_dir / "metadata.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        manifest = {
            "schema_version": AUDIO_SCHEMA_VERSION,
            "source_results_dir": str(results_dir),
            "protocol_digest": protocol_digest,
            "campaign_id": spec.campaign_id,
            "campaign_spec_digest": spec.digest,
            "target_suite_dir": str(spec.target_suite_dir),
            "target_suite_digest": suite.digest,
            "render_spec": asdict(render_spec),
            "audition_peak": audition_peak,
            "n_runs": len(rows),
            "n_targets": len(target_refs),
            "loss_check": {
                "enabled": bool(verify_loss),
                "atol": loss_atol if verify_loss else None,
                "max_abs_diff": max_loss_diff if verify_loss else None,
            },
        }
        (temp_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        readme = (
            "Main-study best-genome audio renders\n"
            "\n"
            "Generated from the stored best_genome of each completed main run,\n"
            "decoded with the fixed base preset and rendered with the same Synth\n"
            f"settings used for scoring ({render_spec.sample_rate} Hz, MIDI "
            f"{render_spec.midi_note}, velocity {render_spec.velocity},\n"
            f"{render_spec.note_duration} s note, "
            f"{render_spec.render_duration} s total).\n"
            "\n"
            "Folders:\n"
            "- audio/ : raw best-genome renders ({run_id}.wav PCM16 and .npy float32).\n"
            "- targets/ : target audio reference ({target_stem}.wav and .npy).\n"
        )
        if audition_peak is not None:
            readme += (
                "- audition/ : peak-normalized copies (peak "
                f"{float(audition_peak):.2f}) for easier listening.\n"
            )
        readme += (
            "\nmetadata.csv links each run to its target audio and records peak,\n"
            "RMS, clipping count, and the re-rendered MRSTFT loss check.\n"
            "The raw WAVs are PCM16 and may clip if a best genome exceeds full\n"
            "scale; the .npy files preserve float32 samples.\n"
        )
        (temp_dir / "README.txt").write_text(readme, encoding="utf-8")
        os.rename(temp_dir, output_dir)
        return manifest
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


def render_main_audio_artifacts(
    results_dir: str | Path,
    output_dir: str | Path,
    protocol: MainProtocol,
    *,
    audition_peak: float | None = DEFAULT_AUDITION_PEAK,
    verify_loss: bool = True,
    loss_atol: float = DEFAULT_LOSS_ATOL,
) -> dict[str, Any]:
    """Validate the frozen main campaign and render its best genomes to audio."""
    results_path = Path(results_dir)
    if results_path.resolve() != Path(protocol.output_dir).resolve():
        raise ValueError(
            "results directory does not match the frozen main protocol output_dir"
        )
    if audition_peak is not None and (
        not np.isfinite(audition_peak) or audition_peak <= 0.0
    ):
        raise ValueError("audition_peak must be None or a positive finite number")
    if not np.isfinite(loss_atol) or loss_atol < 0.0:
        raise ValueError("loss_atol must be finite and non-negative")

    load_campaign_result(results_path)
    expected_spec = build_main_campaign(protocol)
    stored_spec = load_campaign_spec(results_path)
    if stored_spec.digest != expected_spec.digest:
        raise ValueError(
            "stored campaign specification does not match the frozen main protocol"
        )
    suite = TargetSuite.load(protocol.target_suite_dir)
    if suite.digest != protocol.target_suite_digest:
        raise ValueError("target suite digest does not match the main protocol")
    return _render_campaign_audio(
        expected_spec,
        suite,
        results_path,
        Path(output_dir),
        protocol_digest=protocol.digest,
        audition_peak=audition_peak,
        verify_loss=verify_loss,
        loss_atol=loss_atol,
    )


__all__ = [
    "AUDIO_SCHEMA_VERSION",
    "DEFAULT_AUDITION_PEAK",
    "peak_normalize",
    "render_best_genome",
    "render_main_audio_artifacts",
    "write_wav_pcm16",
]
