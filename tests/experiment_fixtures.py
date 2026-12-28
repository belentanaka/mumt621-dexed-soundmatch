"""Shared fixtures for experiment runner/analysis unit tests."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from lib.base_preset import base_preset_hash, make_base_preset
from lib.evaluator import MRSTFTLossSpec, build_mrstft_loss
from lib.experiment import native_key_for_preset
from lib.param_space import ParamSpace
from lib.synth import Synth
from lib.target_gen import TargetGenConfig
from lib.target_quality import RenderSpec, validate_active_set


def _target_genome_for(
    active_ops: tuple[int, ...],
    target_idx: int,
    variant: int,
) -> np.ndarray:
    """Audible, distinct per-target genome in normalized gene space."""
    coarse_native = 1 + ((int(target_idx) + 8 * int(variant)) % 16)
    block = np.array(
        [
            0.90,
            0.80,
            0.70,
            0.60,
            0.99,
            0.95,
            0.90,
            0.00,
            0.80,
            coarse_native / 31.0,
            0.00,
            0.50,
        ],
        dtype=np.float64,
    )
    genome = np.tile(block, len(active_ops)).astype(np.float64)
    return genome


def ensure_audible(audio: np.ndarray) -> None:
    if float(np.max(np.abs(audio))) < 1e-3:
        raise RuntimeError("test target audio is silent")


def make_target_suite(
    root: str | Path,
    *,
    name: str = "tiny_suite",
    seed: int = 42,
    variant: int = 0,
    config_version: str = "main-v1",
) -> Path:
    """Create a complete 4-test x 8-target target suite compatible with the runner."""
    suite_dir = Path(root) / name
    if suite_dir.exists():
        shutil.rmtree(suite_dir)
    audio_dir = suite_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    config = TargetGenConfig()
    generator_config = config.to_dict()
    generator_config["config_version"] = config_version
    render_spec = asdict(RenderSpec.from_synth())
    loss_spec = MRSTFTLossSpec()
    loss_fn = build_mrstft_loss(loss_spec, device="cpu")
    synth = Synth()

    tests = []
    for test_idx, active_ops in enumerate(
        ((0,), (0, 1), (0, 1, 2), (0, 1, 2, 3))
    ):
        active = validate_active_set(active_ops)
        space = ParamSpace.for_operators(make_base_preset(), active)
        test_label = f"test_{test_idx + 1:02d}"
        targets = []
        for target_idx in range(8):
            raw_genome = _target_genome_for(active, target_idx, variant)
            preset = space.decode(raw_genome)
            synth.load_preset(preset)
            audio = np.ascontiguousarray(synth.render(), dtype=np.float32)
            ensure_audible(audio)
            genome = np.asarray(space.encode(preset), dtype=np.float32)
            reencoded = np.asarray(space.encode(space.decode(genome)), dtype=np.float32)
            if not np.array_equal(reencoded, genome):
                raise RuntimeError("fixture target genome failed round-trip")
            array_path = audio_dir / f"{test_label}_target_{target_idx:02d}.npy"
            np.save(array_path, audio)
            tensor = torch.from_numpy(audio).view(1, 1, -1)
            silence = torch.zeros_like(tensor)
            with torch.no_grad():
                silence_loss = float(loss_fn(silence, tensor).item())
            targets.append(
                {
                    "target_index": target_idx,
                    "genome": [float(v) for v in genome],
                    "native_key": [
                        int(v) for v in native_key_for_preset(preset, active)
                    ],
                    "mr_stft_silence_to_target": silence_loss,
                }
            )
        tests.append(
            {
                "test_number": test_idx + 1,
                "label": test_label,
                "active_ops_zero_based": list(active),
                "active_ops_proposal": [op + 1 for op in active],
                "n_params": int(space.n_params),
                "targets": targets,
            }
        )

    manifest = {
        "schema_version": 1,
        "generated_at_utc": "2026-01-01T00:00:00+00:00",
        "generator_config": generator_config,
        "master_seed": int(seed),
        "base_preset_sha256": base_preset_hash(make_base_preset()),
        "render_spec": render_spec,
        "unlocking_order_proposal": [1, 2, 3, 4],
        "unlocking_order_zero_based": [0, 1, 2, 3],
        "tests": tests,
    }
    with (suite_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return suite_dir
