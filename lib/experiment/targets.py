"""Resolve targets from the existing target-suite artifact format."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from lib.experiment.spec import TargetRef, canonical_json_bytes
from lib.targets.generation import load_target_manifest


def _hash_file(hasher: "hashlib._Hash", path: Path, label: str) -> None:
    hasher.update(label.encode("utf-8"))
    hasher.update(b"\0")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    hasher.update(b"\0")


def target_suite_digest(suite_dir: str | Path) -> str:
    """Hash the manifest, target arrays, and audio arrays used by a suite."""
    root = Path(suite_dir).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"target manifest not found: {manifest_path}")
    manifest = load_target_manifest(root)
    stable_manifest = {
        key: value
        for key, value in manifest.items()
        if key != "generated_at_utc"
    }
    hasher = hashlib.sha256()
    hasher.update(b"manifest.json\0")
    hasher.update(canonical_json_bytes(stable_manifest))
    hasher.update(b"\0")
    targets_path = root / "targets.npz"
    if not targets_path.is_file():
        raise FileNotFoundError(f"target arrays not found: {targets_path}")
    _hash_file(hasher, targets_path, "targets.npz")
    audio_files = sorted((root / "audio").glob("*.npy"))
    if not audio_files:
        raise FileNotFoundError(f"no target audio arrays found under {root / 'audio'}")
    for path in audio_files:
        _hash_file(hasher, path, str(path.relative_to(root)))
    return hasher.hexdigest()


@dataclass(frozen=True)
class ResolvedTarget:
    ref: TargetRef
    active_ops: tuple[int, ...]
    audio: np.ndarray
    audio_sha256: str


@dataclass
class TargetSuite:
    root: Path
    manifest: dict[str, Any]
    digest: str
    _tests: dict[int, dict[str, Any]]

    @classmethod
    def load(cls, suite_dir: str | Path) -> "TargetSuite":
        root = Path(suite_dir)
        manifest = load_target_manifest(root)
        tests: dict[int, dict[str, Any]] = {}
        for test in manifest.get("tests", []):
            test_number = int(test["test_number"])
            if test_number in tests:
                raise ValueError(f"duplicate test number in target manifest: {test_number}")
            tests[test_number] = test
        if not tests:
            raise ValueError("target manifest contains no tests")
        digest = target_suite_digest(root)
        return cls(root=root, manifest=manifest, digest=digest, _tests=tests)

    @property
    def test_numbers(self) -> tuple[int, ...]:
        return tuple(sorted(self._tests))

    def active_ops(self, test_idx: int) -> tuple[int, ...]:
        if test_idx not in self._tests:
            raise ValueError(f"target suite has no test {test_idx}")
        return tuple(int(op) for op in self._tests[test_idx]["active_ops_zero_based"])

    def target_count(self, test_idx: int) -> int:
        if test_idx not in self._tests:
            raise ValueError(f"target suite has no test {test_idx}")
        return len(self._tests[test_idx].get("targets", []))

    def resolve(self, ref: TargetRef) -> ResolvedTarget:
        test = self._tests.get(ref.test_idx)
        if test is None:
            raise ValueError(f"target suite has no test {ref.test_idx}")
        targets = test.get("targets", [])
        if ref.target_idx >= len(targets):
            raise ValueError(
                f"target {ref.target_idx} does not exist for test {ref.test_idx}"
            )
        entry = targets[ref.target_idx]
        label = str(test["label"])
        path = self.root / "audio" / f"{label}_target_{ref.target_idx:02d}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"target audio not found: {path}")
        audio = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
        expected = str(entry["audio_sha256"])
        actual = hashlib.sha256(
            np.ascontiguousarray(audio, dtype=np.float32).tobytes(order="C")
        ).hexdigest()
        if actual != expected:
            raise ValueError(
                f"target audio digest mismatch for test {ref.test_idx} "
                f"target {ref.target_idx}"
            )
        return ResolvedTarget(
            ref=ref,
            active_ops=self.active_ops(ref.test_idx),
            audio=audio,
            audio_sha256=actual,
        )

    def describe(self, ref: TargetRef) -> dict[str, Any]:
        test = self._tests[ref.test_idx]
        entry = test["targets"][ref.target_idx]
        return {
            "test_idx": ref.test_idx,
            "target_idx": ref.target_idx,
            "native_key": entry["native_key"],
            "audio_sha256": entry["audio_sha256"],
        }

