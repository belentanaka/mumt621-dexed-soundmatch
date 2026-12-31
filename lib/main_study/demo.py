"""Build the static GitHub Pages demo for the completed main study.

The generated site shows, for each test target, the target audio and the
best/median representative run for GA, CMA-ES, and random search, together
with precomputed spectrograms. All listening audio and spectrograms are
peak-normalized for presentation; reported MRSTFT distances are the raw
experiment values.
"""

from __future__ import annotations

from dataclasses import asdict
import html
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lib.core.synth import Synth
from lib.experiment.campaign import load_campaign_result
from lib.experiment.spec import CampaignSpec, TargetRef
from lib.experiment.store import load_campaign_spec, read_run
from lib.experiment.targets import TargetSuite
from lib.main_study.audio import (
    peak_normalize,
    render_best_genome,
    write_wav_pcm16,
)
from lib.main_study.campaign import build_main_campaign
from lib.main_study.protocol import MainProtocol
from lib.targets.generation import RenderSpec

DEMO_SCHEMA_VERSION = 1
DEFAULT_AUDITION_PEAK = 0.8
METHOD_ORDER = ("ga", "cma", "random")
METHOD_LABELS = {
    "ga": "GA",
    "cma": "CMA-ES",
    "random": "Random search",
}
MODE_ORDER = ("median", "best")
MODE_LABELS = {
    "median": "Median of 5 seeds",
    "best": "Best of 5 seeds",
}
TEST_INFO = {
    2: {
        "label": "T1",
        "title": "T1: one FM pair",
        "detail": "Ops 2 → 1 · 24 genes",
    },
    4: {
        "label": "T2",
        "title": "T2: two FM pairs",
        "detail": "Ops 2 → 1 and 4 → 3 · 48 genes",
    },
}
SPECTROGRAM_FFT_SIZE = 2048
SPECTROGRAM_HOP_SIZE = 512
SPECTROGRAM_DB_FLOOR = -80.0
SPECTROGRAM_DB_CEIL = 0.0
SPECTROGRAM_Y_MIN = 60.0
SPECTROGRAM_Y_MAX = 16000.0
SPECTROGRAM_FIGSIZE = (5.2, 2.0)
SPECTROGRAM_DPI = 130


def select_best_and_median(
    candidates: Iterable[tuple[int, float]],
) -> dict[str, int]:
    """Select the best and median rep index from ``(rep_idx, fitness)`` pairs.

    Runs are ranked by ``(fitness, rep_idx)``, so ties favor the lower rep
    index. ``best`` is the first ranked run and ``median`` is the third ranked
    run for the five main-study seeds (the upper-middle item for even counts).
    """
    pairs = [(int(rep), float(fitness)) for rep, fitness in candidates]
    if not pairs:
        raise ValueError("at least one candidate run is required")
    reps = [rep for rep, _ in pairs]
    if len(set(reps)) != len(reps):
        raise ValueError("candidate rep indices must be unique")
    for _, fitness in pairs:
        if not np.isfinite(fitness):
            raise ValueError("candidate fitness values must be finite")
    ordered = sorted(pairs, key=lambda item: (item[1], item[0]))
    return {
        "best": ordered[0][0],
        "median": ordered[len(ordered) // 2][0],
    }


def compute_spectrogram_db(
    audio: np.ndarray,
    *,
    sample_rate: int = Synth.SAMPLE_RATE,
    n_fft: int = SPECTROGRAM_FFT_SIZE,
    hop: int = SPECTROGRAM_HOP_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return log-frequency-ready STFT magnitudes in dB (freqs, times, db)."""
    samples = np.asarray(audio, dtype=np.float64)
    if samples.ndim != 1 or samples.size < n_fft:
        raise ValueError("audio must be one-dimensional and at least n_fft samples")
    if not np.all(np.isfinite(samples)):
        raise ValueError("audio contains non-finite samples")
    window = np.hanning(n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(samples, n_fft)[::hop]
    spectrum = np.fft.rfft(frames * window, axis=1)
    magnitude = np.abs(spectrum) * (2.0 / float(np.sum(window)))
    floor = 10.0 ** (SPECTROGRAM_DB_FLOOR / 20.0)
    db = 20.0 * np.log10(np.maximum(magnitude, floor))
    db = np.minimum(db, SPECTROGRAM_DB_CEIL)
    times = (np.arange(frames.shape[0]) * hop + n_fft / 2.0) / sample_rate
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    return freqs, times, db.T


def write_spectrogram_png(
    path: Path,
    audio: np.ndarray,
    *,
    sample_rate: int = Synth.SAMPLE_RATE,
) -> None:
    """Write one spectrogram PNG with fixed axes and dB scale."""
    freqs, times, db = compute_spectrogram_db(
        audio, sample_rate=sample_rate
    )
    df = float(freqs[1] - freqs[0])
    freq_edges = np.concatenate(
        ([freqs[0] - df / 2.0], freqs[:-1] + df / 2.0, [freqs[-1] + df / 2.0])
    )
    time_edges = np.linspace(
        0.0, float(Synth.RENDER_DURATION), db.shape[1] + 1
    )
    first_freq = int(np.searchsorted(freqs, SPECTROGRAM_Y_MIN, side="left"))
    fig = plt.figure(figsize=SPECTROGRAM_FIGSIZE, dpi=SPECTROGRAM_DPI)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.pcolormesh(
        time_edges,
        freq_edges[first_freq:],
        db[first_freq:],
        shading="flat",
        cmap="magma",
        vmin=SPECTROGRAM_DB_FLOOR,
        vmax=SPECTROGRAM_DB_CEIL,
        rasterized=True,
    )
    ax.set_yscale("log")
    ax.set_xlim(0.0, float(Synth.RENDER_DURATION))
    ax.set_ylim(SPECTROGRAM_Y_MIN, min(SPECTROGRAM_Y_MAX, sample_rate / 2.0))
    ax.set_axis_off()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=SPECTROGRAM_DPI, format="png", pad_inches=0.0)
    plt.close(fig)


def _fmt_fitness(value: float) -> str:
    return f"{float(value):.3f}"


def _save_clip(
    asset_root: Path,
    relative_dir: Path,
    stem: str,
    raw_audio: np.ndarray,
    *,
    audition_peak: float,
) -> dict[str, Any]:
    normalized = peak_normalize(raw_audio, audition_peak)
    wav_rel = relative_dir / f"{stem}.wav"
    png_rel = relative_dir / f"{stem}.png"
    write_wav_pcm16(asset_root / wav_rel, normalized, Synth.SAMPLE_RATE)
    write_spectrogram_png(asset_root / png_rel, normalized)
    return {
        "audio": wav_rel.as_posix(),
        "spectrogram": png_rel.as_posix(),
        "raw_peak": float(np.max(np.abs(raw_audio))),
        "normalized_peak": float(np.max(np.abs(normalized))),
    }


def _scalar(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _target_column_html(target: dict[str, Any]) -> str:
    alt = f"Spectrogram of target {target['target_idx']}"
    return f"""
      <div class="method-column target-column">
        <div class="column-heading">
          <span class="badge target">Target</span>
        </div>
        <div class="clip-meta">Reference target audio</div>
        <audio controls preload="none" src="{_scalar(target['target_audio'])}"></audio>
        <img class="spectrogram" src="{_scalar(target['target_spectrogram'])}" alt="{_scalar(alt)}" loading="lazy">
      </div>"""


def _method_column_html(
    method: str,
    clips: dict[str, dict[str, Any]],
) -> str:
    label = METHOD_LABELS[method]
    variants = []
    for mode in MODE_ORDER:
        clip = clips[mode]
        mode_label = "Median" if mode == "median" else "Best"
        meta = (
            f"{mode_label} of 5 seeds · rep {clip['rep_idx']} · "
            f"MRSTFT {_fmt_fitness(clip['best_fitness'])}"
        )
        alt = (
            f"Spectrogram of {label} {mode} run for "
            f"target {clip['target_idx']}"
        )
        variants.append(
            f"""
        <div class="variant" data-variant="{mode}">
          <div class="clip-meta" title="{_scalar(clip['run_id'])}">{_scalar(meta)}</div>
          <audio controls preload="none" src="{_scalar(clip['audio'])}"></audio>
          <img class="spectrogram" src="{_scalar(clip['spectrogram'])}" alt="{_scalar(alt)}" loading="lazy">
        </div>"""
        )
    return f"""
      <div class="method-column method-{method}">
        <div class="column-heading">
          <span class="badge {method}">{label}</span>
        </div>
        {"".join(variants)}
      </div>"""


def _target_card_html(target: dict[str, Any]) -> str:
    target_idx = int(target["target_idx"])
    ga_html = _method_column_html("ga", target["methods"]["ga"])
    cma_html = _method_column_html("cma", target["methods"]["cma"])
    random_html = _method_column_html("random", target["methods"]["random"])
    return f"""
      <article class="target-card" id="{_scalar(TEST_INFO[target['test_idx']]['label'].lower())}-target-{target_idx:02d}">
        <div class="card-header">
          <h3>Target {target_idx:02d}</h3>
          <span class="card-id">{_scalar(TEST_INFO[target['test_idx']]['label'])} · target {target_idx}</span>
        </div>
        <div class="compare-grid">
          {_target_column_html(target)}
          {ga_html}
          {cma_html}
        </div>
        <details class="random-details">
          <summary>Random search (RS) baseline</summary>
          <div class="compare-grid random-grid">
            {random_html}
          </div>
        </details>
      </article>"""


def _section_html(condition: dict[str, Any]) -> str:
    info = TEST_INFO[condition["test_idx"]]
    stats = "".join(
        f'<div class="stat"><span class="badge {method}">'
        f'{METHOD_LABELS[method]}</span><strong>'
        f'{_fmt_fitness(condition["summary"][method])}</strong></div>'
        for method in METHOD_ORDER
    )
    cards = "".join(
        _target_card_html(target) for target in condition["targets"]
    )
    return f"""
    <section class="condition-section" id="{_scalar(info['label'].lower())}">
      <div class="section-head">
        <div>
          <span class="condition-chip">{_scalar(info['label'])}</span>
          <h2>{_scalar(info['title'])}</h2>
          <p class="section-detail">{_scalar(info['detail'])} · 8 targets</p>
        </div>
        <div class="stat-row" aria-label="Mean MRSTFT across 40 runs">
          <span class="stat-label">Mean MRSTFT (40 runs, lower is better)</span>
          <div class="stats">{stats}</div>
        </div>
      </div>
      <div class="card-stack">
        {cards}
      </div>
    </section>"""


def _build_index_html(manifest: dict[str, Any]) -> str:
    sections = "".join(
        _section_html(condition) for condition in manifest["conditions"]
    )
    median_note = (
        "Median of 5 seeds: the third-ranked run by final MRSTFT distance "
        "among the five seeds."
    )
    best_note = (
        "Best of 5 seeds: the lowest-distance run among the five seeds."
    )
    paper_link = (
        '<a href="paper.pdf">Report PDF</a>'
        if manifest.get("paper_pdf")
        else ""
    )
    repo_url = "https://github.com/belentanaka/mumt621-dexed-soundmatch"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Dexed FM sound matching — audio examples</title>
  <meta name="description" content="Audio and spectrogram examples from a sound-matching comparison of GA, CMA-ES, and random search on the Dexed FM synthesizer.">
  <link rel="stylesheet" href="style.css">
</head>
<body data-mode="median">
  <header class="hero">
    <div class="hero-inner">
      <p class="eyebrow">MUMT 621 · Audio examples</p>
      <h1>Evolutionary Methods for Sound Matching of Dexed FM Synthesizer Patches</h1>
      <p class="subtitle">Belen Tanaka · McGill University</p>
      <p class="lede">Listen to synthetic Dexed targets alongside the presets found by a genetic algorithm (GA), CMA-ES, and a uniform random search (RS). Each method received 40,000 evaluations per run across 5 seeds.</p>
      <nav class="hero-links" aria-label="Project links">
        {paper_link}
        <a href="{repo_url}">Source code</a>
        <a href="#t1">Jump to T1</a>
        <a href="#t2">Jump to T2</a>
      </nav>
    </div>
  </header>

  <div class="toolbar">
    <div class="toolbar-inner">
      <div class="toggle-block">
        <span class="toggle-label" id="mode-label">Representative run</span>
        <div class="mode-toggle" role="group" aria-labelledby="mode-label">
          <button type="button" class="mode-button active" data-mode="median" aria-pressed="true">Median of 5 seeds</button>
          <button type="button" class="mode-button" data-mode="best" aria-pressed="false">Best of 5 seeds</button>
        </div>
      </div>
      <p class="mode-note" aria-live="polite">
        <span data-for="median">{median_note}</span>
        <span data-for="best">{best_note}</span>
      </p>
    </div>
  </div>

  <main>
    <p class="warning-note" role="note"><strong>Audio warning:</strong> Some audio examples may be loud or harsh. Please start with your volume low before listening.</p>
    <p class="page-note">Audio and spectrograms are peak-normalized to 0.8 for comfortable listening and visualization; the MRSTFT values shown are computed on the raw experiment renders (lower is better). Random search is available in the collapsed baseline row under each target. Spectrograms use a fixed 60 Hz–16 kHz log-frequency range and a shared 0 to −80 dB scale.</p>
    {sections}
  </main>

  <footer class="footer">
    <p>Built from the completed 240-run main campaign and frozen protocol digest <code>{_scalar(str(manifest['protocol_digest'])[:16])}…</code>. Target suite digest <code>{_scalar(str(manifest['target_suite_digest'])[:16])}…</code>.</p>
    <p>Selection rule: {median_note} {best_note} Ties are broken by lower seed index.</p>
    <p><a href="paper.pdf">Report PDF</a> · <a href="{repo_url}">GitHub repository</a></p>
  </footer>

  <script src="app.js"></script>
</body>
</html>
"""


STYLE_CSS = """
:root {
  --bg: #f4f6f8;
  --card: #ffffff;
  --ink: #17212b;
  --muted: #5b6773;
  --border: #dce2e8;
  --ga: #0072b2;
  --cma: #009e73;
  --rs: #d55e00;
  --target: #4a5560;
  --navy: #102a43;
  --blue: #1f5d8c;
}

* { box-sizing: border-box; }

html { scroll-behavior: smooth; }

body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.5;
}

a { color: var(--blue); }
a:hover { text-decoration-thickness: 2px; }

.hero {
  background: linear-gradient(135deg, #0d2238 0%, #17446b 60%, #1d6287 100%);
  color: #fff;
  padding: 3.2rem 1.25rem 2.8rem;
}

.hero-inner {
  max-width: 1120px;
  margin: 0 auto;
}

.eyebrow {
  margin: 0 0 0.6rem;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  font-size: 0.78rem;
  font-weight: 700;
  color: #9fd4f0;
}

.hero h1 {
  margin: 0;
  max-width: 950px;
  font-size: clamp(1.8rem, 4vw, 2.7rem);
  line-height: 1.15;
  letter-spacing: -0.02em;
}

.subtitle {
  margin: 0.75rem 0 0;
  color: #d5e7f5;
  font-size: 0.98rem;
}

.lede {
  margin: 1rem 0 0;
  max-width: 800px;
  color: #e7f1f8;
  font-size: 1rem;
}

.hero-links {
  display: flex;
  flex-wrap: wrap;
  gap: 0.55rem;
  margin-top: 1.25rem;
}

.hero-links a {
  display: inline-block;
  padding: 0.42rem 0.75rem;
  border: 1px solid rgba(255, 255, 255, 0.35);
  border-radius: 999px;
  color: #fff;
  text-decoration: none;
  font-size: 0.86rem;
  font-weight: 600;
  background: rgba(255, 255, 255, 0.08);
}

.hero-links a:hover {
  background: rgba(255, 255, 255, 0.18);
}

.toolbar {
  position: sticky;
  top: 0;
  z-index: 20;
  background: rgba(255, 255, 255, 0.96);
  border-bottom: 1px solid var(--border);
  backdrop-filter: blur(8px);
}

.toolbar-inner {
  max-width: 1120px;
  margin: 0 auto;
  padding: 0.7rem 1.25rem;
  display: flex;
  align-items: center;
  gap: 1rem;
  flex-wrap: wrap;
}

.toggle-block {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  flex-wrap: wrap;
}

.toggle-label {
  font-size: 0.8rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
}

.mode-toggle {
  display: inline-flex;
  border: 1px solid #b9c5d0;
  border-radius: 9px;
  overflow: hidden;
  background: #f1f4f7;
}

.mode-button {
  border: 0;
  background: transparent;
  padding: 0.48rem 0.85rem;
  font: inherit;
  font-size: 0.88rem;
  font-weight: 650;
  color: #344454;
  cursor: pointer;
}

.mode-button + .mode-button { border-left: 1px solid #c9d3dc; }

.mode-button:hover { background: #e5edf4; }

.mode-button.active {
  background: var(--blue);
  color: #fff;
}

.mode-button:focus-visible {
  outline: 3px solid #8cc8f0;
  outline-offset: -3px;
}

.mode-note {
  margin: 0;
  color: var(--muted);
  font-size: 0.84rem;
}

body[data-mode="median"] .mode-note [data-for="best"],
body[data-mode="best"] .mode-note [data-for="median"],
body[data-mode="median"] .variant[data-variant="best"],
body[data-mode="best"] .variant[data-variant="median"] {
  display: none;
}

main {
  max-width: 1120px;
  margin: 0 auto;
  padding: 0.4rem 1.25rem 3rem;
}

.warning-note {
  margin: 1.1rem 0 0;
  padding: 0.85rem 1rem;
  border-left: 4px solid #c47f00;
  background: #fff6dd;
  color: #5a3b00;
  border-radius: 0 8px 8px 0;
  font-size: 0.92rem;
}

.page-note {
  margin: 0.75rem 0 0;
  padding: 0.85rem 1rem;
  border-left: 4px solid #2f7fb8;
  background: #eaf4fb;
  color: #233f55;
  border-radius: 0 8px 8px 0;
  font-size: 0.9rem;
}

.condition-section { margin-top: 2.4rem; }

.section-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 1rem;
  flex-wrap: wrap;
  margin-bottom: 1rem;
}

.section-head h2 {
  margin: 0.35rem 0 0;
  font-size: 1.45rem;
  letter-spacing: -0.015em;
}

.condition-chip {
  display: inline-block;
  padding: 0.16rem 0.5rem;
  border-radius: 6px;
  background: var(--navy);
  color: #fff;
  font-size: 0.75rem;
  font-weight: 800;
  letter-spacing: 0.06em;
}

.section-detail {
  margin: 0.25rem 0 0;
  color: var(--muted);
  font-size: 0.88rem;
}

.stat-row { text-align: right; }

.stat-label {
  display: block;
  margin-bottom: 0.3rem;
  color: var(--muted);
  font-size: 0.76rem;
  font-weight: 650;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.stats {
  display: flex;
  gap: 0.45rem;
  flex-wrap: wrap;
  justify-content: flex-end;
}

.stat {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.2rem 0.5rem 0.2rem 0.25rem;
  background: #fff;
  border: 1px solid var(--border);
  border-radius: 8px;
  font-size: 0.86rem;
}

.card-stack {
  display: grid;
  gap: 1.1rem;
}

.target-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1rem 1rem 0.85rem;
  box-shadow: 0 1px 2px rgba(16, 42, 67, 0.04);
}

.card-header {
  display: flex;
  align-items: baseline;
  gap: 0.65rem;
  margin-bottom: 0.75rem;
}

.card-header h3 {
  margin: 0;
  font-size: 1.1rem;
}

.card-id {
  color: var(--muted);
  font-size: 0.8rem;
}

.compare-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.9rem;
  align-items: start;
}

.random-grid {
  grid-template-columns: minmax(0, 360px);
  margin-top: 0.65rem;
}

.method-column {
  min-width: 0;
  padding: 0.65rem;
  border: 1px solid #e3e8ed;
  border-radius: 9px;
  background: #fbfcfd;
}

.column-heading {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 0.35rem;
}

.badge {
  display: inline-block;
  padding: 0.11rem 0.45rem;
  border-radius: 999px;
  color: #fff;
  font-size: 0.73rem;
  font-weight: 800;
  letter-spacing: 0.03em;
  white-space: nowrap;
}

.badge.ga { background: var(--ga); }
.badge.cma { background: var(--cma); }
.badge.random { background: var(--rs); }
.badge.target { background: var(--target); }

.clip-meta {
  min-height: 1.25rem;
  color: var(--muted);
  font-size: 0.76rem;
  font-variant-numeric: tabular-nums;
}

audio {
  display: block;
  width: 100%;
  height: 38px;
  margin: 0.25rem 0 0.45rem;
}

.spectrogram {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 5px;
  border: 1px solid #d4dde5;
  background: #0b0c10;
}

.random-details {
  margin-top: 0.75rem;
  border-top: 1px dashed #cfd8e0;
  padding-top: 0.55rem;
}

.random-details > summary {
  cursor: pointer;
  color: #405062;
  font-size: 0.82rem;
  font-weight: 650;
}

.random-details[open] > summary { margin-bottom: 0.15rem; }

.footer {
  max-width: 1120px;
  margin: 0 auto;
  padding: 0 1.25rem 3rem;
  color: var(--muted);
  font-size: 0.8rem;
}

.footer code {
  font-size: 0.75rem;
  color: #384958;
}

@media (max-width: 850px) {
  .compare-grid { grid-template-columns: 1fr; }
  .random-grid { grid-template-columns: 1fr; }
  .stat-row { text-align: left; }
  .stats { justify-content: flex-start; }
}
"""


APP_JS = """
(function () {
  "use strict";
  const buttons = Array.from(document.querySelectorAll(".mode-button"));

  function setMode(mode) {
    document.body.dataset.mode = mode;
    buttons.forEach(function (button) {
      const active = button.dataset.mode === mode;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", active ? "true" : "false");
    });
    document.querySelectorAll(".variant").forEach(function (variant) {
      if (variant.dataset.variant !== mode) {
        variant.querySelectorAll("audio").forEach(function (audio) {
          audio.pause();
        });
      }
    });
  }

  buttons.forEach(function (button) {
    button.addEventListener("click", function () {
      setMode(button.dataset.mode);
    });
  });
})();
"""


def _validate_results(
    results_dir: Path,
    protocol: MainProtocol,
) -> tuple[CampaignSpec, TargetSuite]:
    if results_dir.resolve() != Path(protocol.output_dir).resolve():
        raise ValueError(
            "results directory does not match the frozen main protocol output_dir"
        )
    load_campaign_result(results_dir)
    expected_spec = build_main_campaign(protocol)
    stored_spec = load_campaign_spec(results_dir)
    if stored_spec.digest != expected_spec.digest:
        raise ValueError(
            "stored campaign specification does not match the frozen main protocol"
        )
    suite = TargetSuite.load(protocol.target_suite_dir)
    if suite.digest != protocol.target_suite_digest:
        raise ValueError("target suite digest does not match the main protocol")
    return expected_spec, suite


def _load_run_results(
    results_dir: Path,
    spec: CampaignSpec,
) -> dict[str, Any]:
    results = {}
    for run_spec in spec.runs:
        run_dir = results_dir / "runs" / run_spec.run_id
        result, _ = read_run(run_dir)
        if result.spec.to_dict() != run_spec.to_dict():
            raise ValueError(f"stored run specification mismatch: {run_dir}")
        results[run_spec.run_id] = result
    return results


def _build_demo_site(
    spec: CampaignSpec,
    suite: TargetSuite,
    results_dir: Path,
    output_dir: Path,
    *,
    protocol_digest: str | None = None,
    audition_peak: float = DEFAULT_AUDITION_PEAK,
) -> dict[str, Any]:
    results_dir = Path(results_dir)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(
            f"output directory already exists; choose a fresh directory: {output_dir}"
        )
    if not np.isfinite(audition_peak) or audition_peak <= 0.0:
        raise ValueError("audition_peak must be a finite positive number")

    results = _load_run_results(results_dir, spec)
    render_spec = RenderSpec.from_synth()
    test_indices = tuple(int(test) for test in suite.test_numbers)

    grouped: dict[tuple[int, int, str], list[tuple[int, Any]]] = {}
    for run_spec in spec.runs:
        key = (
            run_spec.target.test_idx,
            run_spec.target.target_idx,
            run_spec.config_id,
        )
        rep_idx = int(run_spec.seed_entropy[-1])
        grouped.setdefault(key, []).append(
            (rep_idx, results[run_spec.run_id])
        )

    for key, items in grouped.items():
        if len(items) != 5:
            raise ValueError(
                f"expected 5 seeds for {key}, found {len(items)}"
            )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent)
    )
    try:
        asset_root = temp_dir / "assets"
        synth = Synth()
        conditions: list[dict[str, Any]] = []
        summary_out: dict[int, dict[str, float]] = {}

        for test_idx in test_indices:
            target_indices = sorted(
                {
                    run.target.target_idx
                    for run in spec.runs
                    if run.target.test_idx == test_idx
                }
            )
            active_ops = suite.active_ops(test_idx)
            targets_out: list[dict[str, Any]] = []
            method_fitness: dict[str, list[float]] = {
                method: [] for method in METHOD_ORDER
            }

            for target_idx in target_indices:
                target = suite.resolve(TargetRef(test_idx, target_idx))
                relative_dir = (
                    Path("assets")
                    / "audio"
                    / f"test_{test_idx:02d}"
                    / f"target_{target_idx:02d}"
                )
                if target.audio.shape != (render_spec.sample_count,):
                    raise ValueError(
                        f"target {test_idx}/{target_idx} has wrong audio shape"
                    )
                target_clip = _save_clip(
                    temp_dir,
                    relative_dir,
                    "target",
                    target.audio,
                    audition_peak=audition_peak,
                )
                methods_out: dict[str, dict[str, dict[str, Any]]] = {}
                for method in METHOD_ORDER:
                    key = (test_idx, target_idx, method)
                    if key not in grouped:
                        raise ValueError(
                            f"missing method runs for test {test_idx}, "
                            f"target {target_idx}, method {method}"
                        )
                    items = grouped[key]
                    for _, result in items:
                        method_fitness[method].append(
                            float(result.best_fitness)
                        )
                    selection = select_best_and_median(
                        (rep_idx, float(result.best_fitness))
                        for rep_idx, result in items
                    )
                    by_rep = {rep_idx: result for rep_idx, result in items}
                    methods_out[method] = {}
                    for mode in MODE_ORDER:
                        rep_idx = selection[mode]
                        result = by_rep[rep_idx]
                        raw_audio = render_best_genome(
                            result.best_genome, active_ops, synth
                        )
                        clip = _save_clip(
                            temp_dir,
                            relative_dir,
                            f"{method}_{mode}",
                            raw_audio,
                            audition_peak=audition_peak,
                        )
                        methods_out[method][mode] = {
                            "run_id": result.spec.run_id,
                            "method": method,
                            "test_idx": test_idx,
                            "target_idx": target_idx,
                            "rep_idx": rep_idx,
                            "best_fitness": float(result.best_fitness),
                            "raw_peak": clip["raw_peak"],
                            "normalized_peak": clip["normalized_peak"],
                            "audio": clip["audio"],
                            "spectrogram": clip["spectrogram"],
                        }
                targets_out.append(
                    {
                        "test_idx": test_idx,
                        "target_idx": target_idx,
                        "target_audio": target_clip["audio"],
                        "target_spectrogram": target_clip["spectrogram"],
                        "target_raw_peak": target_clip["raw_peak"],
                        "methods": methods_out,
                    }
                )

            summary = {
                method: float(np.mean(values))
                for method, values in method_fitness.items()
            }
            summary_out[test_idx] = summary
            conditions.append(
                {
                    "test_idx": test_idx,
                    "active_ops_zero_based": list(active_ops),
                    "summary": summary,
                    "targets": targets_out,
                }
            )

        paper_source = (
            Path(__file__).resolve().parents[2] / "report" / "main.pdf"
        )
        paper_pdf = None
        if paper_source.is_file():
            shutil.copy2(paper_source, temp_dir / "paper.pdf")
            paper_pdf = "paper.pdf"

        manifest = {
            "schema_version": DEMO_SCHEMA_VERSION,
            "protocol_digest": protocol_digest,
            "campaign_id": spec.campaign_id,
            "campaign_spec_digest": spec.digest,
            "target_suite_dir": str(spec.target_suite_dir),
            "target_suite_digest": suite.digest,
            "render_spec": asdict(render_spec),
            "audition_peak": float(audition_peak),
            "default_mode": "median",
            "selection": {
                "best": (
                    "lowest final best_fitness among the 5 seeds; ties favor "
                    "the lower rep index"
                ),
                "median": (
                    "third-ranked final best_fitness among the 5 seeds "
                    "(upper-middle for even counts); ties favor the lower "
                    "rep index"
                ),
            },
            "spectrogram": {
                "fft_size": SPECTROGRAM_FFT_SIZE,
                "hop_size": SPECTROGRAM_HOP_SIZE,
                "db_floor": SPECTROGRAM_DB_FLOOR,
                "db_ceil": SPECTROGRAM_DB_CEIL,
                "y_min_hz": SPECTROGRAM_Y_MIN,
                "y_max_hz": SPECTROGRAM_Y_MAX,
                "source": "peak-normalized audition audio",
            },
            "paper_pdf": paper_pdf,
            "n_runs": len(spec.runs),
            "n_targets": sum(len(c["targets"]) for c in conditions),
            "summary": {
                str(test): summary for test, summary in summary_out.items()
            },
            "conditions": conditions,
        }
        (temp_dir / "index.html").write_text(
            _build_index_html(manifest), encoding="utf-8"
        )
        (temp_dir / "style.css").write_text(STYLE_CSS.lstrip(), encoding="utf-8")
        (temp_dir / "app.js").write_text(APP_JS.lstrip(), encoding="utf-8")
        (temp_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        (temp_dir / "README.txt").write_text(
            "Static audio demo for the main uniform-range Dexed sound-matching "
            "study.\n"
            "Built by exp/build_demo_site.py; edit the source in the main "
            "repository.\n"
            "Audio and spectrograms are peak-normalized to "
            f"{float(audition_peak):.2f} for listening/visualization; "
            "reported MRSTFT values are raw experiment values.\n"
            "Default mode: median of 5 seeds; use the page toggle for best of "
            "5 seeds.\n",
            encoding="utf-8",
        )
        os.rename(temp_dir, output_dir)
        return manifest
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


def build_demo_site(
    results_dir: str | Path,
    output_dir: str | Path,
    protocol: MainProtocol,
    *,
    audition_peak: float = DEFAULT_AUDITION_PEAK,
) -> dict[str, Any]:
    """Validate the frozen main campaign and build the static demo site."""
    results_path = Path(results_dir)
    spec, suite = _validate_results(results_path, protocol)
    return _build_demo_site(
        spec,
        suite,
        results_path,
        Path(output_dir),
        protocol_digest=protocol.digest,
        audition_peak=audition_peak,
    )


__all__ = [
    "DEMO_SCHEMA_VERSION",
    "DEFAULT_AUDITION_PEAK",
    "METHOD_LABELS",
    "METHOD_ORDER",
    "MODE_LABELS",
    "MODE_ORDER",
    "TEST_INFO",
    "build_demo_site",
    "compute_spectrogram_db",
    "select_best_and_median",
    "write_spectrogram_png",
]
