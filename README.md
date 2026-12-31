# Evolutionary Methods for Sound Matching of Dexed FM Synthesizer Patches

Code and report for a MUMT 621 study benchmarking derivative-free search
methods for sound matching on the Dexed FM synthesizer. The study compares a
uniform random search (RS), a genetic algorithm (GA), and CMA-ES under a fixed
evaluation budget on synthetic targets generated from a uniform-range preset
generator. Interactive audio examples and spectrograms are available at
<https://belentanaka.github.io/mumt621-dexed-soundmatch/>.

- **Audio demo:** <https://belentanaka.github.io/mumt621-dexed-soundmatch/>
- **Report:** [`report/main.pdf`](report/main.pdf)
- **Frozen protocol:** [`configs/main_study_uniform.json`](configs/main_study_uniform.json)
- **Repository:** <https://github.com/belentanaka/mumt621-dexed-soundmatch>

## Study design

- **Synthesizer:** Dexed via `dexed-py 0.3.0`, fixed DX7 algorithm 1
  (`algorithm=0` in `dexed-py`), feedback zero, operators 5–6 silent.
- **Conditions:**
  - **T1:** one complete FM pair (`op 2 -> op 1`), 24 genes.
  - **T2:** two complete FM pairs (`op 2 -> op 1` and
    `op 4 -> op 3`), 48 genes.
- **Budget:** 40,000 evaluations per run for every method.
- **Campaign:** 2 tests x 8 targets x 5 seeds x 3 methods = 240 runs
  (9.6M total evaluations).
- **Targets:** 8 targets per test from the frozen uniform-range suite
  (`configs/target_gen_main_uniform.json`, target seed `104`, digest
  `ee6aaecf6b5854883d22bf5592eebefc00ebeb1939f93b5d8a7b974fd59bdf9e`).
- **Seeds:** run master seed `204`, bootstrap seed `205`.
- **Fitness:** raw multi-resolution STFT distance (`auraloss`
  `MultiResolutionSTFTLoss`, 44.1 kHz); lower is better.
- **Render profile:** 44.1 kHz mono, MIDI note 60, velocity 100, 1.5 s held
  note, 2.0 s total.

The calibration and main-study protocol are frozen in
`configs/main_study_uniform.json`; the selected configurations are the RS
baseline, the GA anchor (`pop_size=200`, `n_offsprings=200`, tournament
pressure 2, SBX crossover, polynomial mutation, duplicate elimination
disabled), and CMA-ES with local population size, `sigma0=0.2`, and IPOP
restarts.

## Key results

Results are raw MRSTFT distance (mean ± SD across all 40 runs per condition;
lower is better). Full tables, figures, and confidence intervals are in the
[report](report/main.pdf).

| Condition | Method | Mean | Median | SD | Best | Worst |
|---|---|---:|---:|---:|---:|---:|
| T1 (one FM pair) | RS | 1.885 | 1.739 | 0.317 | 1.676 | 2.510 |
| T1 (one FM pair) | **GA** | **0.764** | **0.731** | **0.134** | **0.594** | **1.037** |
| T1 (one FM pair) | CMA-ES | 1.023 | 0.916 | 0.234 | 0.766 | 1.373 |
| T2 (two FM pairs) | RS | 1.963 | 1.982 | 0.271 | 1.450 | 2.319 |
| T2 (two FM pairs) | **GA** | **1.089** | **1.080** | **0.187** | **0.902** | **1.443** |
| T2 (two FM pairs) | CMA-ES | 1.286 | 1.312 | 0.234 | 0.981 | 1.642 |

Primary contrast (GA − CMA-ES, negative favors GA), with target-cluster
bootstrap 95% confidence intervals (10,000 resamples):

| Condition | GA − CMA-ES | 95% CI |
|---|---:|---:|
| T1 | -0.259 | [-0.385, -0.151] |
| T2 | -0.197 | [-0.282, -0.118] |

GA has the lowest mean loss on both conditions and on every target; CMA-ES
consistently outperforms random search.

## Repository layout

- `lib/core/` — Dexed wrapper, fixed base preset, normalized genome space.
- `lib/targets/` — deterministic uniform-range target generation and manifests.
- `lib/evaluation/` — fixed MRSTFT loss and evaluation logging.
- `lib/search/` — pymoo-backed random search, GA, and CMA-ES adapters.
- `lib/experiment/` — run/campaign specifications, storage, and execution.
- `lib/calibration/` — pilot-target screening and confirmation logic.
- `lib/main_study/` — frozen main protocol, campaign builder, analysis, and
  audio rendering.
- `exp/` — command-line entry points for target generation, calibration,
  main-study execution/reporting, and audio rendering.
- `configs/` — frozen target-generation configs and the main protocol.
- `tests/` — unit and integration tests.
- `report/` — active report source, generated tables/data, and `main.pdf`.
- `results/` — local experiment artifacts (gitignored; not committed).

`AGENTS.md` documents the full experimental conventions, seed registry, and
artifact provenance in more detail.

## Setup

The project was developed with Python 3.12.16. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Rebuilding the PDF additionally requires `pdflatex` and `bibtex` (LaTeX).
Most commands below need the repository root on `PYTHONPATH`.

Run the test suite:

```bash
PYTHONPATH=. .venv/bin/python -m unittest \
  tests.test_seeds \
  tests.core.test_param_space \
  tests.evaluation.test_evaluator \
  tests.targets.test_config tests.targets.test_sampling \
  tests.targets.test_generation \
  tests.search.test_random tests.search.test_ga tests.search.test_cma \
  tests.experiment.test_spec tests.experiment.test_execute \
  tests.experiment.test_store tests.experiment.test_campaign \
  tests.calibration.test_plan tests.calibration.test_analysis \
  tests.main_study.test_protocol tests.main_study.test_campaign \
  tests.main_study.test_analysis tests.main_study.test_audio \
  tests.main_study.test_demo \
  -v
```

## Reproducing the study

The experiment artifacts in `results/` are intentionally gitignored and remain
local. The pipeline is deterministic from the frozen configs and committed
seeds.

1. Generate the main target suite (fresh output path):

```bash
.venv/bin/python exp/generate_targets.py \
  --seed 104 \
  --config configs/target_gen_main_uniform.json \
  --out-dir results/targets_main_uniform_seed104 \
  --no-mrstft
```

2. Run or resume the 240-run main campaign on the frozen protocol:

```bash
PYTHONPATH=. .venv/bin/python exp/run_main_study.py run \
  --workers 8 --resume
```

3. Build the raw-MRFTST main analysis artifacts:

```bash
PYTHONPATH=. .venv/bin/python exp/run_main_study.py report
```

4. Rebuild the report from saved results and the frozen protocol:

```bash
./report/build.sh \
  --results results/main_experiment_uniform_104_204 \
  --protocol configs/main_study_uniform.json
```

5. Render the stored best genome of each main run to raw and peak-normalized
   audition WAV/NPY audio (fresh output directory; includes target references
   and a re-rendered loss check):

```bash
PYTHONPATH=. .venv/bin/python exp/render_main_audio.py \
  --out-dir results/main_audio_uniform_104_204
```

6. Build the static audio demo site (toggle between median and best runs per
   target, with target audio, spectrograms, and a collapsed random-search
   baseline):

```bash
PYTHONPATH=. .venv/bin/python exp/build_demo_site.py \
  --out-dir results/demo_site_uniform_104_204
```

The calibration commands and detailed artifact schemas are documented in
`AGENTS.md` and `report/README.md`.

## Author

Belen Tanaka, McGill University
