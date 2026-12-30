# mumt621-dexed-soundmatch

Renamed from `dexed-soundmatch`; the fixed base preset identifier
`dexed-soundmatch-base` and archived `results/` artifacts are unchanged.

## Project goal

Research code for sound matching with the Dexed FM synthesizer. The archived
four-test main-v1min study asked how the number of active operators in a fixed
DX7 routing affects a GA's ability to match a target sound, compared with a
budget-matched random-search baseline. The active direction is a fresh,
budget-matched method comparison of GA, random search, and CMA-ES on complete
FM stacks only (tests 2 and 4). Fitness is an audio-based multi-scale spectral
distance computed with auraloss; parameter error is diagnostic only.

## Current method-comparison direction (in progress)

The active study compares GA, uniform random search, and CMA-ES on:

- Test 2: one complete FM pair (proposal operators 1-2; 24 genes).
- Test 4: two complete FM pairs (proposal operators 1-4; 48 genes).

Tests 1 and 3 are excluded from the new study. The benchmark reuses the frozen
tests 2 and 4 targets from `results/targets_main_seed20270401` (8 targets per
test, 16 targets total) with the unchanged 2-second render profile. The
planned main campaign is 2 tests x 8 targets x 5 seeds x 3 methods = 240 fresh
runs, with exactly 40,000 evaluations per run, a new committed run master
seed, and a new output directory. The run master seed and output directory are
not yet chosen.

All three searches are implemented in `lib/pymoo_search.py` using pymoo
0.6.2.1: `RandomSearch` wraps pymoo's `RandomSearch`, `GASearch` uses pymoo's
`GA` with tournament selection, SBX, polynomial mutation, fitness survival,
and duplicate elimination disabled, and `CMASearch` uses a pymoo `Algorithm`
adapter with the pycma numerical engine for exact-budget partial generations
and IPOP restarts. The old custom search implementations now live in
`lib/archive/ga_search.py` and `lib/archive/random_search.py`, with
compatibility shims at `lib/ga_search.py` and `lib/random_search.py`; they
remain frozen for the archived main-v1min experiment, calibration, and tests,
and are not used by the new method-comparison study. GA and random search
remain CRN-paired (matching first populations); CMA-ES
uses its own recorded RNG stream. The primary contrast is GA - CMA-ES, with
GA - RS and CMA - RS as reference contrasts. Primary reporting remains raw
MRSTFT distance at the fixed budget, with per-test results for the one-pair and
two-pair conditions; no four-level operator-count trend is claimed.

Both the pymoo GA and CMA-ES will be calibrated for this study on fresh
reserved non-main pilot suites using tests 2 and 4 with 3 replicates per
target/config. Seed `20270601` is the screening/tune pilot suite and seed
`20270602` is the holdout/confirmation pilot suite; both suites are to be
generated with the frozen v1min pilot config and added to the reserved-seed
guards before use. Screening runs the GA grid and a comparable CMA-ES grid at
4,000 evaluations on pilot targets 0-1 per test, reps 0-2. Confirmation runs
the top two configurations plus each method's anchor at 40,000 evaluations on
holdout pilot targets 0-3 per test, reps 0-2. Pymoo GA's provisional anchor is
the settled 200/200 population structure (`pop_size=200`, `n_offsprings=200`,
`tournament_pressure=2`, `crossover_prob_var=0.5`, `sbx_eta=15`,
`mutation_prob=1.0`, `mutation_prob_var=None` (pymoo's automatic `1/N`),
`mutation_eta=20`); CMA-ES's anchor is its pymoo-default-like configuration
(`population_size=None`, `sigma0=0.1`, `restart_policy="none"`). A challenger
replaces the anchor only if its paired target-cluster bootstrap 95% CI
excludes zero favorably. Calibration uses the established
`best / silence_loss` normalization and cross-test pooled rankings;
main-study reporting uses raw MRSTFT only.

Seeds `20270601` and `20270602` are reserved non-main pilot seeds and must
never be used as main target seeds. The archived four-test main-v1min campaign
(`results/main_experiment_v1min_20270402`) remains frozen and unchanged.
Calibration runners, campaign integration, analysis, report changes, fresh
pilot suites, and the new run seed/output directory are not implemented yet;
`lib/pymoo_search.py` and its unit tests are implemented.

## Archived four-test research design (main-v1min)

The following describes the archived four-test main-v1min study and remains
frozen. Do not apply its claims to the active method-comparison study, and do
not overwrite its targets, runs, or report.

- Use DX7 algorithm 1, which is `algorithm=0` in dexed-py. The proposal numbers
  operators 1-6, while dexed-py arrays are zero-based.
- Operators 1-4 are the candidate operators. Operators 5 and 6 are always
  silent: set both output levels to 0.
- Feedback is always 0. Operator 5 can modulate operator 4, so zeroing only
  operator 6 is not enough.
- Each active operator has 12 free parameters: four envelope rates, four
  envelope levels, output level, coarse frequency, fine frequency, and detune.
- LFO, pitch envelope, sensitivities, keyboard scaling, transpose, and
  frequency mode (ratio) are fixed.
- Operators are unlocked one at a time, giving four tests with 12, 24, 36, and
  48 free parameters. The settled unlocking order is proposal operators
  `1, 2, 3, 4` (zero-based indices `0, 1, 2, 3`).
- Candidate operators that are not yet unlocked are silent: their output level
  is fixed at 0 in the shared base preset. In DX7 algorithm 1, zero-based
  indices 0 and 2 are carriers, index 1 modulates carrier 0, and index 3
  modulates carrier 2. Thus a modulator can only be audibly utilized when its
  carrier is also active. The four tests are: (1) carrier op 1 alone, which
  necessarily renders a pure sine with an amplitude envelope; (2) the complete
  op 2 -> op 1 FM pair; (3) that FM pair plus unmodulated carrier op 3;
  (4) two complete FM pairs (op 2 -> op 1 and op 4 -> op 3).
- Each render is intended to be one 2-second note at fixed pitch and velocity.
- Each test has eight targets generated from that test's free parameters. The
  design is 4 tests x 8 targets x 5 seeds x 2 methods = 320 runs.
- GA and random search each receive the same evaluation budget per run.
  The calibrated GA configuration (`mu=100`, `lam=50`, `n_gen=400`) uses
  20,100 evaluations. Never tune on the main targets. Keep calibration and
  main results separate.
- Fitness and final evaluation use the same loss configuration. Log
  best-so-far fitness at every evaluation.
- The archived v1 GA settings are frozen from the Lean calibration campaign
  (`results/ga_calibration_lean_20261226/calibration_report.json`); the
  main-study budget of 20,100 evaluations was confirmed by the follow-up
  budget check (`results/ga_calibration_budget_check_20261226`). Calibration
  used reserved pilot suites 300 (tune), 666 (holdout), and 999 (budget
  check). That report and those settings apply only to the archived v1
  block-crossover GA. The current whole-genome SBX GA was checked by a
  focused short calibration campaign
  (`results/ga_calibration_short_v2_20261228/calibration_report.json`) that
  retained the anchor settings; the main-v1min target suite and 320-run
  campaign have now been completed with those settings.
- Main-study metric: report **raw MRSTFT distance only** (lower is better):
  per-target and per-test raw means/medians/SDs, raw GA - RS differences,
  target-cluster bootstrap 95% CIs on raw values, and raw best-so-far MRSTFT
  curves. Calibration used `best / silence_loss` normalization and
  cross-test pooled rankings to select GA hyperparameters; that normalization
  is not used in the main-study report (no AUC or pass-threshold grid either).
  Raw traces are preserved in `runs/*_trace.npz` if extra summaries are ever
  wanted. Parameter error is diagnostic only.
- Archived v1 main-study settings: frozen old target config
  `configs/archive/target_gen_main_v1.json` (`config_version="main-v1"`), seed
  `20270101`, target suite `results/targets_main_seed20270101`, run master seed
  `20270201` (`rep_idx=0..4`), device `mps` with 8 workers. Preserved at tag
  `main-v1-frozen`. Current canonical generator is v1min. Current main-v1min
  study settings: frozen config `configs/target_gen_main_v1min.json`
  (`config_version="main-v1min"`), target seed `20270401`, target suite
  `results/targets_main_seed20270401`, run master seed `20270402`
  (`rep_idx=0..4`), device `mps` with 8 workers.

## Genome representation

The project uses a normalized float genome:

- A genome is a flat list of `12 * N` floats in `[0, 1]`, where `N` is the
  number of active operators.
- Gene order is operator by operator; each operator uses the 12-field order
  above.
- Fixed parameters and locked operators are not genes. They are set in a base
  preset and must remain unchanged.
- `ParamSpace` owns the base preset, the flat indices of the free fields, their
  native scales, and conversion between normalized genes and a `Preset`.
  Rendering uses the decoded `Preset`.
- Native conversion follows dexed-py's rule:
  `clamp(round(normalized * scale), 0, scale)`. Scales include 99 for envelope
  values and output level, 31 for coarse frequency, 99 for fine frequency, and
  14 for detune.
- Multiple normalized genomes can quantize to the same native preset. This is
  an accepted consequence of the representation. Validation must still reject
  out-of-range or non-finite genes and unchanged-fixed-field violations.

`Patch` may still be useful for readable target construction and fixed base
configuration, but the GA genome and rendering path are normalized floats and
`Preset`.

## Current implementation

The repository is in early development. The archived four-test main-v1min
study is complete: its target suite, experiment runner, analysis, and campaign
are finished. GA calibration is complete for the Lean and short v1min
campaigns, and `GAConfig` defaults are frozen from the short v1min calibration
report. For the active method-comparison study, the pymoo-backed random
search, GA, and CMA-ES and their synthetic unit tests exist so far;
calibration, campaign integration, analysis, and report changes are still to
be implemented.

- `lib/synth.py`: working `Synth` wrapper around `DexedSynth`. Centralizes
  render constants and exposes `load_patch`, `load_preset`, and `render`.
- `tests/smoke_test.py`: standalone smoke script. It builds two native patches,
  changes the carrier's coarse frequency in the second, and checks that MRSTFT
  self-loss is 0 and contrast loss is positive. It exits nonzero on failure.
- `lib/param_space.py`: working `ParamSpace` over a fixed base `Preset`.
  `for_operators(base, operators)` frees the 12 evolvable fields per operator
  in canonical operator-major order; `freeze`/`unfreeze` accept field names or
  `(field, *indices)` keys with partial indexing; `decode` validates normalized
  genomes, quantizes free slots, and preserves frozen slots. Only continuous
  fields in `Preset.SCALES` can be free; categorical fields stay fixed.
- `tests/test_param_space.py`: unittest suite for `ParamSpace` covering operator
  genome layout, partial/whole-field freezing, key validation, decode
  quantization across field scales, fixed-field preservation and isolation,
  encode projection/clamping, and genome validation. Run with
  `PYTHONPATH=. .venv/bin/python -m unittest tests.test_param_space -v`.
- `lib/archive/ga_search.py`: frozen legacy `GASearch` over normalized float
  genomes with an injected `evaluate(genome) -> float` objective; it does not
  render audio or decode presets. Implements generational `(mu + lambda)`
  selection with fixed generations, binary tournament parent selection,
  whole-genome DEAP-compatible bounded SBX (per-gene crossover gate
  `sbx_gene_probability=0.5`, no operator-block structure), and bounded
  polynomial mutation at probability `1/N`. Initialization is independent
  uniform sampling in normalized genome space. Every candidate is evaluated
  and counts toward the budget; duplicate filtering and caching are not
  applied. `GAConfig` numerical settings are `mu=100`, `lam=50`,
  `n_gen=400`, `tournament_size=4`, `sbx_gene_probability=0.5`,
  `sbx_eta=2.0`, `mutation_eta=5.0` (20,100 evaluations). A short
  calibration campaign retained the anchor configuration. The archived v1
  block-wise GA is preserved at tag `main-v1-frozen`. `lib/ga_search.py` is a
  compatibility shim re-exporting this module for archived code and tests.
- `tests/archive/test_ga_search.py`: unittest suite for the archived GA using
  synthetic objectives. Run with `PYTHONPATH=. .venv/bin/python -m unittest
  tests.archive.test_ga_search -v`.
- `lib/archive/random_search.py`: frozen legacy `RandomSearch`,
  `RandomSearchConfig`, and `RandomSearchResult` over normalized float genomes
  with an injected `evaluate(genome) -> float` objective; it does not render
  audio or decode presets. Draws candidates i.i.d. via
  `rng.random(n_genes)` (Uniform(0, 1) per gene, matching GA initialization
  and the calibration uniform RS loop), evaluates every draw with no caching
  or duplicate filtering, and returns `best_genome`, `best_fitness`, and
  `n_evaluations` after exactly `n_evaluations` objective calls (default
  20,100, equal to legacy `GAConfig().n_evaluations`). `lib/random_search.py`
  is a compatibility shim re-exporting this module for archived code and
  tests.
- `tests/archive/test_random_search.py`: unittest suite for the archived
  `RandomSearch` using synthetic objectives plus a small CPU `TargetEvaluator`
  integration test. Run with `PYTHONPATH=. .venv/bin/python -m unittest
  tests.archive.test_random_search -v`.
- `lib/pymoo_search.py`: canonical searches for the active method-comparison
  study, using pymoo 0.6.2.1 over normalized float genomes with an injected
  `evaluate(genome) -> float` objective; it does not render audio or decode
  presets. `RandomSearch` wraps pymoo `RandomSearch` with a budget-dividing
  batch size; `GASearch` configures pymoo `GA` (tournament selection, SBX,
  polynomial mutation, fitness survival, no duplicate elimination) and
  requires `n_evaluations = pop_size + n_generations * n_offsprings` for exact
  budget; `CMASearch` is a pymoo `Algorithm` adapter whose numerical engine is
  pycma (`cma` 4.6.0) with `BoundTransform`, injected-Generator `randn`, exact
  budget, partial final batch without a CMA update, and `"none"`/`"ipop"`
  restarts (BIPOP not implemented). Defaults for all three use the active
  study budget of 40,000 evaluations; GA defaults are `pop_size=200`,
  `n_offsprings=200`; CMA `sigma0=0.1`; every candidate is evaluated with no
  caching or duplicate filtering.
- `tests/test_pymoo_search.py`: unittest suite for the pymoo-backed searches
  (config validation, exact budgets, partial final CMA batch, determinism and
  global RNG independence, bounds, hostile-objective isolation, GA/RS CRN
  first population, synthetic sphere improvement, IPOP/no-restart budget
  consumption, logger integration). Run with `PYTHONPATH=. .venv/bin/python -m
  unittest tests.test_pymoo_search -v`.
- The legacy implementations in `lib/archive/ga_search.py` and
  `lib/archive/random_search.py` (and their tests in
  `tests/archive/test_ga_search.py` and `tests/archive/test_random_search.py`)
  remain frozen because the archived main-v1min experiment, GA calibration
  code, and their tests depend on their exact interfaces. They are not the
  active method-comparison search implementation. The compatibility shims at
  `lib/ga_search.py` and `lib/random_search.py` preserve imports but change
  the archived campaign's code hashes; exact archived reproduction uses git
  history/tag. The earlier pycma prototype `lib/cma_search.py` and
  `tests/test_cma_search.py` were removed when the pymoo-backed `CMASearch`
  replaced them.
- Active method-comparison direction and calibration plan: see "Current
  method-comparison direction (in progress)" above. The pymoo searches and
  tests exist; calibration, campaign integration, analysis, report changes,
  fresh pilot suites, and the new main seed/output directory remain to be
  implemented.
- `lib/base_preset.py`: working canonical fixed base preset shared by target
  generation and (future) experiment evaluation. `make_base_preset()` fixes
  algorithm 0, feedback 0, transpose 24, key sync on, zero LFO depths, neutral
  pitch envelope and operator sensitivities/scaling, and `output_level=0` on
  all six operators; active operators get their output level from the genome.
- `lib/target_quality.py`: shared pure-NumPy feature extraction and minimal
  core-only target gates (structural levels, peak 0.12–0.95, held-note RMS
  ≥ 0.02 with no upper bound, DC ≤ 0.005, relative carrier balance ≥ 0.30,
  isolated-stack modulator TVD ≥ 0.08). No activity-fraction, centroid/HF/
  flatness, tail/endpoint, RMS-upper, full-mix modulator, or solo/full carrier
  gates. `RenderSpec`, `AudioFeatures`, `extract_audio_features`,
  `spectral_tvd`, `validate_active_set`, and renderer helpers remain available
  for the experiment runner/analysis. The old full v1 gate implementation is
  archived at git tag `main-v1-frozen`.
- `lib/target_gen.py`: canonical v1min deterministic target generator.
  `TargetPriorConfig` holds the complete frozen v1 role-based prior
  (carrier/modulator modes, ratio menus, color probabilities, envelope/level/
  attack/release ranges, detune), and `TargetGenConfig` adds the v1min gate
  stack and v1 centroid strata (`320/520` register for test 1, `650/1400`
  brightness for tests 2–4), `[3,3,2]` quotas, greedy farthest-point diversity
  selection, dedup, per-candidate seeds, schema-v1 artifacts, and seed guards.
  `sample_native_preset`, `diversity_descriptor`, `compute_mrstft_diagnostics`,
  and `load_target_manifest` remain available. The old full-gate v1 generator
  is archived at git tag `main-v1-frozen`.
- `configs/target_gen_pilot_v1min.json`: frozen v1min pilot config
  (`config_version="pilot-v1min"`) embedding the complete v1 prior.
  `configs/target_gen_main_v1min.json` is the frozen main config
  (`config_version="main-v1min"`) with identical prior/gates/strata. Old v1
  main config archived at `configs/archive/target_gen_main_v1.json`.
- `exp/generate_targets.py`: canonical v1min target-generation CLI; refuses to
  overwrite an existing output directory and guards reserved seeds.
- `tests/test_target_quality.py` and `tests/test_target_gen.py`: unittest
  suites for minimal gates, removed optional gates, isolated-stack modulator
  TVD, carrier relative balance, v1 selection/quotas, loader/self-loss
  compatibility, worker determinism, config round-trip, and seed guards. Run
  with `PYTHONPATH=. .venv/bin/python -m unittest
  tests.test_target_quality tests.test_target_gen -v`.
- `lib/evaluator.py`: working `MRSTFTLossSpec`, `build_mrstft_loss`,
  `TargetEvaluator`, and `BestSoFarLogger`. Explicit default MRSTFT spec
  (`sample_rate=44100`, `fft_sizes=(1024, 2048, 512)`,
  `hop_sizes=(120, 240, 50)`, `win_lengths=(600, 1200, 240)`, `w_sc=1.0`,
  `w_log_mag=1.0`, `w_lin_mag=0.0`) verified bit-identical to auraloss
  defaults. `TargetEvaluator` caches one `Synth`, one loss module, target
  tensor, and silence-to-target normalization per target; candidate is always
  passed first and target second; no candidate loss caching. `BestSoFarLogger`
  wraps a scalar objective and records float64 raw and running-min fitness at
  every evaluation without modifying `GASearch`.
- `lib/ga_calibration.py`: working Lean calibration helpers: non-`n_gen`
  search-parameter identity and hashing, deterministic discretized LHS
  sampling over the Lean grids (`mu`, `lam`, `tournament_size`,
  `sbx_eta`, `mutation_eta`; fixed `sbx_gene_probability=0.5`), stage
  budget/rng/cell builders using
  `SeedSequence([master_seed, test_idx, target_idx, rep_idx])` common random
  numbers, atomic job/run artifact I/O, spawn-based `ProcessPoolExecutor`
  stage runner with verified `--resume`, uniform random-search baseline jobs,
  paired-cell aggregation, pure-NumPy stratified target-cluster bootstrap,
  curve extraction, Stage 3 winner rule, and final integer config/budget
  recommendation. Also includes the focused short-calibration plan: an
  18-config grid over `sbx_gene_probability` (0.5, 1.0), `sbx_eta` (1, 2, 5),
  and `mutation_eta` (5, 10, 20) with fixed `mu=100`, `lam=50`,
  `tournament_size=4`, anchored at the default configuration, plus a
  conservative holdout winner rule that retains the anchor unless the
  challenger's paired 95% CI excludes zero.
- `exp/calibrate_ga.py`: working CLI for GA calibration with commands
  `smoke`, `rs-baseline`, `stage1`, `stage2`, `stage3`, `short-screen`,
  `short-confirm`, and `budget-check`. Default suites are archived v1 pilot
  suites; current v1min commands pass explicit `--tune-suite` and
  `--holdout-suite` paths. `short-screen` runs the 18-config grid at 4,000
  evaluations on 4 tests × 2 targets; `short-confirm` runs the top 2 plus
  anchor at 20,100 evaluations on 4 tests × 4 holdout targets and writes
  `calibration_report.json`. `budget-check` reads a source calibration report
  and extends winner + default anchor + uniform RS to larger budgets with
  exact checkpoint scoring. Default device is `mps` with 8 workers. A root
  `manifest.json` records master seed, device, explicit loss spec, plan
  constants, target suite hashes, reserved
  non-main target seeds `[300, 666, 700, 999]`, library versions, git commit,
  and calibration code fingerprints; later commands reject mismatches. Output
  directories and completed run files are not overwritten unless `--resume`
  is passed.
- `tests/test_evaluator.py` and `tests/test_ga_calibration.py`: unittest
  suites for loss spec parity, evaluator rendering/state isolation, logger
  traces and `GASearch` integration, budget math, LHS determinism/balance,
  trace prefix invariance w.r.t. `n_gen`, `workers=1` vs `workers=2`
  identical traces, resume behavior, random baseline determinism, bootstrap
  and winner-rule statistics, and CLI plumbing.
- `lib/ga_calibration.py` retains its own inline uniform random-search loop
  (bit-identical to `RandomSearch` draws) so calibration code fingerprints
  and completed calibration manifests remain unchanged.
- `configs/archive/target_gen_main_v1.json`: archived old v1 main
  target-generation config (`config_version="main-v1"`). It matches the old
  full-gate v1 generator preserved at tag `main-v1-frozen` and is not parsed by
  the current consolidated `TargetGenConfig` schema.
- `lib/experiment.py`: main-study runner core. Builds the exact 320-job grid
  (4 tests x 8 targets x 5 seeds x 2 methods) with shared CRN seed entropy
  `[run_master_seed, test_idx, target_idx, rep_idx]`; runs `GASearch` and
  `RandomSearch` through worker-pool `TargetEvaluator`s with cached target
  state only (no candidate caching); verifies trace/best consistency and
  fixed-field/inactive-silence structure; saves raw per-evaluation traces,
  best genome/preset/audio `.npz` plus listening `.wav`; uses strict
  job-spec/trace digest verified `--resume` (refuses to silently overwrite
  corrupt completed runs); locks campaign manifest identity (seed, device,
  loss/render specs, base preset, GA/RS configs, target suite manifest and all
  32 audio hashes, execution code fingerprints); and implements `smoke`
  preflight checks (loss parity, all-target silence/self-loss/bit-identical
  re-render, CPU/device parity, tiny GA+RS runs with first-`mu` CRN trace
  equality) and target-suite isolation checks.
- `lib/experiment_analysis.py`: raw-MRSTFT main-study analysis. Verifies all
  320 runs and GA/RS first-`mu` CRN traces, computes per-target and per-test raw
  MRSTFT stats, paired GA - RS raw differences, target-cluster bootstrap 95%
  CIs (resampling targets within each test after averaging seeds per target,
  shared indices for GA/RS within a test, independent across tests), raw
  per-operator slopes, and full/checkpoint best-so-far MRSTFT curves. Writes
  `main_report.json`, `runs.csv`, `per_target.csv`, `per_test.csv`,
  `curves_checkpoints.csv`, and `curves.npz`.
- `exp/run_experiment.py`: main-study CLI with commands `smoke`, `run`, and
  `analyze`. `run` has no flags to override budget, GA config, target subset,
  or replicate count; it executes all 320 jobs (or verified-missing jobs with
  `--resume`), then runs analysis. Defaults: target suite
  `results/targets_main_seed20270401`, run master seed `20270402`, device
  `mps`, 8 workers, bootstrap seed `run_master_seed + 9001`.
- `tests/test_experiment.py` and `tests/test_experiment_analysis.py`:
  unittest suites for job-grid/CRN construction, job-spec and suite isolation,
  worker execution/artifacts, verified resume and corruption handling,
  `workers=1` vs `workers=2` identical traces, smoke preflight, manifest
  locking, bootstrap/statistics/curve/report correctness, fabricated-campaign
  `analyze` integration, and CLI plumbing. Shared tiny-suite fixtures live in
  `tests/experiment_fixtures.py`.
- `exp/`: target generation, GA calibration, and main experiment CLIs
  implemented. Pilot/calibration target runs use separate seeds/output
  directories (under ignored `results/`).
- Archived old v1 study targets/results (must not be overwritten):
  `results/targets_main_seed20270101` (`main-v1`, seed `20270101`, 32 targets)
  and `results/main_experiment_20270201` (completed 320 runs, 6,432,000
  evaluations, ~2.97 h MPS/8 workers; report/CSVs/curves/run.log written; CRN
  check 160 cells max abs diff `0.0`; GA beat RS on 40/40 runs and 8/8 targets
  in every test; per-test GA-minus-RS means were test 1
  `-1.2406 [-1.3937, -1.0603]`, test 2 `-1.4051 [-1.7297, -1.1589]`,
  test 3 `-1.1806 [-1.5164, -0.8987]`, test 4 `-1.0761 [-1.2352, -0.9129]`).
  Preserved with old code/config at tag `main-v1-frozen` and
  `configs/archive/target_gen_main_v1.json`.
- Consolidated v1min status: `lib/target_gen.py` and `lib/target_quality.py`
  now contain the v1min generator (v1 priors + v1 diversity selection +
  core-only gates). 19 consolidated target tests and the full 118-test suite
  pass; consolidated generator reproduces the existing v1min pilot targets,
  audio, and pool summary on seed `20270314` exactly. Pilot artifacts remain in
  `results/targets_pilot_v1min_seed20270314` (911/1000, 829/1000, 523/1000,
  480/1000 passed) with smoke in `results/v1min_pilot_smoke_20270314`; user
  approved the v1min target direction. Earlier v2 exploration is archived
  unmerged on branch `pilot-v2-targets` (`f3f50a3`, `887f3de`). The frozen
  main-v1min target suite is `results/targets_main_seed20270401` (seed
  `20270401`; 899/1000, 823/1000, 503/1000, 458/1000 passed; 32 targets,
  32 unique native keys, disjoint from all 9 reserved pilot/calibration
  suites); old v1 main study remains archived separately.
- GA implementation updated to whole-genome DEAP-compatible SBX without
  operator-block crossover. Short calibration completed on fresh v1min
  pilot suites `results/targets_pilot_v1min_seed20270316` (tune) and
  `results/targets_pilot_v1min_seed20270315` (holdout), master seed
  `20261228`, device `mps`, 8 workers. 18-config screening at 4,000
  evaluations promoted `sbx_gene_probability=1.0` leaders; full-budget
  holdout confirmation ranked `g1_sbx2_mut5` first (primary 0.21548) but its
  paired difference vs the `g0.5_sbx2_mut5` anchor (-0.03507) had 95% CI
  `[-0.10319, 0.01907]` containing zero, so the pre-specified rule retained
  the anchor. Report written to
  `results/ga_calibration_short_v2_20261228/calibration_report.json`;
  `CALIBRATION_REPORT_RELPATH` now points there and experiment preflight
  passes with the unchanged defaults. Seeds `20270315` and `20270316` are
  reserved non-main calibration pilots and are now included in the code seed
  guards; do not use them as main target seeds.
- Main-v1min campaign completed in `results/main_experiment_v1min_20270402`
  (320 runs, 6,432,000 evaluations, ~2.96 h MPS/8 workers, target suite
  `results/targets_main_seed20270401`, run master seed `20270402`, git commit
  `902b1de`, clean working tree; report/CSVs/curves/run.log written; CRN check
  160 cells max abs diff `0.0`; GA beat RS on 40/40 runs and 8/8 targets in
  every test). Per-test GA-minus-RS means were test 1
  `-1.1392 [-1.2315, -1.0393]`, test 2 `-1.3341 [-1.8588, -0.8948]`, test 3
  `-0.8746 [-1.0607, -0.7178]`, test 4 `-1.1203 [-1.5166, -0.7903]`. At
  main-v1min campaign completion, 147 tests passed (before CMASearch tests
  were added).
- Class report implemented in `report/`: non-anonymous ISMIR-style paper
  adapted from the official archived ISMIR 2025 LaTeX template
  (`ismir/paper_templates_archive/2025/latex`). `report/ismir.sty` removes
  only the ISMIR proceedings running header and copyright/license block;
  `main.tex` compiles without the `submission` option. `report/build.sh`
  regenerates tables/plot CSVs from the frozen main-v1min analysis via
  `report/build_artifacts.py` and compiles `report/main.pdf` (7 pages:
  6 main-content pages plus references). Figures are TikZ/pgfplots; result
  tables, macros, and plot data are generated from frozen artifacts rather
  than hand-typed. LaTeX intermediates are ignored; report source, generated
  data/tables, and compiled PDF are intended to be tracked.
- There is no dependency manifest or installed package yet. `.venv/` is
  ignored. DEAP remains installed but is no longer used by the project.

Current render constants in `lib/synth.py` are `SAMPLE_RATE=44100`,
`MIDI_NOTE=60`, `VELOCITY=100`, `NOTE_DURATION=1.5`, and
`RENDER_DURATION=2.0` (1.5 s held note + 0.5 s release tail, 2.0 s total
rendered audio). Keeping these constants is settled for the main study because
the frozen GA defaults were calibrated under them; changing them would require
regenerating calibration targets and re-verifying the GA configuration.

## Environment and commands

- Use `.venv` with Python 3.12.16. Do not use the system Python for the project.
- Installed core packages: `dexed-py 0.3.0`, `DEAP 1.4.4`, `auraloss 0.4.0`,
  `torch 2.16.0`, `numpy 2.5.5`, `cma 4.6.0`, and `pymoo 0.6.2.1`.
- Activate: `source .venv/bin/activate`.
- Run the smoke script from the repository root:
  `.venv/bin/python tests/smoke_test.py`.
- Once code imports local `lib` modules, the repository root must be on the
  import path (for example `PYTHONPATH=.`) or the project must be installed.
  The target-generation CLI inserts the repository root itself.
- Run the consolidated target test suites:
  `PYTHONPATH=. .venv/bin/python -m unittest tests.test_target_quality
  tests.test_target_gen -v`.
- Generate v1min pilot targets (fresh non-main seed/output directory; example
  uses reserved pilot seed `20270314`):
  `.venv/bin/python exp/generate_targets.py --seed 20270314 --config
  configs/target_gen_pilot_v1min.json --out-dir
  results/targets_pilot_v1min_seed20270314 --workers 8`.
- Run smoke preflight on a v1min pilot suite (fresh output dir):
  `.venv/bin/python exp/run_experiment.py smoke --target-suite
  results/targets_pilot_v1min_seed20270314 --run-master-seed 20270323 --out-dir
  results/v1min_pilot_smoke_20270314 --workers 8`.
- Run the evaluator and calibration test suites:
  `PYTHONPATH=. .venv/bin/python -m unittest tests.test_evaluator
  tests.test_ga_calibration -v`.
- Run the active pymoo search test suite:
  `PYTHONPATH=. .venv/bin/python -m unittest tests.test_pymoo_search -v`.
- Run the archived legacy search test suites:
  `PYTHONPATH=. .venv/bin/python -m unittest tests.archive.test_ga_search
  tests.archive.test_random_search -v`.
- Run the main experiment test suites:
  `PYTHONPATH=. .venv/bin/python -m unittest tests.test_experiment
  tests.test_experiment_analysis -v`.
- Old v1 main target generation is archived at tag `main-v1-frozen`
  (`configs/target_gen_main_v1.json` now lives at
  `configs/archive/target_gen_main_v1.json` and is not used by the consolidated
  generator). The frozen main-v1min config is
  `configs/target_gen_main_v1min.json`; its target suite is
  `results/targets_main_seed20270401` (seed `20270401`).
  `.venv/bin/python exp/generate_targets.py --seed 20270401 --config
  configs/target_gen_main_v1min.json --out-dir
  results/targets_main_seed20270401 --workers 8` reproduces it.
- Run the main experiment (use a fresh output directory; include `--resume`
  only to continue an interrupted run in the same directory):
  1. `.venv/bin/python exp/run_experiment.py smoke --out-dir <DIR>` (preflight
     checks + tiny GA/RS smoke runs under `<DIR>/smoke`)
  2. `.venv/bin/python exp/run_experiment.py run --out-dir <DIR>` (320 runs,
     ~3 hours on MPS with 8 workers; writes raw runs under `<DIR>/runs`,
     `jobs.json`, `main_report.json`, and CSVs/curves)
  3. `.venv/bin/python exp/run_experiment.py analyze --out-dir <DIR>` (recompute
     report/CSVs/curves from completed runs without re-rendering audio)
  Defaults: target suite `results/targets_main_seed20270401`, run master seed
  `20270402`, device `mps`, 8 workers. Isolation is checked against all
  reserved v1/v2/v1min pilot suites by default (override with
  `--reference-suite`). The completed main-v1min campaign is
  `results/main_experiment_v1min_20270402`.
- Run the short GA calibration campaign (fresh output directory; explicit
  v1min suites; include `--resume` only for the same interrupted campaign):
  1. `exp/calibrate_ga.py smoke`
  2. `exp/calibrate_ga.py short-screen`
  3. `exp/calibrate_ga.py short-confirm`
  Current campaign used out dir `results/ga_calibration_short_v2_20261228`,
  tune suite `results/targets_pilot_v1min_seed20270316`, holdout suite
  `results/targets_pilot_v1min_seed20270315`, master seed `20261228`, device
  `mps`, 8 workers. `short-confirm` writes `<DIR>/calibration_report.json`.
- Archived Lean GA calibration commands (`smoke`, `rs-baseline`, `stage1`,
  `stage2`, `stage3`, `budget-check`) remain available with default archived
  v1 pilot suite paths; their old report is not valid for the current GA.
- auraloss 0.4.0 provides `MultiResolutionSTFTLoss`, not
  `MultiScaleSTFTLoss`. The final spectral loss is settled to the default
  `MultiResolutionSTFTLoss(sample_rate=44100)` settings recorded in
  `MRSTFTLossSpec` (see `lib/evaluator.py`), verified bit-identical to
  auraloss defaults. Use these same settings for
  calibration, main GA, random search, and final evaluation; main GA and
  random search must also share the same device as each other (record the
  device in run manifests). Its spectral-convergence term divides by the
  second argument (`target`), and silent-audio behavior is strongly
  asymmetric, so always pass candidate first and target second.

## Working rules

- Do not change fixed research parameters or silently alter locked operators.
- Do not change loss or render settings between methods, targets, or operator
  counts without recording it.
- Count evaluations consistently, including initial population and children.
  GA and random search must use the same budget and candidate distribution:
  RS draws i.i.d. `rng.random(n_genes)` in `[0, 1)` per gene (not native
  integer sampling or Latin hypercube) and evaluates every draw without
  caching or duplicate filtering; main-study RS budget is
  `GAConfig().n_evaluations` (20,100 for the current provisional GA defaults;
  this budget must be re-confirmed with the new GA calibration).
- Seed every run, record the seed, and keep RNG-controlled initialization
  reproducible. For main-study pairing, GA and random search on the same cell
  share `SeedSequence([master_seed, test_idx, target_idx, rep_idx])` entropy
  (no method tag, matching calibration) as common random numbers, so RS's
  first `mu` draws equal the GA's initial population. Record seed entropy in
  run summaries/manifests.
- Preserve raw run logs; do not overwrite main results with pilot runs.
  Completed main runs are only reused via `--resume` after job-spec and
  artifact digest verification; never silently overwrite a corrupt completed
  run.
- Main-study reporting uses raw MRSTFT distance only; do not reintroduce
  silence normalization, AUC, or pass-threshold metrics into the primary main
  report without explicit agreement. Main `run` must not expose budget, GA
  config, target-subset, or replicate-count overrides.
- Do not infer finalized design from unfinished modules or draft constants.
- Target generation: main targets must be generated from a frozen
  `TargetGenConfig` version and committed seed into a fresh output directory.
  Calibrate priors/gates/pool size only on pilot seeds and listening checks.
  Never select or replace main targets based on GA, CMA-ES, or random-search
  outcomes. Keep GA- and CMA-calibration targets disjoint from main targets.
  Reserved non-main
  seeds `300, 666, 700, 999` (with `300` = GA tune, `666` = GA holdout,
  `999` = GA budget check, `700` = pilot) must never be used as the main
  target seed. The exploratory v2/v1min pilot seeds `20270311` (v2 Pilot A),
  `20270313` (v2b flat), `20270314` (v1min pilot), `20270315` and `20270316`
  (short-calibration holdout/tune pilots) are reserved non-main seeds (with
  holdout `20270312`); never use any as a main target seed. The new
  method-comparison calibration pilot seeds `20270601` (screen/tune) and
  `20270602` (holdout/confirm) are also reserved non-main seeds and must be
  added to the code seed guards before generating those suites; never use
  either as a main target seed. Do not overwrite v1 target suites or results;
  any new main target suite requires a fresh frozen config, fresh committed
  main seed, fresh output directory, and explicit agreement.
- Update this file when implementation status or settled decisions change.

## Settled archived main-v1min decisions

These decisions apply to the archived four-test main-v1min study. The active
method-comparison study's settled scope and calibration plan are documented
under "Current method-comparison direction (in progress)".

- Render constants: `NOTE_DURATION=1.5`, `RENDER_DURATION=2.0` (2.0 s total
  audio), fixed pitch/velocity unchanged from `lib/synth.py`.
- Target suite: old v1 main targets (`configs/archive/target_gen_main_v1.json`,
  seed `20270101`, `results/targets_main_seed20270101`) are archived with tag
  `main-v1-frozen`. Current canonical generator is v1min (v1 priors + v1
  selection + core-only gates); the frozen `main-v1min` config is
  `configs/target_gen_main_v1min.json`, committed target seed `20270401`,
  target suite `results/targets_main_seed20270401`, and its 320-run campaign
  is `results/main_experiment_v1min_20270402`. Pilot verification suite is
  seed `20270314` in `results/targets_pilot_v1min_seed20270314`; holdout
  `20270312` remains untouched.
- Run seeds and pairing: `run_master_seed=20270402` for main-v1min
  (archived v1 used `20270201`), `rep_idx=0..4`,
  `SeedSequence([run_master_seed, test_idx, target_idx, rep_idx])` shared by GA
  and random search (CRN, no method tag). Bootstrap seed is
  `run_master_seed + 9001` (`20279403` for main-v1min).
- Device: `mps` with 8 workers for both methods, `torch.set_num_threads(1)` per
  worker, locked in campaign manifest.
- Budget and duplicates: 20,100 evaluations per run for both methods; every
  candidate evaluated and logged once with no fitness caching or duplicate
  filtering; exact duplicate native presets are re-evaluated.
- Metric/success criterion: raw MRSTFT distance at the fixed budget
  (`best_so_far[-1]`), raw GA - RS differences with target-cluster bootstrap
  95% CIs, and raw best-so-far curves; parameter error and audio/utilization
  diagnostics are not primary outcomes and never drive target selection or
  tuning.
