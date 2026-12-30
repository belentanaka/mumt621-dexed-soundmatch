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

All three searches are implemented with pymoo 0.6.2.1 in
`lib/search/random.py`, `lib/search/ga.py`, and `lib/search/cma.py`, sharing
`lib/search/common.py`: `RandomSearch` wraps pymoo's `RandomSearch`, `GASearch`
uses pymoo's `GA` with tournament selection, SBX, polynomial mutation, fitness
survival, and duplicate elimination disabled, and `CMASearch` uses a pymoo
`Algorithm` adapter with the pycma numerical engine for exact-budget partial
generations and IPOP restarts. The legacy custom search implementations and
archived experiment/calibration/analysis code have been removed from the
working tree (recoverable from git history; exact legacy source at commit
`08784d2`) and are not used by the new method-comparison study. GA and random
search remain CRN-paired (matching first populations); CMA-ES uses its own
recorded RNG stream. The primary contrast is GA - CMA-ES, with GA - RS and
CMA - RS as reference contrasts. Primary reporting remains raw MRSTFT distance
at the fixed budget, with per-test results for the one-pair and two-pair
conditions; no four-level operator-count trend is claimed.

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
the pymoo-backed search modules `lib/search/random.py`, `lib/search/ga.py`,
`lib/search/cma.py`, `lib/search/common.py`, and their split unit tests are
implemented.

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

The working tree contains the active method-comparison infrastructure and the
shared scientific modules. The legacy custom search implementations and the
archived experiment/calibration/analysis code were removed from the working
tree; exact legacy source remains recoverable from git commit `08784d2` (and
earlier history), while frozen results and report artifacts remain in place.

Active modules and tests:

- `lib/synth.py`: `Synth` wrapper around `DexedSynth`; centralizes render
  constants (`SAMPLE_RATE=44100`, `MIDI_NOTE=60`, `VELOCITY=100`,
  `NOTE_DURATION=1.5`, `RENDER_DURATION=2.0`) and exposes `load_patch`,
  `load_preset`, and `render`. The 2-second render profile is unchanged.
- `tests/smoke_test.py`: standalone smoke script checking self-loss and
  contrast loss.
- `lib/param_space.py`: `ParamSpace` over the fixed base `Preset`, with
  normalized-genome decode/encode quantization and fixed-field handling.
  Tests: `tests/test_param_space.py`.
- `lib/base_preset.py`: canonical fixed base preset fixing DX7 algorithm 0,
  feedback 0, transpose 24, neutral LFO/pitch/scaling fields, and silent
  operators 5-6.
- `lib/targets/`: canonical v1min deterministic target generation.
  - `config.py`: `TargetPriorConfig`, `TargetGenConfig`, validation,
    serialization, reserved-seed constants, and `validate_seed_for_config`.
  - `quality.py`: pure-NumPy target feature extraction and minimal core-only
    gates.
  - `sampling.py`: deterministic native-preset sampling, candidate RNGs,
    native keys, and diversity descriptors.
  - `evaluation.py`: `CandidateOutcome` and parallel candidate-pool evaluation.
  - `selection.py`: stratified diversity selection, pool summaries, and
    `TargetGenerationError`.
  - `generation.py`: canonical target-suite orchestration, manifests, and
    schema-v1 artifacts.
  `configs/target_gen_pilot_v1min.json` and
  `configs/target_gen_main_v1min.json` are the frozen pilot/main configs.
  `exp/generate_targets.py` is the target-generation CLI. Tests live under
  `tests/targets/`.
- `lib/evaluator.py`: `MRSTFTLossSpec`, `build_mrstft_loss`,
  `TargetEvaluator`, trace validation, and `BestSoFarLogger`. Candidate audio
  is always passed first to the frozen auraloss loss configuration; candidate
  losses are never cached. Tests: `tests/test_evaluator.py`.
- `lib/search/common.py`: shared pymoo `Problem` adapter (`_ObjectiveProblem`),
  normalized-genome constants, validators, and result helpers for the active
  searches. Every candidate is evaluated and counted once with no caching or
  duplicate filtering.
- `lib/search/random.py`: pymoo-backed `RandomSearch`, `RandomSearchConfig`,
  and `RandomSearchResult`; default budget 40,000 evaluations; uses a
  budget-dividing batch size. Tests: `tests/search/test_random.py`.
- `lib/search/ga.py`: pymoo-backed `GASearch`, `GAConfig`,
  `GAGenerationRecord`, and `GAResult`; uses pymoo `GA` with tournament
  selection, SBX, polynomial mutation, fitness survival, duplicate elimination
  disabled, and exact-budget validation. Defaults: 40,000 evaluations,
  `pop_size=200`, `n_offsprings=200`, `tournament_pressure=2`,
  `crossover_prob_var=0.5`, `sbx_eta=15`, `mutation_prob=1.0`,
  `mutation_prob_var=None` (pymoo automatic `1/N`), `mutation_eta=20`, giving
  200 initial evaluations plus 199 offspring generations of 200. Tests:
  `tests/search/test_ga.py`.
- `lib/search/cma.py`: pymoo `Algorithm` adapter (`CMASearch`, `CMAConfig`,
  `CMAResult`, `CMAGenerationRecord`) using pycma (`cma` 4.6.0) as numerical
  engine with `BoundTransform`, injected-Generator `randn`, exact evaluation
  budget including partial final batches (not used for CMA state updates), and
  `"none"`/`"ipop"` restarts; BIPOP is not implemented. Defaults: 40,000
  evaluations, `population_size=None`, `sigma0=0.1`. Tests:
  `tests/search/test_cma.py`.
- The earlier all-in-one `lib/pymoo_search.py` and the legacy archive/shims
  were removed. All active searches live in `lib/search/` using pymoo
  0.6.2.1. GA and random search share a matching initial population under the
  same seed (CRN); CMA-ES uses its own recorded RNG stream.
- `report/`: archived class report reading frozen main-v1min results; report
  building does not rerun any experiment.
- Archived main-v1min campaign results remain in
  `results/main_experiment_v1min_20270402` with target suite
  `results/targets_main_seed20270401`; those artifacts are frozen and must not
  be overwritten.

For the active method-comparison study, calibration runners, campaign
integration, analysis, report updates, fresh pilot suites, and the new main
run seed/output directory remain to be implemented.

## Environment and commands

- Use `.venv` with Python 3.12.16. Do not use the system Python for the project.
- Installed core packages: `dexed-py 0.3.0`, `DEAP 1.4.4`, `auraloss 0.4.0`,
  `torch 2.16.0`, `numpy 2.5.5`, `cma 4.6.0`, and `pymoo 0.6.2.1`.
- Activate: `source .venv/bin/activate`.
- Once code imports local `lib` modules, the repository root must be on the
  import path (for example `PYTHONPATH=.`) or the project must be installed.
  The target-generation CLI inserts the repository root itself.
- Run the smoke script from the repository root:
  `.venv/bin/python tests/smoke_test.py`.
- Run the active search test suites:
  `PYTHONPATH=. .venv/bin/python -m unittest tests.search.test_random
  tests.search.test_ga tests.search.test_cma -v`.
- Run the evaluator and shared-infrastructure test suites:
  `PYTHONPATH=. .venv/bin/python -m unittest tests.test_evaluator
  tests.test_param_space -v`.
- Run the target test suites:
  `PYTHONPATH=. .venv/bin/python -m unittest tests.targets.test_config
  tests.targets.test_quality tests.targets.test_sampling
  tests.targets.test_evaluation tests.targets.test_selection
  tests.targets.test_generation -v`.
- Generate v1min pilot targets (fresh non-main seed/output directory; example
  uses reserved pilot seed `20270314`):
  `.venv/bin/python exp/generate_targets.py --seed 20270314 --config
  configs/target_gen_pilot_v1min.json --out-dir
  results/targets_pilot_v1min_seed20270314 --workers 8`.
- Old v1 main target generation is archived at tag `main-v1-frozen`
  (`configs/archive/target_gen_main_v1.json`). The frozen main-v1min config is
  `configs/target_gen_main_v1min.json`; its target suite is
  `results/targets_main_seed20270401` (seed `20270401`).
  `.venv/bin/python exp/generate_targets.py --seed 20270401 --config
  configs/target_gen_main_v1min.json --out-dir
  results/targets_main_seed20270401 --workers 8` reproduces it.
- Archived main-v1min experiment and GA-calibration CLIs
  (`exp/run_experiment.py`, `exp/calibrate_ga.py`, `lib/experiment.py`,
  `lib/experiment_analysis.py`, `lib/ga_calibration.py`) and the legacy search
  implementations were removed from the working tree. Their frozen results
  and report remain in `results/` and `report/`; to run their old code, check
  out commit `08784d2` (or use the archived results directly).
- auraloss 0.4.0 provides `MultiResolutionSTFTLoss`, not
  `MultiScaleSTFTLoss`. The final spectral loss is settled to the default
  `MultiResolutionSTFTLoss(sample_rate=44100)` settings recorded in
  `MRSTFTLossSpec` (see `lib/evaluator.py`), verified bit-identical to
  auraloss defaults. Use these same settings for calibration, main GA, random
  search, CMA-ES, and final evaluation; all methods must share the same device
  and this loss configuration. Its spectral-convergence term divides by the
  second argument (`target`), and silent-audio behavior is strongly
  asymmetric, so always pass candidate first and target second.

## Working rules

- Do not change fixed research parameters or silently alter locked operators.
- Do not change loss or render settings between methods, targets, or operator
  counts without recording it.
- Count evaluations consistently, including initial population and children.
  All active methods (GA, random search, CMA-ES) use the same 40,000-evaluation
  budget per main run and the same synthetic candidate distribution for RS/GA
  initialization: uniform in `[0, 1]^N`, no native integer sampling or Latin
  hypercube. Evaluate every candidate without caching or duplicate filtering;
  keep `eliminate_duplicates=False` for the pymoo GA. GA evaluation count must
  satisfy `n_evaluations = pop_size + n_generations * n_offsprings`; CMA-ES
  consumes any final partial batch without a state update.
- Seed every run, record the seed, and keep RNG-controlled initialization
  reproducible. For main-study pairing, GA and random search on the same cell
  share `SeedSequence([master_seed, test_idx, target_idx, rep_idx])` entropy
  (no method tag) as common random numbers, so RS's first `pop_size` draws
  equal the GA's initial population. CMA-ES uses its own recorded method-tagged
  RNG stream. Record seed entropy in run summaries/manifests.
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
