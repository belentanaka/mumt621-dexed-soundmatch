# MUMT 621 report

The active class report is written as a non-anonymous ISMIR-style paper on the
uniform-range method-comparison study: GA, uniform random search, and CMA-ES on
Tests 2 and 4 (one and two complete FM pairs). The archived four-test
main-v1min report is preserved locally in `report_main_v1min/` and in git
history under the tag `main-v1min-report-frozen`.

## Build

The report is built from the completed calibration and 240-run main campaign:

```bash
./report/build.sh \
  --results results/main_experiment_uniform_104_204 \
  --protocol configs/main_study_uniform.json
```

This writes the result tables, macros, and plot data, then compiles
`report/main.pdf`. Running `./report/build.sh` without arguments instead writes
clearly marked pending placeholders for layout checks.

The main output directory contains `main_report.json` and a per-target summary
`per_target.csv` with columns `test_number`, `target_idx`, `ga_mean`,
`random_mean`, `cma_mean`, and `difference_ga_minus_cma`.

The script reads saved analysis artifacts only; it does not recompute
inferential statistics and does not rerun any experiment. It generates:

- `data/curves_test{2,4}.csv` — mean best-so-far curves at the registered
  evaluation checkpoints;
- `data/target_diff_test{2,4}.csv` — per-target primary GA-minus-CMA-ES
  differences;
- `data/per_target.csv` — tracked copy of the per-target summary table;
- `tables/per_methods.tex`, `tables/per_contrasts.tex`,
  `tables/macros.tex` — result tables and numeric macros.

## Files

- `main.tex` — active paper source
- `references.bib` — bibliography
- `figures/` — TikZ/pgfplots figure sources
- `data/`, `tables/` — generated report inputs
- `main.pdf` — compiled report
