# MUMT 621 report

The active class report is written as a non-anonymous ISMIR-style paper on the
uniform-range method-comparison study: GA, uniform random search, and CMA-ES on
Tests 2 and 4 (one and two complete FM pairs). The archived four-test
main-v1min report is preserved locally in `report_main_v1min/` and in git
history under the tag `main-v1min-report-frozen`.

## Draft status

Calibration confirmation and the 240-run main campaign are not yet complete.
By default the report builds with explicitly marked pending placeholders:

```bash
./report/build.sh
```

This writes `tables/per_methods.tex`, `tables/per_contrasts.tex`, and
`tables/macros.tex` in placeholder mode and compiles `report/main.pdf`.

## Final build

After calibration and the main campaign finish, pass the completed main output
directory and, optionally, the frozen protocol JSON so selected-configuration
macros are populated:

```bash
./report/build.sh --results results/<main-output-dir> \
  --protocol configs/main_study_uniform.json
```

The main output directory must contain `main_report.json` and a per-target
summary `per_target.csv` with columns `test_number`, `target_idx`, `ga_mean`,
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
