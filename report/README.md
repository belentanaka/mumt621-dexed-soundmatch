# MUMT 621 report

The class report is written as a non-anonymous ISMIR-style paper on the
completed main-v1min DX7 sound-matching study.

## Template

The source starts from the official archived ISMIR 2025 LaTeX template:

- https://github.com/ismir/paper_templates_archive/tree/master/2025/latex

`ISMIR2025_template.tex` is the unmodified template kept for provenance;
`main.tex` is the report. `ismir.sty` is the official style file with two
class-report changes only:

1. the ISMIR proceedings running header is removed;
2. the ISMIR copyright/license block is not emitted by `\maketitle`.

The report is non-anonymous and compiled without the `submission` option, so
there are no line numbers or anonymous author block.

## Build

From the repository root:

```bash
./report/build.sh
```

This regenerates the report tables and plot CSV files from the frozen main-v1min
results, then runs `pdflatex`/`bibtex`/`pdflatex`/`pdflatex`. The final PDF is
`report/main.pdf`.

The generated files are:

- `data/curves_test{1..4}.csv` — downsampled mean best-so-far curves from
  `curves.npz` for plot display;
- `data/target_diff_test{1..4}.csv` — per-target GA-minus-RS mean differences
  from `per_target.csv`;
- `data/per_target.csv` — tracked copy of the per-target summary table;
- `tables/per_test.tex`, `tables/trends.tex`, `tables/macros.tex` — LaTeX
  tables and result macros generated from `per_test.csv` and `main_report.json`.

The script does not recompute inferential statistics and does not rerun any
experiment. Raw result files live under the gitignored `results/` directory;
the tracked report data and generated figures make the manuscript
self-contained.

## Files

- `main.tex` — paper source
- `references.bib` — verified bibliography
- `figures/` — TikZ/pgfplots figure sources (included by `main.tex`)
- `data/`, `tables/` — report-only generated inputs
- `main.pdf` — compiled report
