#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

../.venv/bin/python build_artifacts.py "$@"
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null

grep -a -E 'Warning|Overfull|undefined' main.log || true
printf 'Built %s/main.pdf\n' "$PWD"
