#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

../.venv/bin/python build_artifacts.py "$@"
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
bibtex main >/dev/null || true
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null

# Recover from a stale/empty bibliography pass and ensure cross-references resolve.
for _ in 1 2 3; do
  if ! grep -aq 'undefined' main.log; then
    break
  fi
  bibtex main >/dev/null || true
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
done
if grep -aq 'undefined' main.log; then
  echo "error: unresolved citations or references remain in main.log" >&2
  exit 1
fi

grep -a -E 'Warning|Overfull|Underfull|undefined' main.log || true
printf 'Built %s/main.pdf\n' "$PWD"
