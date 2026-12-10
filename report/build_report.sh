#!/bin/bash
# Re-fetch finished wandb runs, regenerate all figures/tables and rebuild the PDF.
# Usage (from anywhere): report/build_report.sh   -> report/build/main.pdf
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

$PY analysis/fetch_wandb.py
$PY analysis/make_figures.py > /dev/null
$PY analysis/repr_figures.py > /dev/null
$PY analysis/old_stack.py > /dev/null
# gait analysis needs the local run directories (runs/*/vis.html)
if ls ../runs/*/vis.html > /dev/null 2>&1; then
  $PY analysis/gait_analysis.py
fi
$PY analysis/gait_table.py > /dev/null
$PY analysis/gait_tracks.py > /dev/null
mkdir -p build
~/.local/bin/tectonic --keep-logs --outdir build main.tex
echo "PDF: $(pwd)/build/main.pdf"
