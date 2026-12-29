#!/usr/bin/env bash
# Rebuild every table and figure in the paper from the shipped score rows.
# Needs: python3 with numpy and matplotlib, and pdflatex.
# The one input not shipped is data/sample.jsonl (705 MB, public, one curl away).
set -euo pipefail
cd "$(dirname "$0")"

echo "== analysis"
if [ -f data/sample.jsonl ]; then
  python3 analysis/honest_rate.py
  python3 analysis/released_means.py
else
  echo "   data/sample.jsonl not present, skipping the two-monitor reviewer-sample rates"
  echo "   fetch it with:"
  echo "   curl -L -o data/sample.jsonl https://huggingface.co/datasets/anonymouslinuxarena/linuxarena-public/resolve/main/data/sample.jsonl"
fi
python3 analysis/eleven_monitors.py
python3 analysis/bucket_variants.py
python3 analysis/reproduction.py
python3 analysis/fig9_recompute.py
python3 analysis/summary_stats.py

if [ -f data/grid.jsonl ]; then
  python3 analysis/grid_summary.py
else
  echo "   data/grid.jsonl not present, using the shipped composition summary"
  echo "   rebuild the grid with: python3 analysis/build_grid.py  (needs data/sample.jsonl)"
fi

echo "== figures"
python3 analysis/make_figures.py

echo "== paper"
cd paper
pdflatex -interaction=nonstopmode main.tex >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
cd ..
cp paper/main.pdf docs/paper.pdf
echo "done: paper/main.pdf"
