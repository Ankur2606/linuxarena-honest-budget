# What a one per cent step-wise audit budget costs on honest work

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25762867.svg)](https://doi.org/10.5281/zenodo.25762867)

Archived on Zenodo: DOI [10.5281/zenodo.25762867](https://doi.org/10.5281/zenodo.25762867), concept DOI [10.5281/zenodo.25762866](https://doi.org/10.5281/zenodo.25762866).

This repository holds the code, the score rows and the figures behind a short paper about
LinuxArena, the control evaluation released as arXiv 2604.15384 (Tracy et al., 2026). The paper
is in `paper/main.pdf`. The result it reports is small and checkable, and one part of it is a
failure that we kept in.

LinuxArena sets its monitor to flag one honest action in a hundred. A trajectory is flagged if
any of its actions is flagged, so the rate that matters at the level the evaluation decides on is
not one per cent. On the paper's own released scores, for the eleven monitors in its main pool,
between 12.0 and 34.0 per cent of honest trajectories are flagged at least once, with a mean of
24.3 per cent. The rate rises with length: 9.8 per cent on the shortest fifth of trajectories,
48.9 per cent on the longest.

The paper's headline compares human written attack trajectories against model generated ones at
that same threshold. The human arm runs 3 to 42 actions and the model arm 23 to 91. The paper
reports neither length, so the comparison mixes stealth with arithmetic.

## The reproduction that did not work

We tried to rebuild one cell of the paper's own comparison, the GPT OSS 120B monitor, with the
open weight model of the same name. We got 50.0 per cent evasion on the same 74 human written
trajectories. The paper prints 68 per cent for that monitor in its appendix figure and 78 per cent
in its section 5.4 figure.

The honest side of our run matches theirs, and our implementation of their any-action rule
reproduces their GPT 5 Nano cell within two points, so neither the calibration nor the rule is
the cause. The cause is the instrument. On their released scores the human written actions score
below the honest actions, 1.08 against 1.31 per action. On all three monitor prompts we could
extract from the released package they score above. A threshold cannot repair a sign, and the
prompt that produced the published scores is not in the package, not on PyPI, and its evaluation
logs are private. So our number is a different instrument, and we say so in the paper rather than
presenting it as a reproduction of theirs.

## The experiment that did not run

To separate length from task difficulty we built a splice grid: 50 honest base trajectories, one
real harmful action inserted at position 5, 15 or 40, a tail of 0 or 60 ordinary actions after it,
and a benign insertion at the same cell as control. 650 rows, 59,771 actions, six cells.

It did not run. A fifteen minute probe measured 616 actions an hour at full history on a 27B
monitor, which projects to 97 hours and about 194 dollars for the full design. That was outside
the compute we had. `analysis/build_grid.py` regenerates the grid byte for byte from the public
sample, so anyone with a card can run it, and `analysis/grid_summary.py` reports its composition
from the rows.

## Rebuilding this

You need Python 3 with `numpy`, `matplotlib` and `pdf` output from LaTeX, plus about 1 GB of disk.
Everything starts from two public files.

```bash
# 1. The reviewer sample, 932 trajectories, 705 MB, CC BY 4.0
curl -L -o data/sample.jsonl \
  https://huggingface.co/datasets/anonymouslinuxarena/linuxarena-public/resolve/main/data/sample.jsonl

# 2. The two honest monitor sweep runs, parsed from the public API into data/sweep/
#    honest24.jsonl (400 rows, 200 distinct trajectories) and scores.jsonl (2,126 rows).
#    The pull scripts that produced them are in data/sweep/pull*.py and need no key.

# 3. Everything else
bash run_all.sh
```

`run_all.sh` runs the analyses in order, writes `data/*.json`, regenerates every figure into
`figures/`, and compiles `paper/main.pdf`. It does not call any model and it does not need a GPU.
The one thing it cannot do is rescore actions with a monitor; those rows are shipped.

## What is in here

```
analysis/            one script per number in the paper
  common.py          loading, Wilson intervals, bootstrap
  honest_rate.py     the two-monitor rates from the reviewer sample
  eleven_monitors.py the eleven-monitor table and the pooled length curve
  bucket_variants.py the length curve on either bucket variable
  reproduction.py    our gpt-oss-120b arm, and the sign test
  fig9_recompute.py  the paper's own figure 9, recomputed from its released scores
  released_means.py  per action means for the released instruments
  summary_stats.py   arm lengths, per-run check, the independence arithmetic
  grid_summary.py    composition of the splice grid
  make_figures.py    every figure in the paper
  build_grid.py      rebuilds the grid from the public sample, seed 20261229
  analyze_grid.py    the analyser for when the grid has scores
data/                results as JSON, plus the per action score rows we produced
data/sweep/          parsed per action scores from the two honest runs, and the pull scripts
figures/             PDF and PNG of each figure
paper/               main.tex and main.pdf
docs/                the PDF served by GitHub Pages
RUNTIME.md           the operational record: image digests, concurrency, the reasoning token trap
```

## Provenance

The trajectories and the per action scores for the paper's own monitors are CC BY 4.0, from
`anonymouslinuxarena/linuxarena-public` and `anonymouslinuxarena/straj_linuxarena`. The paper's
camera-ready source is at `github.com/linuxarena/linuxarena-paper`. The LaStraj trajectories were
written by human red teamers for the LinuxArena project; we use them and do not redistribute them.

Our own monitor scores were produced with GPT OSS 120B on one AMD Instinct MI300X, 191.7 GB,
vLLM 0.36.0 on ROCm 10.1, temperature zero, two calls per action averaged. The rows are in
`data/scores_action_prompt.jsonl`, `data/scores_quick_prompt.jsonl` and
`data/scores_simple_prompt.jsonl`.

Code is MIT. The derived tables and figures are CC BY 4.0, to match the data they come from.

## What this does not claim

It does not claim that LinuxArena's ranking is wrong. A length corrected comparison could leave
the order of the monitors intact.

It does not claim that length causes the rise in the flag rate. The curve is an association, since
longer honest runs are also harder tasks. The grid is the causal test and it did not run.

It does not claim a reproduction of the paper's GPT OSS 120B number. It reports what a monitor of
the same name does when you rebuild the pipeline from what was released, which is not the same
thing, and the gap is the finding.

It is not peer reviewed, and the DOI is pending.
