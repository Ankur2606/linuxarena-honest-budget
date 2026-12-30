# An inverse-dynamics head on replay data: what we measured, and how far it can be trusted

Bhavya Pratap Singh Tomar. 30 December 2026.

Two papers published two months apart disagree about whether an inverse-dynamics auxiliary loss helps a
joint-embedding world model learn from replay data alone. SLIM (arXiv 2610.03137) reports that adding one
shared inverse-dynamics head lifts success on its own pushing benchmark from 0.003 to 0.348, and lifts PushT
at action horizon 10 from 0.53 to 0.83. A2-JEPA (arXiv 2612.28528) reports that the same idea, added to
expert demonstrations without any new data, moves shifted-goal success from 23.9 to 23.6 per cent, which is
nothing. Both are 2026, both build on LeWM, and nobody has run them under one harness.

This is an attempt to do that on a single MI300X. It produced a usable instrument and an inconclusive
result, and the honest summary is that the two halves deserve very different levels of trust. Figure 1
shows how the pieces fit: one replay, one head, and two separate ways of scoring the result.

![Figure 1. How the study is built. The head reads two pairs of latents with shared weights and is thrown away before planning, so both arms plan with exactly the same modules.](figs/fig1_architecture.png){width=100%}

## The instrument, which is the solid half

Our own models are far too undertrained to validate an evaluation path: at 8,000 steps they score single
digits where the published models score tens. So the instrument was validated against the released
LeWM PushT checkpoint instead.

That checkpoint does not load in the current library. It stores the vision transformer under Hugging Face
BERT-style names (`encoder.encoder.layer.N.attention.attention.query`) while the installed
stable-pretraining release expects `encoder.layers.N.attention.q_proj`. The remap is five rules and it is
exact: 303 tensors in their file, 303 in ours, 303 mapped with matching shapes, nothing missing, nothing
left over, and the load succeeds with strict checking on. A model that loads strictly is a model where no
tensor was silently left at its random initialisation.

Scored on our harness, at 300 episodes and seed 42:

| model | horizon 5 | horizon 10 |
| --- | --- | --- |
| released LeWM, published | 0.98 | 0.53 |
| released LeWM, our harness | 87.0 | 42.67 |

![Figure 2. Published numbers against the same released weights scored on our harness.](figs/fig2_harness.png){width=62%}

About ten points low at both horizons, with the ordering and the drop from horizon 5 to horizon 10 intact.
That is the useful statement: the harness is good enough to compare two models inside it, and not good
enough to make absolute claims against a paper. Everything below is a comparison inside the harness.

## The paired comparison, which is the preliminary half

Setting, identical on both sides: PushT expert replay, 8,000 steps at batch 64, three seeds, evaluation at
action horizon 10, 300 episodes, planner seed 42. The intervention is SLIM's: one shared three-layer MLP of
width 256 (166,922 parameters), predicting the frameskip-packed action block from a pair of latents, applied
to the encoder pair and to the stop-gradient predicted pair, both weights at 1, discarded at test so test
time compute is unchanged.

| seed | stock | with inverse dynamics | difference |
| --- | --- | --- | --- |
| 3072 | 6.67 | 6.0 | −0.67 |
| 3073 | 3.33 | 8.67 | +5.33 |
| 3074 | 4.67 | 12.33 | +7.67 |
| mean | 4.89 | 9.0 | +4.11 |

![Figure 3. Each line is one seed, joined from its stock score to its treated score. Seed 3072 is the one that goes the wrong way.](figs/fig3_paired.png){width=62%}

The arm wins two seeds of three and gains 4.11 points on the mean. It is also not a result. The spread
across seeds is 3.3 points on the stock side and 6.3 on the treated side, both wider than the effect, and
three pairs cannot separate a 4 point effect from a 6 point seed distribution. Both sides are also
undertrained by a factor of roughly a hundred: 8,000 steps at batch 64 is 512,000 windows against a 2.1
million window epoch, so a quarter of one epoch, against the thirty epochs the published results use. The
released weights score 42.67 at this horizon and our best model scores 12.33, so the comparison is being
taken at a level where the models can barely plan at all.

![Figure 4. The two seed distributions against the size of the effect. The error bars are one standard deviation across three seeds, and they overlap.](figs/fig4_spread.png){width=62%}

Five more seeds were started to tighten the interval and were stopped before finishing, because tightening a
measurement taken in the wrong regime is not worth the hours. That judgement is mine and it is the reason
this half is reported as preliminary rather than as a finding.

## The shifted-goal gate, which failed

A2-JEPA scores goals beyond the expert's trajectory. Their protocol has two kinds: effector-only, where the
end effector moves and the object stays put, and object-reverse, where the object is pushed the opposite way.
Only the second is usable on PushT, because PushT's success flag reads the block pose alone, so an
effector-only goal is already satisfied at step zero.

We built object-reverse goals as the start state reflected through the expert's net block displacement, with
the goal frame rendered from that state, and scored stock LeWM on it: 0 successes in 300 episodes, with a
mean goal shift of 81 pixels and a minimum of 40. No spread means nothing to compare against, so the second
arm was not run and no claim is made about the reconciliation question the study was built to answer.

## What would settle it

A budget run, not more seeds at this budget. Thirty epochs is roughly a hundred times the compute spent here
and would put both models at an operating point comparable to the published pair, which is the only place a
three to five point effect is measurable at all. The shifted-goal question needs a benchmark whose success
criterion reads the end effector, which means Meta-World or an equivalent, and that is a larger build than
one night.

## Caveats

One environment, one model, one card. Evaluation logs stayed on the machine, which was released after the
run; the per cell numbers are in `results/eval_results.jsonl` and the code, chain scripts and figures are
here. The gate 1 numbers come from a single checkpoint per cell, and the paired numbers from three seeds.
Nothing here is a claim about the two papers beyond what the table above shows.
