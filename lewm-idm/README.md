# Inverse dynamics on replay data: harness validation and a preliminary paired test

This is the working directory for a one night attempt to reconcile two 2026 papers that disagree about
whether an inverse-dynamics auxiliary loss helps a JEPA world model learn from replay data alone:

- SLIM, arXiv 2610.03137: 0.003 to 0.348 on its own benchmark, 0.53 to 0.83 on PushT at action horizon 10.
- A2-JEPA, arXiv 2612.28528: 23.9 to 23.6 per cent on shifted Meta-World goals, i.e. nothing.

Read `REPORT.md` (or `REPORT.pdf`). The short version: the evaluation harness was validated against the
released LeWM weights and runs about ten points below the published pair while preserving the ordering, so
it is usable for comparisons and not for absolute claims. The paired test of the inverse-dynamics head over
three seeds gives 4.89 stock against 9.0 treated, a 4.11 point gain that is smaller than the seed spread,
so it is reported as preliminary. The shifted-goal arm returned zero over 300 episodes and was not run.

## Contents

| path | what it is |
| --- | --- |
| `code/idm.py` | the inverse-dynamics head and its two loss terms, as published in SLIM Section 4 |
| `code/train_lewm.py` | training for every arm; `--idm none\|enc\|both`, `--alpha-inv`, `--alpha-pid`, `--device` |
| `code/eval_shift.py` | object-reverse shifted-goal evaluation on PushT |
| `code/remap_official.py` | loads the released LeWM checkpoint into this library version, with the key mapping and a strict load |
| `code/diag.py` | the secondary readouts: fixed-pair loss, action response, position probe |
| `scripts/` | the chain scripts that ran the gates, the training and the evaluations on the card |
| `results/eval_results.jsonl` | every evaluation number, one JSON object per cell |
| `results/gates.log`, `results/arm_results.log` | the gate and arm results as they were written during the night |
| `figs/` | the four figures in the report, each drawn from the numbers above |
| `code/make_figs.py` | the script that draws them |

## Reproducing

Everything ran inside a `rocm/pytorch` container on one MI300X with the LeWM repository at `/workspace/le-wm`
and the released PushT replay at `/data/pusht_expert_train.h5`.

```
# gate 1, harness validation against the released weights
python3 code/remap_official.py                      # writes checkpoints/lewm_pusht_remapped
python3 eval.py --config-name=pusht policy=lewm_pusht_remapped eval.num_eval=300 seed=42
python3 eval.py --config-name=pusht policy=lewm_pusht_remapped eval.num_eval=300 seed=42 \
    plan_config.horizon=10 plan_config.receding_horizon=10

# arm 1, three seeds
python3 code/train_lewm.py --arm stock --idm both --alpha-inv 1 --alpha-pid 1 \
    --steps 8000 --batch 64 --seed 3072 --out /data/lewm_idmboth_s3072 --ckpt-name lewm_idmboth_s3072
python3 eval.py --config-name=pusht policy=lewm_idmboth_s3072 eval.num_eval=300 seed=42 \
    plan_config.horizon=10 plan_config.receding_horizon=10
```

Evaluation reports `success_rate` as a percentage, not a fraction: 0.3333 in a log is one success in three
hundred, not thirty-three per cent.
