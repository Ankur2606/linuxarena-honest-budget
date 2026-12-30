#!/bin/bash
# Round 2: seeds 3075-3079, paired stock vs idm-both, identical setting to round 1.
cd /workspace/le-wm || exit 1
export MUJOCO_GL=egl
if [ -e /data/round2.lock ]; then echo "already running" >> /data/round2.log; exit 0; fi
touch /data/round2.lock
: > /data/round2.log
: > /data/round2_results.log
for s in 3075 3076 3077 3078 3079; do
  python3 train_lewm.py --arm stock --steps 8000 --batch 64 --seed $s \
    --out /data/lewm_stock_s$s --ckpt-name lewm_stock_s$s > /data/lewm_stock_s$s.log 2>&1 &
  echo "$(date -u +%H:%M) start stock s$s" >> /data/round2.log
  python3 train_lewm.py --arm stock --idm both --alpha-inv 1 --alpha-pid 1 --steps 8000 --batch 64 --seed $s \
    --out /data/lewm_idmboth_s$s --ckpt-name lewm_idmboth_s$s > /data/lewm_idmboth_s$s.log 2>&1 &
  echo "$(date -u +%H:%M) start idm s$s" >> /data/round2.log
done
wait
echo "$(date -u +%H:%M) TRAIN2_DONE" >> /data/round2.log
for s in 3075 3076 3077 3078 3079; do
  for c in stock idmboth; do
    while [ "$(jobs -r | wc -l)" -ge 3 ]; do sleep 20; done
    (
      name=${c}_s$s
      python3 eval.py --config-name=pusht policy=lewm_${c}_s$s eval.num_eval=300 seed=42 \
        plan_config.horizon=10 plan_config.receding_horizon=10 > /data/ev_$name.log 2>&1
      v=$(grep -o "success_rate': [0-9.]*" /data/ev_$name.log | tail -1 | grep -o "[0-9.]*$")
      [ -z "$v" ] && v="NONE"
      echo "$(date -u +%H:%M) $name $v" >> /data/round2_results.log
    ) &
  done
done
wait
echo "$(date -u +%H:%M) ROUND2_DONE" >> /data/round2_results.log
rm -f /data/round2.lock
