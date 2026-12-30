#!/bin/bash
# Gate 1 (standard goals, horizons 5 and 10) and gate 2 (object-reverse shifted goals), stock 3072.
cd /workspace/le-wm || exit 1
export MUJOCO_GL=egl
: > /data/gates.log
run() {
  name=$1; shift
  python3 "$@" > /data/ev_$name.log 2>&1
  s=$(grep -o "success_rate': [0-9.]*" /data/ev_$name.log | tail -1 | grep -o "[0-9.]*$")
  [ -z "$s" ] && s="NONE"
  echo "$(date -u +%H:%M) $name $s" >> /data/gates.log
}
run h5 eval.py --config-name=pusht policy=lewm_stock_s3072 eval.num_eval=300 seed=42 &
run h10 eval.py --config-name=pusht policy=lewm_stock_s3072 eval.num_eval=300 seed=42 plan_config.horizon=10 plan_config.receding_horizon=10 &
run shift10 eval_shift.py policy=lewm_stock_s3072 eval.num_eval=300 seed=42 plan_config.horizon=10 plan_config.receding_horizon=10 &
wait
echo "$(date -u +%H:%M) STAGE1_DONE" >> /data/gates.log
