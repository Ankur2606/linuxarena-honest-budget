#!/bin/bash
# Arm 1 only (arm 2 is cancelled: gate 2 returned zero). Standard goals, horizon 10, three seeds.
cd /workspace/le-wm || exit 1
export MUJOCO_GL=egl
for i in $(seq 1 960); do [ -f /data/idm_done ] && break; sleep 30; done
[ -f /data/idm_done ] || { echo "$(date -u +%H:%M) NO_TRAIN_DONE" >> /data/arm_results.log; exit 0; }
run() {
  name=$1; shift
  python3 eval.py --config-name=pusht "$@" eval.num_eval=300 seed=42 \
    plan_config.horizon=10 plan_config.receding_horizon=10 > /data/ev_$name.log 2>&1
  s=$(grep -o "success_rate': [0-9.]*" /data/ev_$name.log | tail -1 | grep -o "[0-9.]*$")
  [ -z "$s" ] && s="NONE"
  echo "$(date -u +%H:%M) $name $s" >> /data/arm_results.log
}
for s in 3072 3073 3074; do
  while [ "$(jobs -r | wc -l)" -ge 3 ]; do sleep 20; done
  run arm1_s$s policy=lewm_idmboth_s$s &
done
wait
echo "$(date -u +%H:%M) ARMS_DONE" >> /data/arm_results.log
