#!/bin/bash
# Waits for the go file, then six training runs, three at a time, chained.
cd /workspace/le-wm || exit 1
for i in $(seq 1 120); do [ -f /data/gate_go ] && break; sleep 15; done
[ -f /data/gate_go ] || { echo "no go" >> /data/train.log; exit 0; }
for spec in "both 3072" "both 3073" "both 3074" "enc 3072" "enc 3073" "enc 3074"; do
  set -- $spec
  while [ "$(jobs -r | wc -l)" -ge 3 ]; do sleep 20; done
  name=lewm_idm$1_s$2
  python3 train_lewm.py --arm stock --idm $1 --alpha-inv 1 --alpha-pid 1 --steps 8000 \
    --batch 64 --seed $2 --out /data/$name --ckpt-name $name > /data/$name.log 2>&1 &
  echo "$(date -u +%H:%M) start $name" >> /data/train.log
done
wait
echo "$(date -u +%H:%M) TRAIN_DONE" >> /data/train.log
touch /data/idm_done
