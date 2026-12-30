#!/bin/bash
# Nothing depends on a file a human writes: when the training processes are gone, the eval stage starts.
while pgrep -f "train_lew[m].py" > /dev/null; do sleep 30; done
touch /data/idm_done
