#!/bin/bash
# GPU1 job queue: E060-C (seeds 3, 11; TRAIN only) after queue1w (E061 r40b).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
store=$mine/e017x/per-query/rcr-sigir-e054
until grep -q "queue1w done" $log; do sleep 60; done
say "queue1x start: E060-C"
E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$store /venv/main/bin/python -u e042_lab.py $mine/e017x/r41z.json $mine/e017x/r41z.out.json > $mine/e017x/logs/r41z.log 2>&1 && say "r41z ok" || say "r41z FAILED"
E017_BANK=/dev/shm/rcr-sigir-e060 E017_VIEWS=$mine/e041old E017_STORE=$store /venv/main/bin/python -u e042_lab.py $mine/e017x/r41a.json $mine/e017x/r41a.out.json > $mine/e017x/logs/r41a.log 2>&1 && say "r41a ok" || say "r41a FAILED"
/venv/main/bin/python -u e060_seeds.py $store /dev/shm/rcr-sigir-e054 $mine/e017x/e060c.json 3,11 > $mine/e017x/logs/e060c.log 2>&1 && say "E060-C: $(grep -o '"classification": "[^"]*"' $mine/e017x/e060c.json)" || say "E060-C analysis FAILED"
say "queue1x done"
