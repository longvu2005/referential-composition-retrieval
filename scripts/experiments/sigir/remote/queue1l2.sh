#!/bin/bash
# GPU1: E071 round 4 (R1 diagnostic: mask others), after queue1k2 (efficient APSI, grid 8, R 128, rank-16 person term): r74b
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
store=$mine/e017x/per-query/rcr-sigir-e054
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$store E070_Z=$mine/e070/z.pt E070_GEOM=/dev/shm/e058/geometry.pt
until grep -q "queue1k2 done" $log; do sleep 60; done
say "queue1l2 start: r74b"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r74b.json $mine/e017x/r74b.out.json > $mine/e017x/logs/r74b.log 2>&1 && say "r74b ok" || say "r74b FAILED"
say "queue1l2 done"
