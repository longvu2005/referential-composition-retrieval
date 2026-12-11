#!/bin/bash
# GPU3: E071 round 3 (after queue3d) (efficient APSI, grid 8, R 128, rank-16 person term): r73a
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch3.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
store=$mine/e017x/per-query/rcr-sigir-e054
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$store E070_Z=$mine/e070/z.pt E070_GEOM=/dev/shm/e058/geometry.pt
until grep -q "queue3d done" $log; do sleep 60; done
say "queue3e start: r73a"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r73a.json $mine/e017x/r73a.out.json > $mine/e017x/logs/r73a.log 2>&1 && say "r73a ok" || say "r73a FAILED"
say "queue3e done"
