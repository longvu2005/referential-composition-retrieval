#!/bin/bash
# GPU3: E071 round 2 (efficient APSI, grid 8, R 128, rank-16 person term): r72a
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch3.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
store=$mine/e017x/per-query/rcr-sigir-e054
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$store E070_Z=$mine/e070/z.pt E070_GEOM=/dev/shm/e058/geometry.pt
say "queue3d start: r72a"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r72a.json $mine/e017x/r72a.out.json > $mine/e017x/logs/r72a.log 2>&1 && say "r72a ok" || say "r72a FAILED"
say "queue3d done"
