#!/bin/bash
# GPU1: E071 reference A8-full (full-rank person x patch term; slow implementation) while the efficient version is built.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
store=$mine/e017x/per-query/rcr-sigir-e054
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$store E070_Z=$mine/e070/z.pt E070_GEOM=/dev/shm/e058/geometry.pt
say "queue1h2 start: r71f (A8-full)"
cp e042_lab.py e042_lab_fullrank.py
/venv/main/bin/python -u e042_lab_fullrank.py $mine/e017x/r71f.json $mine/e017x/r71f.out.json > $mine/e017x/logs/r71f.log 2>&1 && say "r71f ok" || say "r71f FAILED"
say "queue1h2 done"
