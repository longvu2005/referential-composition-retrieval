#!/bin/bash
# GPU1: E058 BII-iso, BII-fixed once orch1q is done and GPU2 has pushed the TRAIN maps to /dev/shm/e058.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$mine/e017x/per-query/rcr-sigir-e054 E058_MAPS=/dev/shm/e058
until grep -q "orch1q done" $log && [ -f /dev/shm/e058/READY ]; do sleep 60; done
say "orch1r start: r34b (BII-iso, BII-fixed)"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r34b.json $mine/e017x/r34b.out.json > $mine/e017x/logs/r34b.log 2>&1 && say "r34b ok" || say "r34b FAILED"
say "orch1r done"
