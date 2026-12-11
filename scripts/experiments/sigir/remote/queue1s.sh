#!/bin/bash
# GPU1 job queue: E059 X-excl, X-both after orch1r (E058 BII-iso, BII-fixed).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$mine/e017x/per-query/rcr-sigir-e054
until grep -q "orch1r done" $log; do sleep 60; done
say "queue1s start: r35a (X-excl, X-both)"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r35a.json $mine/e017x/r35a.out.json > $mine/e017x/logs/r35a.log 2>&1 && say "r35a ok" || say "r35a FAILED"
say "queue1s done"
