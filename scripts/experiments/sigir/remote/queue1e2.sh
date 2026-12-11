#!/bin/bash
# GPU1 job queue: E064/E065 part A (r44a: PAR, PAR-shuf, NP-mask); part B runs on GPU3 (queue3a.sh).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
store=$mine/e017x/per-query/rcr-sigir-e054
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$store E058_MAPS=/dev/shm/e058 E061_KEYS=$mine/e061/keys.pt
say "queue1e2 start: r44a (PAR, PAR-shuf, NP-mask)"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r44a.json $mine/e017x/r44a.out.json > $mine/e017x/logs/r44a.log 2>&1 && say "r44a ok" || say "r44a FAILED"
say "queue1e2 done"
