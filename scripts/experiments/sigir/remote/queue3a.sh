#!/bin/bash
# GPU3 (RTX 3060, :17262) job queue: E066 dump of G-core held-out scores (r45), then E064 part B (r44b: NP-s7, NP-s21) once the maps have arrived.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
mkdir -p $mine/e017x/logs; log=$mine/e017x/logs/orch3.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
store=$mine/e017x/per-query/rcr-sigir-e054
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$store
until [ -f $mine/crops-train-val/.ready ]; do sleep 30; done
say "queue3a start: r45 (E066 dump)"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r45.json $mine/e017x/r45.out.json > $mine/e017x/logs/r45.log 2>&1 && say "r45 ok" || say "r45 FAILED"
until [ -f /dev/shm/e058/.ready ]; do sleep 60; done
export E058_MAPS=/dev/shm/e058 E061_KEYS=$mine/e061/keys.pt
say "r44b start (NP-s7, NP-s21)"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r44b.json $mine/e017x/r44b.out.json > $mine/e017x/logs/r44b.log 2>&1 && say "r44b ok" || say "r44b FAILED"
say "queue3a done"
