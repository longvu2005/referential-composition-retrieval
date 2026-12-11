#!/bin/bash
# GPU1 job queue: after r43, PCR-unanch (r42b, fast scoring) so the GPU does not idle while nobody is watching.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
until grep -q "queue1a2 done" $log; do sleep 60; done
say "queue1b2 start: r42b (PCR-unanch, fast scoring)"
E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$mine/e017x/per-query/rcr-sigir-e054 E058_MAPS=/dev/shm/e058 E061_KEYS=$mine/e061/keys.pt \
  /venv/main/bin/python -u e042_lab.py $mine/e017x/r42b.json $mine/e017x/r42b.out.json > $mine/e017x/logs/r42b.log 2>&1 && say "r42b ok" || say "r42b FAILED"
say "queue1b2 done; GPU1 idle"
