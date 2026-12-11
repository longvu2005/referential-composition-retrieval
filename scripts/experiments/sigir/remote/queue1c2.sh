#!/bin/bash
# GPU1 job queue (replaces queue1b2): after r43, the user-approved single canonical VAL read of V-core (r36v), then PCR-unanch (r42b).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
store=$mine/e017x/per-query/rcr-sigir-e054
until grep -q "queue1a2 done" $log; do sleep 60; done
say "queue1c2 start: r36v (V-core canonical VAL, approved by the user), then r42b"
E017_BANK=/dev/shm/rcr-sigir-e060 E017_VIEWS=$mine/e041old E017_STORE=$store \
  /venv/main/bin/python -u e042_lab.py $mine/e017x/r36v.json $mine/e017x/r36v.out.json --val > $mine/e017x/logs/r36v.log 2>&1 && say "r36v ok (V-core canonical VAL)" || say "r36v FAILED"
E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$store E058_MAPS=/dev/shm/e058 E061_KEYS=$mine/e061/keys.pt \
  /venv/main/bin/python -u e042_lab.py $mine/e017x/r42b.json $mine/e017x/r42b.out.json > $mine/e017x/logs/r42b.log 2>&1 && say "r42b ok" || say "r42b FAILED"
say "queue1c2 done; GPU1 idle"
