#!/bin/bash
# GPU1 overnight: E053 r25a (TPA-ctx, TPA-gonly); then, once GPU2's r25b arms are here, the cross comparison r25c.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
PY=/venv/main/bin/python
while pgrep -f "e042_la[b].py" > /dev/null; do sleep 30; done
store=$mine/e017x/per-query/rcr-sigir-e022
say "orch1j start: E053 r25a (TPA-ctx, TPA-gonly; SGTS views)"
E053_GROUND=$mine/e053_ground.pt E017_BANK=/dev/shm/rcr-sigir-e022 E017_VIEWS=$mine/e041old E017_STORE=$store \
  $PY -u e042_lab.py $mine/e017x/r25a.json $mine/e017x/r25a.out.json > $mine/e017x/logs/r25a.log 2>&1 && say "r25a ok" || say "r25a FAILED"
until [ -s $store/TPA-joint.npz ] && [ -s $store/TPA-joint-0.3.npz ]; do sleep 60; done
say "r25c: cross comparison of all E053 arms"
E053_GROUND=$mine/e053_ground.pt E017_BANK=/dev/shm/rcr-sigir-e022 E017_VIEWS=$mine/e041old E017_STORE=$store \
  $PY -u e042_lab.py $mine/e017x/r25c.json $mine/e017x/r25c.out.json > $mine/e017x/logs/r25c.log 2>&1 && say "r25c ok" || say "r25c FAILED"
say "orch1j done"
