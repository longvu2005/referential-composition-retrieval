#!/bin/bash
# GPU1: smoke + E053 TPA-res (r27a); then, once GPU2's TPA-transfer is here, r25c (cross comparison incl. TPA-res).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
PY=/venv/main/bin/python
store=$mine/e017x/per-query/rcr-sigir-e022
rm -rf $mine/smoke/pq27; mkdir -p $mine/smoke/pq27
E053_GROUND=$mine/e053_ground.pt E017_SEEDS=0 E017_BANK=/dev/shm/rcr-sigir-e022 E017_VIEWS=$mine/e041old E017_STORE=$mine/smoke/pq27 \
  $PY -u e042_lab.py $mine/smoke/r27smoke.json $mine/smoke/r27smoke.out.json > $mine/smoke/r27smoke.log 2>&1 || { say "r27 smoke FAILED"; exit 1; }
say "r27 smoke ok; r27a TPA-res start"
E053_GROUND=$mine/e053_ground.pt E017_BANK=/dev/shm/rcr-sigir-e022 E017_VIEWS=$mine/e041old E017_STORE=$store \
  $PY -u e042_lab.py $mine/e017x/r27a.json $mine/e017x/r27a.out.json > $mine/e017x/logs/r27a.log 2>&1 && say "r27a ok" || say "r27a FAILED"
until [ -s $store/TPA-joint.npz ] && [ -s $store/TPA-transfer.npz ]; do sleep 60; done
say "r25c: cross comparison of all E053 arms"
E053_GROUND=$mine/e053_ground.pt E017_BANK=/dev/shm/rcr-sigir-e022 E017_VIEWS=$mine/e041old E017_STORE=$store \
  $PY -u e042_lab.py $mine/e017x/r25c.json $mine/e017x/r25c.out.json > $mine/e017x/logs/r25c.log 2>&1 && say "r25c ok" || say "r25c FAILED"
say "orch1l done"
