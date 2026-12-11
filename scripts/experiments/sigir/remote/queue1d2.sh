#!/bin/bash
# GPU1 job queue (replaces queue1c2): after r43, V-core canonical VAL (user-approved), then E064/E065 (smoke, r44).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
store=$mine/e017x/per-query/rcr-sigir-e054
until grep -q "queue1a2 done" $log; do sleep 60; done
say "queue1d2 start: r36v (V-core VAL), then E064/E065 r44"
E017_BANK=/dev/shm/rcr-sigir-e060 E017_VIEWS=$mine/e041old E017_STORE=$store \
  /venv/main/bin/python -u e042_lab.py $mine/e017x/r36v.json $mine/e017x/r36v.out.json --val > $mine/e017x/logs/r36v.log 2>&1 && say "r36v ok (V-core canonical VAL)" || say "r36v FAILED"
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$store E058_MAPS=/dev/shm/e058 E061_KEYS=$mine/e061/keys.pt
/venv/main/bin/python -u e042_lab.py $mine/e017x/r44smoke.json /tmp/r44smoke.out.json > $mine/e017x/logs/r44smoke.log 2>&1
grep -q "smoke-PAR cross-fit" $mine/e017x/logs/r44smoke.log || { say "E065 smoke FAILED"; exit 1; }
rm -f $store/smoke-PAR.npz; say "E065 smoke ok: $(grep learned $mine/e017x/logs/r44smoke.log | cut -c1-200)"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r44.json $mine/e017x/r44.out.json > $mine/e017x/logs/r44.log 2>&1 && say "r44 ok" || say "r44 FAILED"
say "queue1d2 done"
