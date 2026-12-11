#!/bin/bash
# GPU1: final-architecture phase on the v3all bank: F-core (+ canonical VAL, 3 fit seeds), F-r0, F-moved, F-core-s7;
# then the comparison of every ablation (GPU2's npz included).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
PY=/venv/main/bin/python
until grep -qE "v3all bank built and checked|v3all bank FAILED|v3all check FAILED" $log; do sleep 60; done
grep -q "v3all bank built and checked" $log || exit 1
while pgrep -f "e042_la[b].py" > /dev/null; do sleep 30; done
store=$mine/e017x/per-query/rcr-sigir-v3all; mkdir -p $store
cp $mine/e017x/per-query/rcr-sigir-e022/B-sgts.npz $store/
say "orch1n start: r28a F-core (+VAL), F-r0, F-moved, F-core-s7 on bank v3all"
E017_BANK=/dev/shm/rcr-sigir-v3all E017_VIEWS=$mine/e041old E017_STORE=$store \
  $PY -u e042_lab.py $mine/e017x/r28a.json $mine/e017x/r28a.out.json --val > $mine/e017x/logs/r28a.log 2>&1 && say "r28a ok" || say "r28a FAILED"
until [ -s $store/F-sent.npz ] && [ -s $store/F-mean.npz ] && [ -s $store/F-noimg.npz ]; do sleep 60; done
E017_BANK=/dev/shm/rcr-sigir-v3all E017_VIEWS=$mine/e041old E017_STORE=$store \
  $PY -u e042_lab.py $mine/e017x/r28c.json $mine/e017x/r28c.out.json > $mine/e017x/logs/r28c.log 2>&1 && say "r28c ok (ablation table)" || say "r28c FAILED"
say "orch1n done"
