#!/bin/bash
# GPU1 job queue: E060-S (seed stability of V-core) after r37a: Z-core-s21 (bank e054), V-core-s7/-s21 (bank e060), analysis.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
store=$mine/e017x/per-query/rcr-sigir-e054
while pgrep -f "r37a[.]json" > /dev/null; do sleep 30; done
say "queue1v start: E060-S"
E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$store /venv/main/bin/python -u e042_lab.py $mine/e017x/r38z.json $mine/e017x/r38z.out.json > $mine/e017x/logs/r38z.log 2>&1 && say "r38z ok" || say "r38z FAILED"
E017_BANK=/dev/shm/rcr-sigir-e060 E017_VIEWS=$mine/e041old E017_STORE=$store /venv/main/bin/python -u e042_lab.py $mine/e017x/r38a.json $mine/e017x/r38a.out.json > $mine/e017x/logs/r38a.log 2>&1 && say "r38a ok" || say "r38a FAILED"
/venv/main/bin/python -u e060_seeds.py $store /dev/shm/rcr-sigir-e054 $mine/e017x/e060s.json > $mine/e017x/logs/e060s.log 2>&1 && say "E060-S: $(grep -o '"classification": "[^"]*"' $mine/e017x/e060s.json)" || say "E060-S analysis FAILED"
say "queue1v done"
