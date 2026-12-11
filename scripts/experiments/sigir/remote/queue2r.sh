#!/bin/bash
# GPU2 job queue: report-only canonical VAL of BII (E058) after queue2q.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$mine/e017x/per-query/rcr-sigir-e054 E058_MAPS=$mine/e058
until grep -q "queue2q done" $log; do sleep 30; done
say "queue2r start: r37b (BII VAL, report only)"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r37b.json $mine/e017x/r37b.out.json --val > $mine/e017x/logs/r37b.log 2>&1 && say "r37b ok" || say "r37b FAILED"
scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e017x/r37b.out.json root@90.84.236.149:$mine/e017x/
say "queue2r done"
