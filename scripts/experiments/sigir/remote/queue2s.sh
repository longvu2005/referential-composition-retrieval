#!/bin/bash
# GPU2 job queue: E058 BII-v2 (the full arm, fixed) and E058-I.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$mine/e017x/per-query/rcr-sigir-e054 E058_MAPS=$mine/e058
say "queue2s start: r39 (BII-v2), E058-I"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r39.json $mine/e017x/r39.out.json > $mine/e017x/logs/r39.log 2>&1 && say "r39 ok" || say "r39 FAILED"
/venv/main/bin/python -u e058_inspect.py '{"steps":1000,"loss":"list","rank":16,"readout_lr":3e-5,"bii":{}}' $mine/e058/inspect.json > $mine/e017x/logs/e058i.log 2>&1 && say "E058-I ok" || say "E058-I FAILED"
scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e017x/r39.out.json $mine/e058/inspect.json root@90.84.236.149:$mine/e017x/ 2>/dev/null
say "queue2s done"
