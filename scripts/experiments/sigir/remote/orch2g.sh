#!/bin/bash
# GPU2: smoke + E053 TPA-res-joint (r27b); per-query result pushed to GPU1.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
store=$mine/e017x/per-query/rcr-sigir-e022
while pgrep -f "e042_la[b].py" > /dev/null; do sleep 30; done
rm -rf $mine/smoke/pq27b; mkdir -p $mine/smoke/pq27b
E053_GROUND=$mine/e053_ground.pt E017_SEEDS=0 E017_BANK=/dev/shm/rcr-sigir-e022 E017_VIEWS=$mine/e041old E017_STORE=$mine/smoke/pq27b \
  /venv/main/bin/python -u e042_lab.py $mine/smoke/r27bsmoke.json $mine/smoke/r27bsmoke.out.json > $mine/smoke/r27bsmoke.log 2>&1 || { say "r27b smoke FAILED"; exit 1; }
say "r27b smoke ok; TPA-res-joint start"
E053_GROUND=$mine/e053_ground.pt E017_BANK=/dev/shm/rcr-sigir-e022 E017_VIEWS=$mine/e041old E017_STORE=$store \
  /venv/main/bin/python -u e042_lab.py $mine/e017x/r27b.json $mine/e017x/r27b.out.json > $mine/e017x/logs/r27b.log 2>&1 && say "r27b ok" || say "r27b FAILED"
scp -P 10533 -o StrictHostKeyChecking=no -q $store/TPA-res-joint.npz root@90.84.236.149:$store/ && say "TPA-res-joint pushed to GPU1"
