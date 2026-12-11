#!/bin/bash
# GPU2 overnight: E053 r25b (TPA-joint, TPA-joint-0.3) after PGA-rel; per-query results pushed to GPU1.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
while pgrep -f "e042_la[b].py" > /dev/null; do sleep 30; done
store=$mine/e017x/per-query/rcr-sigir-e022
say "orch2e start: E053 r25b (TPA-joint, TPA-joint-0.3; SGTS views)"
E053_GROUND=$mine/e053_ground.pt E017_BANK=/dev/shm/rcr-sigir-e022 E017_VIEWS=$mine/e041old E017_STORE=$store \
  /venv/main/bin/python -u e042_lab.py $mine/e017x/r25b.json $mine/e017x/r25b.out.json > $mine/e017x/logs/r25b.log 2>&1 && say "r25b ok" || say "r25b FAILED"
for n in TPA-joint TPA-joint-0.3; do
  scp -P 10533 -o StrictHostKeyChecking=no -q $store/$n.npz root@90.84.236.149:$store/ && say "$n pushed to GPU1"
done
scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e017x/r25b.out.json $mine/e017x/logs/r25b.log root@90.84.236.149:$mine/e017x/ 2>/dev/null
say "orch2e done"
