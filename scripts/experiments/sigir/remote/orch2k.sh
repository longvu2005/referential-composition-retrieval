#!/bin/bash
# GPU2: r33b (E057 S-rho-raw, S-rho, S-lin) on bank e054; push per-query files to GPU1 for r33c.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
store=$mine/e017x/per-query/rcr-sigir-e054
say "orch2k start: r33b"
E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$store E057_GLOBAL=$mine/e057/scene-index.pt \
  /venv/main/bin/python -u e042_lab.py $mine/e017x/r33b.json $mine/e017x/r33b.out.json > $mine/e017x/logs/r33b.log 2>&1 && say "r33b ok" || say "r33b FAILED"
for n in S-rho-raw S-rho S-lin; do scp -P 10533 -o StrictHostKeyChecking=no -q $store/$n.npz root@90.84.236.149:$store/ && say "$n pushed"; done
scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e017x/r33b.out.json $mine/e017x/logs/r33b.log root@90.84.236.149:$mine/e017x/
say "orch2k done"
