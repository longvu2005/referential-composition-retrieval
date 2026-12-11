#!/bin/bash
# GPU1 job queue (single GPU after GPU2 was lost): after E060-C (queue1y), E061 r43: Z-core-fs, PCR-fs, PCR-shuf (fast scoring).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
until grep -q "queue1y done" $log; do sleep 60; done
say "queue1a2 start: r43 (Z-core-fs, PCR-fs, PCR-shuf)"
E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$mine/e017x/per-query/rcr-sigir-e054 E058_MAPS=/dev/shm/e058 E061_KEYS=$mine/e061/keys.pt \
  /venv/main/bin/python -u e042_lab.py $mine/e017x/r43.json $mine/e017x/r43.out.json > $mine/e017x/logs/r43.log 2>&1 && say "r43 ok" || say "r43 FAILED"
say "queue1a2 done"
