#!/bin/bash
# GPU2 after E044: E045 (selection sentences supervise the learned attribution).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 HF_HUB_CACHE=/dev/shm/rcr-siglip2-hf/hub HF_HUB_OFFLINE=1
until grep -q "orch2 v6 done" $log; do sleep 60; done
say "orch2c start: E045"
E017_BANK=/dev/shm/rcr-sigir-e022 E017_VIEWS=$mine/e041b E017_STORE=$mine/e017x/per-query/rcr-sigir-e022 \
  /venv/main/bin/python -u e042_lab.py $mine/e017x/r18c.json $mine/e017x/r18c.out.json > $mine/e017x/logs/r18c.log 2>&1 && say "r18c ok" || say "r18c FAILED"
say "orch2c done"
