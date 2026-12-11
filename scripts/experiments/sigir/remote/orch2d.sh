#!/bin/bash
# GPU2 after E045: the old SGTS views on the same pipeline (reference for E044/E045).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 HF_HUB_CACHE=/dev/shm/rcr-siglip2-hf/hub HF_HUB_OFFLINE=1
until grep -q "orch2c done" $log; do sleep 60; done
say "orch2d start: B-sgts (old SGTS views, same pipeline)"
E017_BANK=/dev/shm/rcr-sigir-e022 E017_VIEWS=$mine/e041old E017_STORE=$mine/e017x/per-query/rcr-sigir-e022 \
  /venv/main/bin/python -u e042_lab.py $mine/e017x/r18d.json $mine/e017x/r18d.out.json > $mine/e017x/logs/r18d.log 2>&1 && say "r18d ok" || say "r18d FAILED"
say "orch2d done"
