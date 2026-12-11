#!/bin/bash
# GPU1 idle slot: the final-architecture candidate on the E040 bank (uncapped, learned attribution + role-swapped pairs).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 HF_HUB_CACHE=/dev/shm/rcr-siglip2-hf/hub HF_HUB_OFFLINE=1 PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
until grep -q "orch1b done" $log; do sleep 60; done
say "orch1c start (A-learned-cf)"
E042_CONTEXT=$mine/e043/v256.pt E017_BANK=/dev/shm/rcr-sigir-e040 E017_VIEWS=$mine/e041s E017_STORE=$mine/e017x/per-query/rcr-sigir-e040 \
  /venv/main/bin/python -u e042_lab.py $mine/e017x/r20.json $mine/e017x/r20.out.json > $mine/e017x/logs/r20.log 2>&1 && say "r20 ok" || say "r20 FAILED"
say "orch1c done"
