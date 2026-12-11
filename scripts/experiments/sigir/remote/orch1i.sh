#!/bin/bash
# GPU1: after r22 (E049), the person-relative anchored context (PGA-rel, r24).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 HF_HUB_CACHE=/dev/shm/rcr-siglip2-hf/hub HF_HUB_OFFLINE=1 PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
PY=/venv/main/bin/python
until grep -qE "r22 ok|r22 FAILED" $log; do sleep 60; done
while pgrep -f "e042_la[b].py" > /dev/null; do sleep 30; done
say "orch1i start: r24 PGA-rel (person-relative anchored context)"
E049_SUPPORTS=/dev/shm/e048_v256.pt E017_BANK=/dev/shm/rcr-sigir-e022 E017_VIEWS=$mine/e041s E017_STORE=$mine/e017x/per-query/rcr-sigir-e022 \
  $PY -u e042_lab.py $mine/e017x/r24.json $mine/e017x/r24.out.json > $mine/e017x/logs/r24.log 2>&1 && say "r24 ok" || say "r24 FAILED"
say "orch1i done"
