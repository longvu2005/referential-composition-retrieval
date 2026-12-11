#!/bin/bash
# GPU1 job queue: E061 inputs built here (patch maps and keys; copying from GPU2 is too slow), then r40b after queue1v.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages HF_HUB_CACHE=/dev/shm/rcr-siglip2-hf/hub HF_HUB_OFFLINE=1
mkdir -p $mine/e061
say "queue1w start: E058 TRAIN maps and E061 keys on GPU1"
E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E058_SPLITS=train E058_PIN=0 /venv/main/bin/python -u e058_extract.py $mine/e039/lb256 /dev/shm/e058 > $mine/e017x/logs/e058x-gpu1b.log 2>&1 && say "GPU1 maps ok" || { say "GPU1 maps FAILED"; exit 1; }
E017_BANK=/dev/shm/rcr-sigir-e054 /venv/main/bin/python -u e061_extract.py $mine/e039/lb256 $mine/crops-train-val/index.pt $mine/e061/keys.pt > $mine/e017x/logs/e061x-gpu1.log 2>&1 && say "GPU1 E061 keys ok" || { say "GPU1 E061 keys FAILED"; exit 1; }
until grep -q "queue1v done" $log; do sleep 60; done
E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$mine/e017x/per-query/rcr-sigir-e054 E058_MAPS=/dev/shm/e058 E061_KEYS=$mine/e061/keys.pt \
  /venv/main/bin/python -u e042_lab.py $mine/e017x/r40b.json $mine/e017x/r40b.out.json > $mine/e017x/logs/r40b.log 2>&1 && say "r40b ok" || say "r40b FAILED"
say "queue1w done"
