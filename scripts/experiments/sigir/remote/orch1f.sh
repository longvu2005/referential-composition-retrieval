#!/bin/bash
# GPU1: E048a zero-shot diagnostic (context extent vs identity binding) for Person-conditioned Global Attention.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 HF_HUB_CACHE=/dev/shm/rcr-siglip2-hf/hub HF_HUB_OFFLINE=1 PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
PY=/venv/main/bin/python
say "orch1f start: E048a extraction"
$PY -u e048_extract.py $mine/e039/lb256 /dev/shm/e048_v256.pt > $mine/e017x/logs/e048_extract.log 2>&1 && say "E048a extract ok" || { say "E048a extract FAILED"; exit 1; }
E039_VECTORS=/dev/shm/e048_v256.pt E017_SEEDS=0 E017_BANK=/dev/shm/rcr-sigir-e022 $PY -u e048_diag.py $mine/e017x/e048a.json > $mine/e017x/logs/e048a.log 2>&1 && say "E048a diag ok" || say "E048a diag FAILED"
say "orch1f done"
