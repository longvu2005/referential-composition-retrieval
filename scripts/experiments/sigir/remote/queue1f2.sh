#!/bin/bash
# GPU1: E070 extraction (APSI low-rank patch cache + E070-F fidelity).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_CACHE=/dev/shm/rcr-siglip2-hf/hub HF_HUB_OFFLINE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
mkdir -p $mine/e070
say "queue1f2 start: E070 extraction"
E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old /venv/main/bin/python -u e070_extract.py $mine/e039/lb256 $mine/crops-train-val/index.pt $mine/e070/z.pt $mine/e070/fidelity.json > $mine/e017x/logs/e070x.log 2>&1 && say "E070 extraction ok: $(grep chosen $mine/e017x/logs/e070x.log)" || say "E070 extraction FAILED"
