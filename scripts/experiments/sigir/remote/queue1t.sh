#!/bin/bash
# GPU1 job queue: E058-I (what the box <-> image attention learned), after queue1s.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E058_MAPS=/dev/shm/e058
until grep -q "queue1s done" $log; do sleep 60; done
/venv/main/bin/python -u e058_inspect.py '{"steps":1000,"loss":"list","rank":16,"readout_lr":3e-5,"bii":{}}' $mine/e058/inspect.json > $mine/e017x/logs/e058i.log 2>&1 && say "E058-I ok" || say "E058-I FAILED"
say "queue1t done"
