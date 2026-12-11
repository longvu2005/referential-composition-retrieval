#!/bin/bash
# GPU2 after orch2k: Z-core again with held-out scores kept (r33d), then E057-D2 (scene beyond G-core); push to GPU1.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$mine/e017x/per-query/rcr-sigir-e054 E057_GLOBAL=$mine/e057/scene-index.pt
until grep -q "orch2k done" $log; do sleep 30; done
say "orch2l start: r33d (Z-core held scores), E057-D2"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r33d.json $mine/e017x/r33d.out.json > $mine/e017x/logs/r33d.log 2>&1 && say "r33d ok" || say "r33d FAILED"
/venv/main/bin/python -u e057_scene_diag2.py $E017_STORE/Z-core.held.pt $mine/e057/diag2.json > $mine/e017x/logs/e057d2.log 2>&1 && say "E057-D2 ok" || say "E057-D2 FAILED"
scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e057/diag2.json root@90.84.236.149:$mine/e057/ && scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e017x/logs/e057d2.log $mine/e017x/logs/r33d.log root@90.84.236.149:$mine/e017x/logs/ && say "D2 pushed"
say "orch2l done"
