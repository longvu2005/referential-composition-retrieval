#!/bin/bash
# GPU1: E057-D (scene diagnostic), r33a (E056 U-cos16/48, E057 S-gate, S-gate-shuf); then r33c (cross comparisons
# once GPU2's S-rho-raw, S-rho, S-lin per-query files arrive).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$mine/e017x/per-query/rcr-sigir-e054
export E057_GLOBAL=/workspace/runs/rcr-acrr-20261207/inputs/scene-rois/index.pt
PY=/venv/main/bin/python; mkdir -p $mine/e057
say "orch1q start: E057-D, r33a"
$PY -u e057_scene_diag.py $mine/e057/diag.json > $mine/e017x/logs/e057d.log 2>&1 && say "E057-D ok" || say "E057-D FAILED"
$PY -u e042_lab.py $mine/e017x/r33a.json $mine/e017x/r33a.out.json > $mine/e017x/logs/r33a.log 2>&1 && say "r33a ok" || say "r33a FAILED"
until [ -s $E017_STORE/S-rho-raw.npz ] && [ -s $E017_STORE/S-rho.npz ] && [ -s $E017_STORE/S-lin.npz ]; do sleep 60; done
$PY -u e042_lab.py $mine/e017x/r33c.json $mine/e017x/r33c.out.json > $mine/e017x/logs/r33c.log 2>&1 && say "r33c ok (E056/E057 comparisons)" || say "r33c FAILED"
say "orch1q done"
