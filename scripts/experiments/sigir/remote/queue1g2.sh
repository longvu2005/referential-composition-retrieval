#!/bin/bash
# GPU1: E071 round 1 — smoke (speed/correctness), then r71a (A16, A8, A8-pshuf, A8-nopos).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
store=$mine/e017x/per-query/rcr-sigir-e054
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$store E070_Z=$mine/e070/z.pt E070_GEOM=/dev/shm/e058/geometry.pt
say "queue1g2 start: E070 rebuild (joint:128), then E071 smoke"
HF_HUB_CACHE=/dev/shm/rcr-siglip2-hf/hub HF_HUB_OFFLINE=1 E070_FORCE=joint:128 E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old /venv/main/bin/python -u e070_extract.py $mine/e039/lb256 $mine/crops-train-val/index.pt $mine/e070/z.pt $mine/e070/unused.json > $mine/e017x/logs/e070r.log 2>&1 && say "E070 rebuild ok: $(md5sum < $mine/e070/z.pt | cut -c1-12)" || { say "E070 rebuild FAILED"; exit 1; }
/venv/main/bin/python -u e042_lab.py $mine/e017x/r71smoke.json /tmp/r71smoke.out.json > $mine/e017x/logs/r71smoke.log 2>&1
grep -q "smoke-A16 cross-fit" $mine/e017x/logs/r71smoke.log || { say "E071 smoke FAILED"; exit 1; }
rm -f $store/smoke-A8.npz $store/smoke-A16.npz
say "E071 smoke ok: $(grep 'cross-fit in' $mine/e017x/logs/r71smoke.log | tr '\n' ' ')"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r71a.json $mine/e017x/r71a.out.json > $mine/e017x/logs/r71a.log 2>&1 && say "r71a ok" || say "r71a FAILED"
say "queue1g2 done"
