#!/bin/bash
# GPU3: pull the E070 cache from GPU1, wait for GPU1's E071 smoke, then r71b (A8-sshuf, A8-noperson, A8-noself).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch3.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
g1="ssh -o ConnectTimeout=30 -p 10533 root@90.84.236.149"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
store=$mine/e017x/per-query/rcr-sigir-e054
mkdir -p $mine/e070
until $g1 "grep -q 'E070 rebuild ok' $mine/e017x/logs/orch1.log" 2>/dev/null; do sleep 60; done
for t in 1 2 3; do $g1 "cat $mine/e070/z.pt" > $mine/e070/z.pt 2>/dev/null && [ "$($g1 "md5sum < $mine/e070/z.pt" 2>/dev/null)" = "$(md5sum < $mine/e070/z.pt)" ] && break; sleep 20; done
say "pulled E070 cache: $(md5sum < $mine/e070/z.pt | cut -c1-12)"
until $g1 "grep -q 'E071 smoke ok\|E071 smoke FAILED\|E070 rebuild FAILED' $mine/e017x/logs/orch1.log" 2>/dev/null; do sleep 60; done
$g1 "grep -q 'E071 smoke ok' $mine/e017x/logs/orch1.log" 2>/dev/null || { say "GPU1 smoke failed; r71b not started"; exit 1; }
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$store E070_Z=$mine/e070/z.pt E070_GEOM=/dev/shm/e058/geometry.pt
say "r71b start"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r71b.json $mine/e017x/r71b.out.json > $mine/e017x/logs/r71b.log 2>&1 && say "r71b ok" || say "r71b FAILED"
for f in A8-sshuf A8-noperson A8-noself; do $g1 "cat > $store/$f.npz" < $store/$f.npz 2>/dev/null; done; say "r71b npz pushed to GPU1"
say "queue3b done"
