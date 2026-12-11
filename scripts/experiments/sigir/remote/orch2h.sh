#!/bin/bash
# GPU2: pull the v3all bank, then F-sent (whole-sentence views) and F-mean, F-noimg (SGTS views); push npz to GPU1.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
G="ssh -p 10533 -o StrictHostKeyChecking=no root@90.84.236.149"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
until $G "grep -qE 'v3all bank built and checked|v3all bank FAILED|v3all check FAILED' $mine/e017x/logs/orch1.log" 2>/dev/null; do sleep 120; done
$G "grep -q 'v3all bank built and checked' $mine/e017x/logs/orch1.log" || exit 1
mkdir -p /dev/shm/rcr-sigir-v3all
for f in common.pt bank-0.pt bank-21.pt; do $G "cat /dev/shm/rcr-sigir-v3all/$f" > /dev/shm/rcr-sigir-v3all/$f; done
ok=1; for f in common.pt bank-0.pt bank-21.pt; do a=$(md5sum /dev/shm/rcr-sigir-v3all/$f | cut -c1-12); b=$($G "md5sum /dev/shm/rcr-sigir-v3all/$f" | cut -c1-12); [ "$a" = "$b" ] || ok=0; done
[ $ok = 1 ] || { say "v3all copy md5 mismatch"; exit 1; }
while pgrep -f "e042_la[b].py" > /dev/null; do sleep 30; done
store=$mine/e017x/per-query/rcr-sigir-v3all; mkdir -p $store
say "orch2h start: F-sent, then F-mean and F-noimg (bank v3all)"
E017_BANK=/dev/shm/rcr-sigir-v3all E017_VIEWS=$mine/e041s E017_STORE=$store \
  /venv/main/bin/python -u e042_lab.py $mine/e017x/r28b-sent.json $mine/e017x/r28b-sent.out.json > $mine/e017x/logs/r28b-sent.log 2>&1 && say "r28b-sent ok" || say "r28b-sent FAILED"
E017_BANK=/dev/shm/rcr-sigir-v3all E017_VIEWS=$mine/e041old E017_STORE=$store \
  /venv/main/bin/python -u e042_lab.py $mine/e017x/r28b-sgts.json $mine/e017x/r28b-sgts.out.json > $mine/e017x/logs/r28b-sgts.log 2>&1 && say "r28b-sgts ok" || say "r28b-sgts FAILED"
for n in F-sent F-mean F-noimg; do scp -P 10533 -o StrictHostKeyChecking=no -q $store/$n.npz root@90.84.236.149:$store/ && say "$n pushed to GPU1"; done
say "orch2h done"
