#!/bin/bash
# GPU2: final ablations Z-sent (sentence views) and Z-mean, Z-noimg on the final bank, with canonical VAL (reporting).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
G="ssh -p 10533 -o StrictHostKeyChecking=no root@90.84.236.149"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
until $G "test -s $mine/e017x/FINAL_BANK" 2>/dev/null; do sleep 120; done
read bank store < <($G "cat $mine/e017x/FINAL_BANK")
mkdir -p $bank $store
for f in common.pt bank-0.pt bank-21.pt; do $G "cat $bank/$f" > $bank/$f; done
for f in common.pt bank-0.pt bank-21.pt; do [ "$(md5sum $bank/$f | cut -c1-12)" = "$($G "md5sum $bank/$f" | cut -c1-12)" ] || { say "final bank copy md5 mismatch"; exit 1; }; done
while pgrep -f "e042_la[b].py" > /dev/null; do sleep 30; done
say "orch2j start: Z-sent, Z-mean, Z-noimg on $bank (with VAL)"
E017_BANK=$bank E017_VIEWS=$mine/e041s E017_STORE=$store /venv/main/bin/python -u e042_lab.py $mine/e017x/r32b-sent.json $mine/e017x/r32b-sent.out.json --val > $mine/e017x/logs/r32b-sent.log 2>&1 && say "r32b-sent ok" || say "r32b-sent FAILED"
E017_BANK=$bank E017_VIEWS=$mine/e041old E017_STORE=$store /venv/main/bin/python -u e042_lab.py $mine/e017x/r32b-sgts.json $mine/e017x/r32b-sgts.out.json --val > $mine/e017x/logs/r32b-sgts.log 2>&1 && say "r32b-sgts ok" || say "r32b-sgts FAILED"
for n in Z-sent Z-mean Z-noimg; do scp -P 10533 -o StrictHostKeyChecking=no -q $store/$n.npz root@90.84.236.149:$store/ && say "$n pushed"; done
scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e017x/r32b-sent.out.json $mine/e017x/r32b-sgts.out.json root@90.84.236.149:$mine/e017x/
say "orch2j done"
