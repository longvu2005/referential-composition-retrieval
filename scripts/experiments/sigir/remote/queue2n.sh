#!/bin/bash
# GPU2 job queue: E059 X-rel, U-cos16-slow after orch2m (E058); then pull r35a arms from GPU1 and compare (r35c).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
G="ssh -p 10533 -o StrictHostKeyChecking=no root@90.84.236.149"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$mine/e017x/per-query/rcr-sigir-e054
until grep -q "orch2m done" $log; do sleep 60; done
say "queue2n start: r35b (X-rel, U-cos16-slow)"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r35b.json $mine/e017x/r35b.out.json > $mine/e017x/logs/r35b.log 2>&1 && say "r35b ok" || say "r35b FAILED"
until $G "test -s $E017_STORE/X-excl.npz && test -s $E017_STORE/X-both.npz" 2>/dev/null; do sleep 60; done
for n in X-excl X-both U-cos16; do scp -P 10533 -o StrictHostKeyChecking=no -q root@90.84.236.149:$E017_STORE/$n.npz $E017_STORE/; done
/venv/main/bin/python -u e042_lab.py $mine/e017x/r35c.json $mine/e017x/r35c.out.json > $mine/e017x/logs/r35c.log 2>&1 && say "r35c ok (E059 comparisons)" || say "r35c FAILED"
scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e017x/r35b.out.json $mine/e017x/r35c.out.json root@90.84.236.149:$mine/e017x/
say "queue2n done"
