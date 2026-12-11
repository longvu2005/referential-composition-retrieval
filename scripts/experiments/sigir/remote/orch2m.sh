#!/bin/bash
# GPU2: E058 (box <-> image attention). Wait for the patch maps and orch2l; push TRAIN maps to GPU1; smoke; r34a; r34c.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
G="ssh -p 10533 -o StrictHostKeyChecking=no root@90.84.236.149"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$mine/e017x/per-query/rcr-sigir-e054 E058_MAPS=$mine/e058
until grep -q "^done" $mine/e017x/logs/e058x.log; do grep -q Traceback $mine/e017x/logs/e058x.log && { say "E058 extraction FAILED"; exit 1; }; sleep 30; done
say "E058 maps ready: $(grep -c covered $mine/e017x/logs/e058x.log) splits; $(grep 'images covered' $mine/e017x/logs/e058x.log)"
( $G "mkdir -p /dev/shm/e058" && for f in geometry.pt covered-train-0.npy covered-train-21.npy maps-train-0.npy maps-train-21.npy; do
    scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e058/$f root@90.84.236.149:/dev/shm/e058/ || { say "push $f FAILED"; exit 1; }; done \
  && $G "touch /dev/shm/e058/READY" && say "E058 TRAIN maps pushed to GPU1" ) &
until grep -q "orch2l done" $log; do sleep 30; done
/venv/main/bin/python -u e042_lab.py $mine/e017x/r34smoke.json /tmp/r34smoke.out.json > $mine/e017x/logs/r34smoke.log 2>&1 || true
if ! grep -q "smoke-B cross-fit" $mine/e017x/logs/r34smoke.log; then say "E058 smoke FAILED"; exit 1; fi
rm -f $E017_STORE/smoke-B.npz; say "E058 smoke ok: $(grep -o 'full_ap vs S_D[^]]*]' $mine/e017x/logs/r34smoke.log | head -1)"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r34a.json $mine/e017x/r34a.out.json > $mine/e017x/logs/r34a.log 2>&1 && say "r34a ok" || say "r34a FAILED"
until $G "test -s $E017_STORE/BII-iso.npz && test -s $E017_STORE/BII-fixed.npz" 2>/dev/null; do sleep 60; done
for n in BII-iso BII-fixed; do scp -P 10533 -o StrictHostKeyChecking=no -q root@90.84.236.149:$E017_STORE/$n.npz $E017_STORE/; done
/venv/main/bin/python -u e042_lab.py $mine/e017x/r34c.json $mine/e017x/r34c.out.json > $mine/e017x/logs/r34c.log 2>&1 && say "r34c ok (E058 comparisons)" || say "r34c FAILED"
scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e017x/r34a.out.json $mine/e017x/r34c.out.json $mine/e017x/logs/r34a.log $mine/e017x/logs/r34c.log root@90.84.236.149:$mine/e017x/
say "orch2m done"
