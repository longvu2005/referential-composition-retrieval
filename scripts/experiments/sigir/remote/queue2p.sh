#!/bin/bash
# GPU2 job queue (replaces queue2o; GPU1 keeps only r34b): r35a (X-excl, X-both) and E058-I here now;
# then r34c (E058) once GPU1's BII-iso/BII-fixed exist, and r35c (E059).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
G="ssh -p 10533 -o StrictHostKeyChecking=no root@90.84.236.149"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$mine/e017x/per-query/rcr-sigir-e054 E058_MAPS=$mine/e058
say "queue2p start: r35a (X-excl, X-both), E058-I"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r35a.json $mine/e017x/r35a.out.json > $mine/e017x/logs/r35a.log 2>&1 && say "r35a ok" || say "r35a FAILED"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r35c.json $mine/e017x/r35c.out.json > $mine/e017x/logs/r35c.log 2>&1 && say "r35c ok (E059 comparisons)" || say "r35c FAILED"
/venv/main/bin/python -u e058_inspect.py '{"steps":1000,"loss":"list","rank":16,"readout_lr":3e-5,"bii":{}}' $mine/e058/inspect.json > $mine/e017x/logs/e058i.log 2>&1 && say "E058-I ok" || say "E058-I FAILED"
until $G "test -s $E017_STORE/BII-iso.npz && test -s $E017_STORE/BII-fixed.npz" 2>/dev/null; do sleep 60; done
for n in BII-iso BII-fixed; do scp -P 10533 -o StrictHostKeyChecking=no -q root@90.84.236.149:$E017_STORE/$n.npz $E017_STORE/; done
/venv/main/bin/python -u e042_lab.py $mine/e017x/r34c.json $mine/e017x/r34c.out.json > $mine/e017x/logs/r34c.log 2>&1 && say "r34c ok (E058 comparisons)" || say "r34c FAILED"
for f in r34a.out.json r34c.out.json r35a.out.json r35b.out.json r35c.out.json; do scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e017x/$f root@90.84.236.149:$mine/e017x/; done
say "queue2p done"
