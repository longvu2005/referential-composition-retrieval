#!/bin/bash
# GPU2 job queue (replaces queue2p; BII-fixed was stopped): after the running r35a, r35c (E059), E058-I,
# then r34c (E058, without BII-fixed) with BII-iso pulled from GPU1.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$mine/e017x/per-query/rcr-sigir-e054 E058_MAPS=$mine/e058
while pgrep -f "r35a[.]json" > /dev/null; do sleep 30; done
grep -q "^X-both " $mine/e017x/logs/r35a.log && say "r35a ok" || say "r35a FAILED?"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r35c.json $mine/e017x/r35c.out.json > $mine/e017x/logs/r35c.log 2>&1 && say "r35c ok (E059 comparisons)" || say "r35c FAILED"
/venv/main/bin/python -u e058_inspect.py '{"steps":1000,"loss":"list","rank":16,"readout_lr":3e-5,"bii":{}}' $mine/e058/inspect.json > $mine/e017x/logs/e058i.log 2>&1 && say "E058-I ok" || say "E058-I FAILED"
scp -P 10533 -o StrictHostKeyChecking=no -q root@90.84.236.149:$E017_STORE/BII-iso.npz $E017_STORE/
/venv/main/bin/python -u e042_lab.py $mine/e017x/r34c.json $mine/e017x/r34c.out.json > $mine/e017x/logs/r34c.log 2>&1 && say "r34c ok (E058 comparisons)" || say "r34c FAILED"
for f in r34a.out.json r34c.out.json r35a.out.json r35b.out.json r35c.out.json; do scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e017x/$f root@90.84.236.149:$mine/e017x/; done
scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e058/inspect.json root@90.84.236.149:$mine/e058/ 2>/dev/null
say "queue2q done"
