#!/bin/bash
# GPU2: canonical VAL of the ablation arms (reporting only; the architecture is locked).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
store=$mine/e017x/per-query/rcr-sigir-v3all
for n in F-core F-r0 F-moved; do scp -P 10533 -o StrictHostKeyChecking=no -q root@90.84.236.149:$store/$n.npz $store/; done
while pgrep -f "e042_la[b].py" > /dev/null; do sleep 30; done
say "orch2i start: VAL of ablations (reporting)"
E017_BANK=/dev/shm/rcr-sigir-v3all E017_VIEWS=$mine/e041old E017_STORE=$store \
  /venv/main/bin/python -u e042_lab.py $mine/e017x/r30-sgts.json $mine/e017x/r30-sgts.out.json --val > $mine/e017x/logs/r30-sgts.log 2>&1 && say "r30-sgts ok" || say "r30-sgts FAILED"
E017_BANK=/dev/shm/rcr-sigir-v3all E017_VIEWS=$mine/e041s E017_STORE=$store \
  /venv/main/bin/python -u e042_lab.py $mine/e017x/r30-sent.json $mine/e017x/r30-sent.out.json --val > $mine/e017x/logs/r30-sent.log 2>&1 && say "r30-sent ok" || say "r30-sent FAILED"
scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e017x/r30-sgts.out.json $mine/e017x/r30-sent.out.json root@90.84.236.149:$mine/e017x/
say "orch2i done"
