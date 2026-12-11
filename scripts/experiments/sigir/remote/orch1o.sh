#!/bin/bash
# GPU1: E054 bank (E051-cab membership for every Subject), then F-core on it against F-core on v3all.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
PY=/venv/main/bin/python
while pgrep -f "e042_la[b].py" > /dev/null; do sleep 30; done
say "orch1o start: E054 bank (E051-cab membership, md5 $(md5sum $mine/e050/E051-cab.pt | cut -c1-12))"
(bash e054-bank.sh $mine/e050/E051-cab.pt > /dev/shm/e054-bank.log 2>&1 &)
sleep 90
$PY -u feed_fifos.py $mine/e040/refs $mine/fifo/f0 $mine/fifo/f1 $mine/fifo/f2 $mine/fifo/f3 $mine/fifo/f4 $mine/fifo/f5 >> $log 2>&1
while pgrep -f "e017_ban[k].py" > /dev/null; do sleep 60; done
cp /dev/shm/e054-bank.log $mine/e017x/logs/e054-bank.log
grep -aq "^done" /dev/shm/e054-bank.log || { say "E054 bank FAILED"; exit 1; }
export PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
store=$mine/e017x/per-query/rcr-sigir-e054; mkdir -p $store
$PY - <<PYEOF >> $log 2>&1 || { say "E054 bank order check FAILED"; exit 1; }
import torch, shutil
for seed in (0, 21):
    a = torch.load("/dev/shm/rcr-sigir-v3all/bank-%d.pt" % seed, map_location="cpu", weights_only=False)
    b = torch.load("/dev/shm/rcr-sigir-e054/bank-%d.pt" % seed, map_location="cpu", weights_only=False)
    for split in ("train", "val"):
        assert list(a[split]["sample_ids"]) == list(b[split]["sample_ids"]), (seed, split)
        changed = (a[split]["refs_all"] != b[split]["refs_all"]).any(1)
        print("E054 bank seed", seed, split, "queries with changed members:", int(changed.sum()), "of", len(changed))
shutil.copy("$mine/e017x/per-query/rcr-sigir-v3all/F-core.npz", "$store/v3all-F-core.npz")
PYEOF
say "E054 bank built; r29 F-core on it"
E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$store \
  $PY -u e042_lab.py $mine/e017x/r29.json $mine/e017x/r29.out.json > $mine/e017x/logs/r29.log 2>&1 && say "r29 ok" || say "r29 FAILED"
say "orch1o done"
