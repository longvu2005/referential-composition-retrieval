#!/bin/bash
# GPU1: after r19, build the E047 bank with the pre-registered chosen membership, then B-sent on it vs v3 B1-sent.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 HF_HUB_CACHE=/dev/shm/rcr-siglip2-hf/hub HF_HUB_OFFLINE=1 PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
PY=/venv/main/bin/python
until grep -q "orch1b done" $log && [ -s $mine/e047/CHOSEN ]; do sleep 60; done
chosen=$(cat $mine/e047/CHOSEN)
say "orch1e start: E047 bank with $chosen (md5 $(md5sum $mine/e047/$chosen.pt | cut -d' ' -f1))"
ls $mine/fifo/f0 > /dev/null 2>&1 || { mkdir -p $mine/fifo; for i in 0 1 2 3 4 5; do mkfifo $mine/fifo/f$i; done; }
(bash e047-bank.sh $mine/e047/$chosen.pt > /dev/shm/e047-bank.log 2>&1 &)
sleep 90
$PY -u feed_fifos.py $mine/e040/refs $mine/fifo/f0 $mine/fifo/f1 $mine/fifo/f2 $mine/fifo/f3 $mine/fifo/f4 $mine/fifo/f5 >> $log 2>&1
say "E047 FIFOs fed"
while pgrep -f "e017_ban[k].py" > /dev/null; do sleep 60; done
if ! grep -aq "^done" /dev/shm/e047-bank.log; then say "E047 bank FAILED (see /dev/shm/e047-bank.log)"; exit 1; fi
say "E047 bank built"
cp /dev/shm/e047-bank.log $mine/e017x/logs/e047-bank.log
store=$mine/e017x/per-query/rcr-sigir-e047; mkdir -p $store
$PY - <<PYEOF >> $log 2>&1 || { say "E047 bank order check FAILED"; exit 1; }
import torch, shutil
for seed in (0, 21):
    a = torch.load("/dev/shm/rcr-sigir-e022/bank-%d.pt" % seed, map_location="cpu", weights_only=False)
    b = torch.load("/dev/shm/rcr-sigir-e047/bank-%d.pt" % seed, map_location="cpu", weights_only=False)
    for split in ("train", "val"):
        assert list(a[split]["sample_ids"]) == list(b[split]["sample_ids"]), (seed, split)
    print("E047 bank: query order identical to v3 (seed %d)" % seed)
shutil.copy("$mine/e017x/per-query/rcr-sigir-e022/B1-sent.npz", "$store/v3-B1-sent.npz")
PYEOF
E017_BANK=/dev/shm/rcr-sigir-e047 E017_VIEWS=$mine/e041s E017_STORE=$store \
  $PY -u e042_lab.py $mine/e017x/r21.json $mine/e017x/r21.out.json > $mine/e017x/logs/r21.log 2>&1 && say "r21 ok" || say "r21 FAILED"
say "orch1e done"
