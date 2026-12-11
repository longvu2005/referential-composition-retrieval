#!/bin/bash
# GPU1: build the final bank (v3 grounding, every member) and check it against bank v3.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
PY=/venv/main/bin/python
while pgrep -f "e042_la[b].py" > /dev/null; do sleep 30; done
say "orch1m start: bank v3all (v3 grounding, every member)"
(bash v3all-bank.sh > /dev/shm/v3all-bank.log 2>&1 &)
sleep 90
$PY -u feed_fifos.py $mine/e040/refs $mine/fifo/f0 $mine/fifo/f1 $mine/fifo/f2 $mine/fifo/f3 $mine/fifo/f4 $mine/fifo/f5 >> $log 2>&1
say "v3all FIFOs fed"
while pgrep -f "e017_ban[k].py" > /dev/null; do sleep 60; done
cp /dev/shm/v3all-bank.log $mine/e017x/logs/v3all-bank.log
grep -aq "^done" /dev/shm/v3all-bank.log || { say "v3all bank FAILED"; exit 1; }
PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages $PY - <<PYEOF >> $log 2>&1 || { say "v3all check FAILED"; exit 1; }
import torch
for seed in (0, 21):
    a = torch.load("/dev/shm/rcr-sigir-e022/bank-%d.pt" % seed, map_location="cpu", weights_only=False)
    b = torch.load("/dev/shm/rcr-sigir-v3all/bank-%d.pt" % seed, map_location="cpu", weights_only=False)
    for split in ("train", "val"):
        A, B = a[split], b[split]
        assert list(A["sample_ids"]) == list(B["sample_ids"]), (seed, split)
        same = {k: bool(torch.equal(A[k], B[k])) for k in ("cand", "refs", "ref_subject", "text") if k in A}
        gap = float((A["base"] - B["base"]).abs().max())
        more = int((B["refs_all"] >= 0).sum(1).gt((A["refs"] >= 0).sum(1)).sum())
        print("v3all seed", seed, split, same, "max base gap", gap, "queries with more than the capped members:", more)
PYEOF
say "v3all bank built and checked"
