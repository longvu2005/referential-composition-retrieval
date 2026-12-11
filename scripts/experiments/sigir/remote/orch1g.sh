#!/bin/bash
# GPU1: E049 (anchored supports, r22), then - only if E050 passed its pre-registered guardrails - the
# E050 bank and E-sent on it against v3 B1-sent (r21 spec).
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 HF_HUB_CACHE=/dev/shm/rcr-siglip2-hf/hub HF_HUB_OFFLINE=1 PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
PY=/venv/main/bin/python
say "orch1g start: E049 r22 (supports md5 $(md5sum /dev/shm/e048_v256.pt | cut -c1-12))"
E049_SUPPORTS=/dev/shm/e048_v256.pt E017_BANK=/dev/shm/rcr-sigir-e022 E017_VIEWS=$mine/e041s E017_STORE=$mine/e017x/per-query/rcr-sigir-e022 \
  $PY -u e042_lab.py $mine/e017x/r22.json $mine/e017x/r22.out.json > $mine/e017x/logs/r22.log 2>&1 && say "r22 ok" || say "r22 FAILED"
until [ -s $mine/e050/decision.json ] || ! pgrep -f "e050_membershi[p]" > /dev/null; do sleep 60; done
if [ ! -s $mine/e050/CHOSEN ]; then say "orch1g: E050 did not pass its guardrails (or failed): no bank"; say "orch1g done"; exit 0; fi
chosen=$(cat $mine/e050/CHOSEN)
say "E050 bank with $chosen (md5 $(md5sum $mine/e050/$chosen.pt | cut -d' ' -f1))"
sed -i 's#/dev/shm/rcr-sigir-e047#/dev/shm/rcr-sigir-e050#' e047-bank.sh
(bash e047-bank.sh $mine/e050/$chosen.pt > /dev/shm/e050-bank.log 2>&1 &)
sleep 90
$PY -u feed_fifos.py $mine/e040/refs $mine/fifo/f0 $mine/fifo/f1 $mine/fifo/f2 $mine/fifo/f3 $mine/fifo/f4 $mine/fifo/f5 >> $log 2>&1
say "E050 FIFOs fed"
while pgrep -f "e017_ban[k].py" > /dev/null; do sleep 60; done
if ! grep -aq "^done" /dev/shm/e050-bank.log; then say "E050 bank FAILED (see /dev/shm/e050-bank.log)"; exit 1; fi
cp /dev/shm/e050-bank.log $mine/e017x/logs/e050-bank.log
say "E050 bank built"
store=$mine/e017x/per-query/rcr-sigir-e050; mkdir -p $store
$PY - <<PYEOF >> $log 2>&1 || { say "E050 bank order check FAILED"; exit 1; }
import torch, shutil
for seed in (0, 21):
    a = torch.load("/dev/shm/rcr-sigir-e022/bank-%d.pt" % seed, map_location="cpu", weights_only=False)
    b = torch.load("/dev/shm/rcr-sigir-e050/bank-%d.pt" % seed, map_location="cpu", weights_only=False)
    for split in ("train", "val"):
        assert list(a[split]["sample_ids"]) == list(b[split]["sample_ids"]), (seed, split)
    print("E050 bank: query order identical to v3 (seed %d)" % seed)
shutil.copy("$mine/e017x/per-query/rcr-sigir-e022/B1-sent.npz", "$store/v3-B1-sent.npz")
PYEOF
E017_BANK=/dev/shm/rcr-sigir-e050 E017_VIEWS=$mine/e041s E017_STORE=$store \
  $PY -u e042_lab.py $mine/e017x/r21.json $mine/e017x/r23.out.json > $mine/e017x/logs/r23.log 2>&1 && say "r23 (E-sent on E050 bank) ok" || say "r23 FAILED"
say "orch1g done"
