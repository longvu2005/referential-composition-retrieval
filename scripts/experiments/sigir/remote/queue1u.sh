#!/bin/bash
# GPU1 job queue: E060. Bank with the zero-init bilinear grounding (E050v2-cab), G-core lab end-to-end (r36),
# section-6 check against Z-core; canonical VAL once (r36v) only if it passes.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
PY=/venv/main/bin/python; PP=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
store=$mine/e017x/per-query/rcr-sigir-e054
say "queue1u start: E060 bank (E050v2-cab membership)"
(bash e060-bank.sh $mine/e050/E050v2-cab.pt > /dev/shm/e060-bank.log 2>&1 &)
sleep 90
$PY -u feed_fifos.py $mine/e040/refs $mine/fifo/f0 $mine/fifo/f1 $mine/fifo/f2 $mine/fifo/f3 $mine/fifo/f4 $mine/fifo/f5 >> $log 2>&1
while pgrep -f "e017_ban[k].py" > /dev/null; do sleep 60; done
cp /dev/shm/e060-bank.log $mine/e017x/logs/e060-bank.log
grep -aq "^done" /dev/shm/e060-bank.log || { say "E060 bank FAILED"; exit 1; }
say "E060 bank ok"
PYTHONPATH=$PP E017_BANK=/dev/shm/rcr-sigir-e060 E017_VIEWS=$mine/e041old E017_STORE=$store \
  $PY -u e042_lab.py $mine/e017x/r36.json $mine/e017x/r36.out.json > $mine/e017x/logs/r36.log 2>&1 && say "r36 ok" || { say "r36 FAILED"; exit 1; }
verdict=$($PY final_check.py $mine/e017x/r36.out.json V-core Z-core 69.786 2>&1)
say "E060 section-6 (V-core vs Z-core): $verdict"
if echo "$verdict" | grep -q "^PASS"; then
  PYTHONPATH=$PP E017_BANK=/dev/shm/rcr-sigir-e060 E017_VIEWS=$mine/e041old E017_STORE=$store \
    $PY -u e042_lab.py $mine/e017x/r36v.json $mine/e017x/r36v.out.json --val > $mine/e017x/logs/r36v.log 2>&1 && say "r36v ok (V-core canonical VAL)" || say "r36v FAILED"
fi
say "queue1u done"
