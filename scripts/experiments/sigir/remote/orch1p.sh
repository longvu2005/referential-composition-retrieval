#!/bin/bash
# GPU1: E055 (grounding without token reading) end-to-end if its membership holds; then the final ablation suite
# (with canonical VAL, reporting) on the winning bank. Section-6 macro check is done in the log write-up.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
PY=/venv/main/bin/python; PP=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
until [ -s $mine/e050/decision-v5.json ]; do sleep 60; done
chosen=$($PY -c "import json; print(json.load(open('$mine/e050/decision-v5.json'))['chosen'])")
final_bank=/dev/shm/rcr-sigir-e054; final_store=$mine/e017x/per-query/rcr-sigir-e054
while pgrep -f "e042_la[b].py" > /dev/null; do sleep 30; done
if [ "$chosen" = "E051-cb" ]; then
  say "E055: E051-cb within 1 pt of E051-cab; bank e055"
  (bash e055-bank.sh $mine/e050/E051-cb.pt > /dev/shm/e055-bank.log 2>&1 &)
  sleep 90
  $PY -u feed_fifos.py $mine/e040/refs $mine/fifo/f0 $mine/fifo/f1 $mine/fifo/f2 $mine/fifo/f3 $mine/fifo/f4 $mine/fifo/f5 >> $log 2>&1
  while pgrep -f "e017_ban[k].py" > /dev/null; do sleep 60; done
  cp /dev/shm/e055-bank.log $mine/e017x/logs/e055-bank.log
  if grep -aq "^done" /dev/shm/e055-bank.log; then
    store=$mine/e017x/per-query/rcr-sigir-e055; mkdir -p $store
    cp $mine/e017x/per-query/rcr-sigir-e054/G-core.npz $store/e054-G-core.npz
    PYTHONPATH=$PP E017_BANK=/dev/shm/rcr-sigir-e055 E017_VIEWS=$mine/e041old E017_STORE=$store \
      $PY -u e042_lab.py $mine/e017x/r31.json $mine/e017x/r31.out.json > $mine/e017x/logs/r31.log 2>&1 && say "r31 ok" || say "r31 FAILED"
    verdict=$($PY final_check.py $mine/e017x/r31.out.json H-core e054-G-core 69.744 2>&1)
    say "E055 end-to-end check (H-core vs G-core): $verdict"
    if echo "$verdict" | grep -q "^PASS"; then final_bank=/dev/shm/rcr-sigir-e055; final_store=$store; fi
  else
    say "E055 bank FAILED; final stays e054"
  fi
else
  say "E055: E051-cb not within 1 pt (chosen $chosen); final stays e054 (G-core)"
fi
echo "$final_bank $final_store" > $mine/e017x/FINAL_BANK
say "final bank: $final_bank"
PYTHONPATH=$PP E017_BANK=$final_bank E017_VIEWS=$mine/e041old E017_STORE=$final_store \
  $PY -u e042_lab.py $mine/e017x/r32a.json $mine/e017x/r32a.out.json --val > $mine/e017x/logs/r32a.log 2>&1 && say "r32a ok (final core + ablations with VAL)" || say "r32a FAILED"
until [ -s $final_store/Z-sent.npz ] && [ -s $final_store/Z-mean.npz ] && [ -s $final_store/Z-noimg.npz ]; do sleep 60; done
PYTHONPATH=$PP E017_BANK=$final_bank E017_VIEWS=$mine/e041old E017_STORE=$final_store \
  $PY -u e042_lab.py $mine/e017x/r32c.json $mine/e017x/r32c.out.json > $mine/e017x/logs/r32c.log 2>&1 && say "r32c ok (final ablation table)" || say "r32c FAILED"
say "orch1p done"
