#!/bin/bash
# GPU2 chain v4: E041c, view choice by section-6 thresholds, patch question on bank v3, then E042 on E040.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
PY=/venv/main/bin/python
run_lab(){ # spec bank views context
  E042_CONTEXT=$4 E017_BANK=/dev/shm/$2 E017_VIEWS=$3 E017_STORE=$mine/e017x/per-query/$2 \
    $PY -u e042_lab.py $mine/e017x/$1.json $mine/e017x/$1.out.json > $mine/e017x/logs/$1.log 2>&1 && say "$1 ok" || say "$1 FAILED"
}
say "orch2 v5 start; waiting for early2 and running labs"
while pgrep -f "early[2].sh|e017_la[b].py|e039_contex[t].py" > /dev/null; do sleep 30; done
for pair in r16c:e041c r16e:e041c2 r16f:e041d r16g:e041d2; do
  E017_VIEWS=$mine/${pair#*:} bash lab-queue.sh ${pair%:*}@rcr-sigir-e022 && say "${pair%:*} (${pair#*:}) ok" || say "${pair%:*} FAILED"
done
$PY choose_views.py $mine/e017x/chosen_views.txt >> $log 2>&1
VIEWS=$(cat $mine/e017x/chosen_views.txt); say "views for E042: $VIEWS"
run_lab r17a rcr-sigir-e022 $VIEWS $mine/e043/v256.pt
say "waiting for the E040 bank"
until ssh -o ConnectTimeout=30 -p 10533 root@90.84.236.149 'grep -aq "^done" /dev/shm/e040-bank.log && test -f /dev/shm/rcr-sigir-e040/bank-21.pt' 2>/dev/null; do sleep 120; done
mkdir -p /dev/shm/rcr-sigir-e040 $mine/e017x/per-query/rcr-sigir-e040
for attempt in 1 2 3; do
  ssh -o ConnectTimeout=30 -o ServerAliveInterval=15 -p 10533 root@90.84.236.149 "tar cf - -C /dev/shm/rcr-sigir-e040 common.pt bank-0.pt bank-21.pt" | tar xf - -C /dev/shm/rcr-sigir-e040 && break
done
say "E040 bank pulled: $(ls /dev/shm/rcr-sigir-e040 | tr '\n' ' ')"
run_lab r15a rcr-sigir-e040 $VIEWS $mine/e043/v256.pt
run_lab r15v rcr-sigir-e040 $mine/e041 ""
run_lab r15b rcr-sigir-e040 $VIEWS ""
run_lab r15c rcr-sigir-e040 $VIEWS $mine/e043/v256.pt
say "orch2 done"
