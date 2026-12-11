#!/bin/bash
# GPU1 half of E050 (the name keeps orch1g waiting while it runs): after E050-c, run E050-ca and
# E050-cab, wait for E050 and E050-cab-shuf from GPU2, then take the pre-registered decision.
run=/workspace/runs/rcr-acrr-20261207; prior=/workspace/runs/rcr-context-reasoner-20261206; mine=/workspace/runs/rcr-sigir-20261208
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
until [ -s $mine/e050/E050-c.json ]; do sleep 20; done
sleep 5; pkill -f "e050_membership.py" ; sleep 3
say "E050 split: E050-c done on GPU1; E050-ca, E050-cab on GPU1; E050, E050-cab-shuf on GPU2 CPU"
cd $prior/baseline-source-v2
export PYTHONPATH="src:.:/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
/venv/main/bin/python -u $mine/code/e050_membership.py $run $mine /dev/shm/rcr-sigir-e022 $mine/e050 E050-ca E050-cab --no-decision >> $mine/e017x/logs/e050.log 2>&1 || say "E050 (GPU1 half) FAILED"
until [ -s $mine/e050/E050.json ] && [ -s $mine/e050/E050-cab-shuf.json ]; do sleep 30; done
/venv/main/bin/python -u $mine/code/e050_membership.py $run $mine /dev/shm/rcr-sigir-e022 $mine/e050 --decide-only >> $mine/e017x/logs/e050.log 2>&1 && say "E050 decision: $(cat $mine/e050/decision.json | tr -d '\n ' | cut -c1-300)" || say "E050 decision FAILED"
