#!/bin/bash
# E050 v2 on GPU2 CPU: the four token variants with unit-length token states in parallel, then copy to GPU1.
run=/workspace/runs/rcr-acrr-20261207; prior=/workspace/runs/rcr-context-reasoner-20261206; mine=/workspace/runs/rcr-sigir-20261208
cd $prior/baseline-source-v2
export PYTHONPATH="src:." OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
for v in E050v2-ca E050v2-cab E050v2 E050v2-cab-shuf; do
  /venv/main/bin/python -u $mine/code/e050_membership.py $run $mine /dev/shm/rcr-sigir-e022 $mine/e050 $v --no-decision --threads 12 > $mine/e017x/logs/e050-$v.log 2>&1 &
done
wait
for v in E050v2-ca E050v2-cab E050v2 E050v2-cab-shuf; do
  scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e050/$v.pt $mine/e050/$v.json root@90.84.236.149:$mine/e050/ && echo "$v copied to GPU1"
done
ssh -p 10533 -o StrictHostKeyChecking=no root@90.84.236.149 "cd $prior/baseline-source-v2; PYTHONPATH=src:.:/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages CUDA_VISIBLE_DEVICES= /venv/main/bin/python -u $mine/code/e050_membership.py $run $mine /dev/shm/rcr-sigir-e022 $mine/e050 --decide-only --set v2 >> $mine/e017x/logs/e050.log 2>&1; echo \"\$(date -u +%Y-%m-%dT%H:%M) E050 v2 decision: \$(tr -d '\n ' < $mine/e050/decision-v2.json | cut -c1-300)\" >> $mine/e017x/logs/orch1.log"
