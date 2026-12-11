#!/bin/bash
# GPU2 CPU half of E050: E050 and E050-cab-shuf in parallel, then copy the results to GPU1.
run=/workspace/runs/rcr-acrr-20261207; prior=/workspace/runs/rcr-context-reasoner-20261206; mine=/workspace/runs/rcr-sigir-20261208
cd $prior/baseline-source-v2
export PYTHONPATH="src:." OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
for v in E050 E050-cab-shuf; do
  /venv/main/bin/python -u $mine/code/e050_membership.py $run $mine /dev/shm/rcr-sigir-e022 $mine/e050 $v --no-decision --threads 16 > $mine/e017x/logs/e050-$v.log 2>&1 &
done
wait
for v in E050 E050-cab-shuf; do
  scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e050/$v.pt $mine/e050/$v.json root@90.84.236.149:$mine/e050/ && echo "$v copied to GPU1"
done
