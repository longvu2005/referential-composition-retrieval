#!/bin/bash
# E050: set-conditioned membership for every Subject (CPU). Usage: e047-run.sh [variant ...]
run=/workspace/runs/rcr-acrr-20261207; prior=/workspace/runs/rcr-context-reasoner-20261206; mine=/workspace/runs/rcr-sigir-20261208
cd $prior/baseline-source-v2
export PYTHONPATH="src:.:/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 HF_HOME=/dev/shm/rcr-siglip2-hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=
exec /venv/main/bin/python -u $mine/code/e050_membership.py $run $mine /dev/shm/rcr-sigir-e022 $mine/e050 "$@"
