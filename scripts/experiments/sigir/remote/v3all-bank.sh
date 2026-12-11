#!/bin/bash
# v3 grounding (selector + SubjectGrounding fallback) with every grounded member stored (refs_all): the final bank.
run=/workspace/runs/rcr-acrr-20261207; prior=/workspace/runs/rcr-context-reasoner-20261206; mine=/workspace/runs/rcr-sigir-20261208
cd $prior/baseline-source-v2
export PYTHONPATH="src:.:/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 HF_HOME=/dev/shm/rcr-siglip2-hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec /venv/main/bin/python -u $mine/code/e017_bank.py --config configs/proposed.yaml --final-dir $run/inputs/dataset/data/final --detection-cache $run/inputs/cache/detections --scene-cache $run/inputs/scene-rois --crop-cache $mine/crops-train-val --native-text-cache $mine/native-train --reuse-native $run/inputs/d-native --plan $mine/plan --val-archive $run/baseline --output /dev/shm/rcr-sigir-v3all --singular-selector --val-pipeline --compact --checkpoints $prior/checkpoints/seed-0/best.pt $prior/checkpoints/seed-21/best.pt --fifos $mine/fifo/f0 $mine/fifo/f1 $mine/fifo/f2 $mine/fifo/f3 $mine/fifo/f4 $mine/fifo/f5
