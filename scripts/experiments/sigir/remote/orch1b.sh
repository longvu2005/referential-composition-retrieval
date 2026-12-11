#!/bin/bash
# GPU1 follow-up: target-side cap and patch complement on bank v3 (E040 grounding was rejected), whole-sentence views.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 HF_HUB_CACHE=/dev/shm/rcr-siglip2-hf/hub HF_HUB_OFFLINE=1 PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
PY=/venv/main/bin/python
until grep -q "orch1 done" $log; do sleep 60; done
say "orch1b start"
RCR_RUN=$mine/e041b $PY -u e041_encode.py $mine/plan/ownership.json $mine/e041b/views.pt > $mine/e017x/logs/e041b_encode_gpu1.log 2>&1
mkdir -p $mine/e041s
$PY - <<PYEOF >> $log 2>&1
import torch, shutil
src=torch.load("$mine/e041b/views.pt",map_location="cpu"); v=src["vectors"].clone()
v[:,0]=v[:,2]; v[:,1]=v[:,2]
torch.save({**src,"vectors":v,"note":"every Subject reads the whole sentence (no attribution)"}, "$mine/e041s/views.pt")
shutil.copy("$mine/e041b/index_unified.json","$mine/e041s/index_unified.json")
PYEOF
say "e041s views md5 $(md5sum $mine/e041s/views.pt | cut -d' ' -f1)"
mkdir -p $mine/e043
$PY -u e043_extract.py $mine/e039/lb256 $mine/e043/v256.pt 256 1 > $mine/e017x/logs/e043_extract256_gpu1.log 2>&1 && say "E043 extract 256 (GPU1) ok" || say "E043 extract 256 (GPU1) FAILED"
E042_CONTEXT=$mine/e043/v256.pt E017_BANK=/dev/shm/rcr-sigir-e022 E017_VIEWS=$mine/e041s E017_STORE=$mine/e017x/per-query/rcr-sigir-e022 \
  $PY -u e042_lab.py $mine/e017x/r19.json $mine/e017x/r19.out.json > $mine/e017x/logs/r19.log 2>&1 && say "r19 ok" || say "r19 FAILED"
say "orch1b done"
