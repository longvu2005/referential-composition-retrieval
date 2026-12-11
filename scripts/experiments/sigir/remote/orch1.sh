#!/bin/bash
# GPU1 chain v2: E040 grounding (old lab), E042 with the old caps (E041b views), E043 resolution.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 HF_HUB_CACHE=/dev/shm/rcr-siglip2-hf/hub HF_HUB_OFFLINE=1 PYTHONPATH=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/lib/python3.12/site-packages
PY=/venv/main/bin/python
say "orch1 v2 start"
while pgrep -f "e017_ban[k].py" > /dev/null; do sleep 60; done
grep -aq "^done" /dev/shm/e040-bank.log && say "E040 bank done" || say "E040 bank NOT done (see /dev/shm/e040-bank.log)"
mkdir -p $mine/e017x/per-query/rcr-sigir-e040 $mine/e043
cp $mine/e017x/per-query/rcr-sigir-e022/P-C-core.npz $mine/e017x/per-query/rcr-sigir-e040/v3-P-C-core.npz
$PY - <<PYEOF >> $log 2>&1
import torch
a=torch.load("/dev/shm/rcr-sigir-e022/bank-0.pt",map_location="cpu",weights_only=False)
b=torch.load("/dev/shm/rcr-sigir-e040/bank-0.pt",map_location="cpu",weights_only=False)
for sp in ("train","val"):
    print("query order identical", sp, list(a[sp]["sample_ids"])==list(b[sp]["sample_ids"]))
r=b["train"]["refs_all"]; print("E040 members per query: max", int((r>=0).sum(1).max()), "queries over 4:", int(((r>=0).sum(1)>4).sum()))
PYEOF
bash lab-queue.sh r15g@rcr-sigir-e040 && say "r15g (G-C-core, G-C-nocentre) finished" || say "r15g FAILED"
# r15b (A-cap) moved to GPU2: it needs the view chosen there
# E043 resolution subsets dropped: the area-binned diagnostic showed resolution is not the main gap
say "orch1 done"
