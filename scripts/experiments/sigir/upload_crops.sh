#!/usr/bin/env bash
# Pack TRAIN crops chunk by chunk and encode them on the RTX 4060.
# Usage: upload_crops.sh <first chunk> <last chunk> [workers]
set -u
cd /Volumes/T9/referential-composition-retrieval
export PYTHONPATH=src:.
PY=/opt/anaconda3/envs/binding-cpr/bin/python
SSH="ssh -o ConnectTimeout=30 -o ServerAliveInterval=20 -o ServerAliveCountMax=6 -p 10533 root@90.84.236.149"
REMOTE=/workspace/runs/rcr-sigir-20261208
RPY=/workspace/runs/rcr-v12-rtx4060-20261205/.venv/bin/python
one() {
    k=$1
    for attempt in 1 2 3 4; do
        if $SSH "test -s $REMOTE/crops/chunk-$k.pt" 2>/dev/null; then echo "chunk $k present"; return 0; fi
        $PY -m scripts.experiments.sigir.pack_crops chunk "$k" 2>/dev/null |
            $SSH "cd $REMOTE && HF_HUB_CACHE=/dev/shm/rcr-siglip2-hf/hub HF_HUB_OFFLINE=1 $RPY code/encode_crops.py crops/chunk-$k.pt 32 2>&1 | tail -1" 2>/dev/null |
            sed "s/^/chunk $k attempt $attempt: /"
    done
    $SSH "test -s $REMOTE/crops/chunk-$k.pt" 2>/dev/null || echo "chunk $k FAILED"
}
export -f one; export PY SSH REMOTE RPY
seq "$1" "$2" | xargs -P "${3:-5}" -I{} bash -c 'one {}'
echo "upload pass $1-$2 finished at $(date)"
