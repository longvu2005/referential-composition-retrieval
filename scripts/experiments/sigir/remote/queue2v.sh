#!/bin/bash
# GPU2 job queue: when PCR (r40a) is done, stop that process before its PCR-shuf (slow full scoring) and rerun
# PCR-shuf with held-out-only scoring (r42a); then r40c once GPU1's PCR-noperson and PCR-unanch exist.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
G="ssh -p 10533 -o StrictHostKeyChecking=no root@90.84.236.149"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$mine/e017x/per-query/rcr-sigir-e054 E058_MAPS=$mine/e058 E061_KEYS=$mine/e061/keys.pt
until grep -q "^PCR {" $mine/e017x/logs/r40a.log; do sleep 30; done
for p in $(pgrep -f "bash queue2[u].sh") $(pgrep -f "r40[a][.]json"); do kill $p; done
say "PCR done; r40a stopped before its slow PCR-shuf; queue2v: r42a (PCR-shuf, fast scoring)"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r42a.json $mine/e017x/r42a.out.json > $mine/e017x/logs/r42a.log 2>&1 && say "r42a ok" || say "r42a FAILED"
until $G "test -s $E017_STORE/PCR-noperson.npz && test -s $E017_STORE/PCR-unanch.npz" 2>/dev/null; do sleep 60; done
for n in PCR-noperson PCR-unanch; do scp -P 10533 -o StrictHostKeyChecking=no -q root@90.84.236.149:$E017_STORE/$n.npz $E017_STORE/; done
/venv/main/bin/python -u e042_lab.py $mine/e017x/r40c.json $mine/e017x/r40c.out.json > $mine/e017x/logs/r40c.log 2>&1 && say "r40c ok (E061 comparisons)" || say "r40c FAILED"
scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e017x/r40c.out.json root@90.84.236.149:$mine/e017x/
say "queue2v done"
