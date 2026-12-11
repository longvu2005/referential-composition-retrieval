#!/bin/bash
# GPU2 job queue: E061 (amended) smoke, r40a (PCR, PCR-shuf), then r40c once GPU1's r40b arms exist.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch2.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
G="ssh -p 10533 -o StrictHostKeyChecking=no root@90.84.236.149"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export E017_BANK=/dev/shm/rcr-sigir-e054 E017_VIEWS=$mine/e041old E017_STORE=$mine/e017x/per-query/rcr-sigir-e054 E058_MAPS=$mine/e058 E061_KEYS=$mine/e061/keys.pt
say "queue2u start: E061 (amended) smoke, r40a"
rm -f $E017_STORE/smoke-P.npz
/venv/main/bin/python -u e042_lab.py $mine/e017x/r40smoke.json /tmp/r40smoke.out.json > $mine/e017x/logs/r40smoke.log 2>&1
grep -q "smoke-P cross-fit" $mine/e017x/logs/r40smoke.log || { say "E061 smoke FAILED"; exit 1; }
rm -f $E017_STORE/smoke-P.npz; say "E061 smoke ok: $(grep 'learned' $mine/e017x/logs/r40smoke.log | cut -c1-200)"
/venv/main/bin/python -u e042_lab.py $mine/e017x/r40a.json $mine/e017x/r40a.out.json > $mine/e017x/logs/r40a.log 2>&1 && say "r40a ok" || say "r40a FAILED"
until $G "test -s $E017_STORE/PCR-noperson.npz && test -s $E017_STORE/PCR-unanch.npz" 2>/dev/null; do sleep 60; done
for n in PCR-noperson PCR-unanch; do scp -P 10533 -o StrictHostKeyChecking=no -q root@90.84.236.149:$E017_STORE/$n.npz $E017_STORE/; done
/venv/main/bin/python -u e042_lab.py $mine/e017x/r40c.json $mine/e017x/r40c.out.json > $mine/e017x/logs/r40c.log 2>&1 && say "r40c ok (E061 comparisons)" || say "r40c FAILED"
scp -P 10533 -o StrictHostKeyChecking=no -q $mine/e017x/r40a.out.json $mine/e017x/r40c.out.json root@90.84.236.149:$mine/e017x/
say "queue2u done"
