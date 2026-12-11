#!/bin/bash
# Restart the E040 bank: wait for all reference shards, start the bank, feed its FIFOs from disk, then orch1.
mine=/workspace/runs/rcr-sigir-20261208; cd $mine/code
log=$mine/e017x/logs/orch1.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
expected=51
until [ "$(ls $mine/e040/refs/part*.tar 2>/dev/null | wc -l)" -ge $expected ]; do sleep 30; done
say "E040 restart: $expected reference shards on disk"
(bash e040-bank.sh > /dev/shm/e040-bank.log 2>&1 &)
sleep 90
/venv/main/bin/python -u feed_fifos.py $mine/e040/refs $mine/fifo/f0 $mine/fifo/f1 $mine/fifo/f2 $mine/fifo/f3 $mine/fifo/f4 $mine/fifo/f5 >> $log 2>&1
say "E040 FIFOs fed"
while pgrep -f "e017_ban[k].py" > /dev/null; do sleep 60; done
grep -aq "^done" /dev/shm/e040-bank.log && say "E040 bank rebuilt" || say "E040 bank FAILED (see /dev/shm/e040-bank.log)"
bash orch1.sh
