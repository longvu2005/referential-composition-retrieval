#!/bin/bash
# GPU3: pull experiment caches straight from GPU1 (GPU3's key authorized on GPU1 by the user, 2026-12-10), then mark them ready for queue3a.sh.
mine=/workspace/runs/rcr-sigir-20261208; log=$mine/e017x/logs/orch3.log; say(){ echo "$(date -u +%Y-%m-%dT%H:%M) $*" >> $log; }
g1="ssh -o ConnectTimeout=30 -p 10533 root@90.84.236.149"
pull(){ for t in 1 2 3; do $g1 "tar -C / -cf - $2" 2>/dev/null | tar -C / -xf - && { touch $1; say "pulled $2"; return 0; }; sleep 20; done; say "pull FAILED $2"; return 1; }
pull $mine/crops-train-val/.ready ${mine#/}/crops-train-val
pull $mine/e061/.ready ${mine#/}/e061
pull /dev/shm/e058/.ready dev/shm/e058
