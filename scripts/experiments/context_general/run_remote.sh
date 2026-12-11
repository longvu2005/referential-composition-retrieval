#!/usr/bin/env bash
# Run one reasoner config on the RTX 4060 and fetch its outputs.
# Usage: run_remote.sh <name> '<json config without "out">' [script]
set -euo pipefail
NAME=$1; CFG=$2; SCRIPT=${3:-reasoner.py}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
LOCAL=$ROOT/runs/rcr-context-general-20261207/arms
REMOTE=/workspace/runs/rcr-context-general-20261207
SSH=(ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 -p 10533 root@90.84.236.149)
mkdir -p "$LOCAL"
"${SSH[@]}" "mkdir -p $REMOTE/arms && cat > $REMOTE/$SCRIPT" < "$ROOT/scripts/experiments/context_general/remote/$SCRIPT" 2>/dev/null
FULL=$(python3 -c "import json,sys; c=json.loads(sys.argv[1]); c['out']='$REMOTE/arms/$NAME.pt'; print(json.dumps(c))" "$CFG")
printf '%s' "$FULL" | "${SSH[@]}" "cat > $REMOTE/arms/$NAME.json" 2>/dev/null
"${SSH[@]}" "cd $REMOTE && RCR_RUN=$REMOTE PYTHONUNBUFFERED=1 /workspace/runs/rcr-v12-rtx4060-20261205/.venv/bin/python $SCRIPT arms/$NAME.json" 2>&1 | grep -v -E "vast|Welcome|Have fun|AI agents|UserWarning|warnings.warn" | tee "$LOCAL/$NAME.log"
"${SSH[@]}" "cat $REMOTE/arms/$NAME.pt" > "$LOCAL/$NAME.pt" 2>/dev/null
ls -la "$LOCAL/$NAME.pt"
