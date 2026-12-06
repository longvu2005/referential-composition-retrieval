#!/usr/bin/env bash
# Parallel download of one server file in N byte ranges, verified by SHA-256.
# Usage: fetch.sh <remote-path> <local-path> [streams]
set -euo pipefail
REMOTE=$1; LOCAL=$2; N=${3:-6}
SSH=(ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 -p 10533 root@90.84.236.149)
read -r SIZE SHA < <("${SSH[@]}" "stat -c %s '$REMOTE'; sha256sum '$REMOTE' | cut -d' ' -f1" 2>/dev/null | tr '\n' ' ') || true
MB=$(( (SIZE + 1048575) / 1048576 )); PER=$(( (MB + N - 1) / N ))
for k in $(seq 0 $((N-1))); do
  "${SSH[@]}" "dd if='$REMOTE' bs=1M skip=$((k*PER)) count=$PER status=none" > "$LOCAL.part$k" 2>/dev/null &
done
wait
cat $(for k in $(seq 0 $((N-1))); do echo "$LOCAL.part$k"; done) > "$LOCAL"
rm -f "$LOCAL".part*
GOT=$(shasum -a 256 "$LOCAL" | cut -d' ' -f1)
[ "$GOT" = "$SHA" ] && echo "verified $LOCAL $SIZE bytes sha256 $SHA" || { echo "SHA mismatch $GOT != $SHA"; exit 1; }
