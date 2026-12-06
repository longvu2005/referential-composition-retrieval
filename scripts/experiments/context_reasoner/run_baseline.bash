#!/usr/bin/env bash
set -eu

run=${RCR_RUN_DIR:-runs/rcr-context-reasoner-20261206}
remote=${RCR_REMOTE_HOST:-root@90.84.236.149}
port=${RCR_REMOTE_PORT:-10533}
remote_run=/workspace/runs/rcr-context-reasoner-20261206
source=${RCR_BASELINE_SOURCE:-baseline-source-v2}
sha=$(awk 'NR == 1 {print $1}' "$run/$source.sha256")
mkdir -p "$run/baseline"

for pair in "$@"; do
    cohort=${pair%:*}
    seed=${pair#*:}
    output="$run/baseline/$cohort-$seed"
    if [[ -f "$output.pt" ]]; then
        continue
    fi
    attempt=$(mktemp "$output.XXXXXX")
    if ssh -p "$port" -o BatchMode=yes -o ServerAliveInterval=15 \
        "$remote" bash -s -- "$cohort" "$seed" "$sha" "$remote_run" "$source" \
        > "$attempt" 2> "$attempt.log" <<'RCR_REMOTE'
set -eu
run=$4
pilot=/workspace/runs/rcr-context-science-20261205/pilot-input
siglip=/workspace/runs/rcr-siglip2-pilot-20261205
identity=/dev/shm/rcr-siglip2-identity-pilot-20261205
env_dir=/workspace/runs/rcr-v12-rtx4060-20261205/.venv
text="$siglip/text"
split=val
final="$pilot/dev"
case "$1" in
    dev) ;;
    train) split=train ;;
    confirm) final="$pilot/confirm" ;;
    extra) final="$identity/expanded-input-stage/expanded-input/final"
           text="$identity/expanded/text" ;;
    *) exit 2 ;;
esac
cd "$run/$5"
export PYTHONPATH="src:.:$env_dir/lib/python3.12/site-packages"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/dev/shm/rcr-siglip2-hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1
"$env_dir/bin/python" -m scripts.experiments.context_reasoner.baseline \
    --device cuda --split "$split" --final-dir "$final" \
    --detection-cache "$pilot/cache/detections" --scene-cache "$siglip/scene-roi-converted" \
    --crop-cache "$identity/crops" --text-cache "$text" \
    --native-text-cache "$run/native-$1" \
    --reuse-native "/workspace/runs/rcr-d-a4-production-20261206/parity-native-text" \
    --checkpoint "$run/checkpoints/seed-$2/best.pt" --source-sha256 "$3"
RCR_REMOTE
    then
        mv "$attempt" "$output.pt"
    else
        mv "$attempt" "$attempt.partial"
    fi
    tail -n 3 "$attempt.log" | tr '\r' '\n' | tail -5
done
