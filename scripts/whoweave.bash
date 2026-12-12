#!/usr/bin/env bash
# One resumable pipeline per seed; only frozen source features are shared.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-.venv-whoweave/bin/python}"
config="${CONFIG:-configs/whoweave.yaml}"
runtime="${RUNTIME_CONFIG:-configs/runtime/local.yaml}"
extra=()
read -r -a extra <<< "${EXTRA:-}"
usage() { echo "Usage: $0 {train|val|test|ablation <name|all>}" >&2; exit 2; }
[[ $# -ge 1 ]] || usage
stage="$1"
case "$stage" in
    train|val|test) [[ $# -eq 1 ]] || usage ;;
    ablation) [[ $# -eq 2 ]] || usage ;;
    *) usage ;;
esac
if [[ "$stage" == test && "${ALLOW_TEST:-0}" != 1 ]]; then
    echo "TEST requires ALLOW_TEST=1 after configuration and checkpoints are locked." >&2
    exit 2
fi
[[ -x "$python_bin" && ! -d "$python_bin" ]] || { echo "PYTHON must be an executable interpreter" >&2; exit 2; }
unset WHOWEAVE_TEST_GATE
if [[ "${ALLOW_TEST:-0}" == 1 && ( "$stage" == test || "$stage" == ablation ) ]]; then
    export WHOWEAVE_TEST_GATE="$stage"
fi
run() {
    local command="$1"
    shift
    local options=() overrides=() entry fixed key replace
    while [[ "${1:-}" == --* ]]; do
        if [[ "$1" == --resume ]]; then
            options+=("$1"); shift
        else
            options+=("$1" "$2"); shift 2
        fi
    done
    for entry in ${extra[@]+"${extra[@]}"}; do
        key="${entry%%=*}"; replace=0
        for fixed in "$@"; do [[ "${fixed%%=*}" != "$key" ]] || replace=1; done
        [[ "$replace" == 1 ]] || overrides+=("$entry")
    done
    overrides+=("$@")
    "$python_bin" tools/run.py "$command" --config "$config" --runtime "$runtime" ${options[@]+"${options[@]}"} \
        ${overrides[@]+--set "${overrides[@]}"}
}
read -r -a seeds <<< "$("$python_bin" -c '
import sys
sys.path.insert(0, "src")
from rcr.common.config import load_config, override_config, parse_overrides
from rcr.common.protocol import pipeline_seeds
cfg = override_config(load_config(sys.argv[1], sys.argv[2]), parse_overrides(sys.argv[3:]))
print(" ".join(map(str, pipeline_seeds(cfg))))
' "$config" "$runtime" ${extra[@]+"${extra[@]}"})"
test_evidence() {
    for seed in "${seeds[@]}"; do
        run predict-grounding --seed "$seed" ablation=null
        run build-evidence --seed "$seed" --split test evidence.allow_test=true rerank.evaluate.allow_test=true
    done
}
case "$stage" in
    train)
        run prepare-assets
        run build-features
        for seed in "${seeds[@]}"; do
            run train-grounding --seed "$seed" 'grounding.predict_splits=[val]'
            run train-coarse --seed "$seed" --resume
            run fit-evidence --seed "$seed"
            run build-evidence --seed "$seed" 'evidence.splits=[train,val]' evidence.allow_test=false rerank.evaluate.allow_test=false
            run train-reranker --seed "$seed" ablation=null
        done
        ;;
    val)
        run evaluate-reranker --split val ablation=null pipeline.seed=null
        ;;
    test)
        test_evidence
        run evaluate-reranker --split test ablation=null pipeline.seed=null evidence.allow_test=true rerank.evaluate.allow_test=true
        ;;
    ablation)
        read -r -a registered <<< "$("$python_bin" -c 'import sys; sys.path.insert(0,"src"); from rcr.whoweave.ablation import ABLATION_REGISTRY; print(" ".join(ABLATION_REGISTRY))')"
        if [[ "$2" == all ]]; then names=("${registered[@]}")
        elif [[ " ${registered[*]} " == *" $2 "* ]]; then names=("$2")
        else echo "Unknown ablation: $2" >&2; exit 2; fi
        if [[ "${ALLOW_TEST:-0}" == 1 ]]; then test_evidence; fi
        for name in "${names[@]}"; do
            for seed in "${seeds[@]}"; do run train-reranker --seed "$seed" "ablation=$name"; done
            run evaluate-reranker --split val "ablation=$name" pipeline.seed=null
            if [[ "${ALLOW_TEST:-0}" == 1 ]]; then
                run evaluate-reranker --split test "ablation=$name" pipeline.seed=null evidence.allow_test=true rerank.evaluate.allow_test=true
            fi
        done
        ;;
esac
