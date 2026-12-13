#!/usr/bin/env bash
# One resumable pipeline per seed; only frozen source features are shared.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-.venv-whoweave/bin/python}"
config="${CONFIG:-configs/whoweave.yaml}"
runtime="${RUNTIME_CONFIG:-configs/runtime/local.yaml}"
extra=()
read -r -a extra <<< "${EXTRA:-}"
usage() { echo "Usage: $0 {train|val|lock|test|ablation <name|all|priority>|grounding-ablation <name|all>}" >&2; exit 2; }
[[ $# -ge 1 ]] || usage
stage="$1"
case "$stage" in
    train|val|lock|test) [[ $# -eq 1 ]] || usage ;;
    ablation|grounding-ablation) [[ $# -eq 2 ]] || usage ;;
    *) usage ;;
esac
if [[ "$stage" == test && "${ALLOW_TEST:-0}" != 1 ]]; then
    echo "TEST requires ALLOW_TEST=1 after configuration and checkpoints are locked." >&2
    exit 2
fi
[[ -x "$python_bin" && ! -d "$python_bin" ]] || { echo "PYTHON must be an executable interpreter" >&2; exit 2; }
unset WHOWEAVE_TEST_GATE
if [[ "$stage" == test ]]; then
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
        run verify-official ablation=null pipeline.seed=null
        run extend-test-features ablation=null pipeline.seed=null
        test_evidence
        run evaluate-reranker --split test ablation=null pipeline.seed=null evidence.allow_test=true rerank.evaluate.allow_test=true
        read -r -a registered <<< "$("$python_bin" -c 'import sys; sys.path.insert(0,"src"); from rcr.common.official import official_methods; print(" ".join(official_methods()[1:]))')"
        for name in "${registered[@]}"; do
            for seed in "${seeds[@]}"; do
                run build-evidence --seed "$seed" --split test --part condition-views "ablation=$name" evidence.allow_test=true rerank.evaluate.allow_test=true
            done
            run evaluate-reranker --split test "ablation=$name" pipeline.seed=null evidence.allow_test=true rerank.evaluate.allow_test=true
        done
        ;;
    lock)
        run lock-official ablation=null pipeline.seed=null
        ;;
    grounding-ablation)
        read -r -a registered <<< "$("$python_bin" -c 'import sys; sys.path.insert(0,"src"); from rcr.whoweave.grounding.ablation import GROUNDING_ABLATIONS; print(" ".join(GROUNDING_ABLATIONS))')"
        if [[ "$2" == all ]]; then names=("${registered[@]}")
        elif [[ " ${registered[*]} " == *" $2 "* ]]; then names=("$2")
        else echo "Unknown grounding ablation: $2" >&2; exit 2; fi
        for name in "${names[@]}"; do
            for seed in "${seeds[@]}"; do
                run train-grounding --grounding-arm "$name" --seed "$seed" ablation=null 'grounding.predict_splits=[val]'
                if [[ "$name" != without-person-context ]]; then continue; fi
                run train-coarse --grounding-arm "$name" --seed "$seed" --resume ablation=null
                run fit-evidence --grounding-arm "$name" --seed "$seed" ablation=null
                run build-evidence --grounding-arm "$name" --seed "$seed" ablation=null 'evidence.splits=[train,val]' evidence.allow_test=false rerank.evaluate.allow_test=false
                run train-reranker --grounding-arm "$name" --seed "$seed" ablation=null
            done
            if [[ "$name" == without-person-context ]]; then
                run evaluate-reranker --grounding-arm "$name" --split val ablation=null pipeline.seed=null
            fi
        done
        ;;
    ablation)
        read -r -a registered <<< "$("$python_bin" -c 'import sys; sys.path.insert(0,"src"); from rcr.whoweave.ablation import ABLATION_REGISTRY; print(" ".join(ABLATION_REGISTRY))')"
        if [[ "$2" == all ]]; then names=("${registered[@]}")
        elif [[ "$2" == priority ]]; then
            read -r -a names <<< "$("$python_bin" -c 'import sys; sys.path.insert(0,"src"); from rcr.whoweave.ablation import PRIORITY_ABLATIONS; print(" ".join(PRIORITY_ABLATIONS))')"
        elif [[ " ${registered[*]} " == *" $2 "* ]]; then names=("$2")
        else echo "Unknown ablation: $2" >&2; exit 2; fi
        for name in "${names[@]}"; do
            for seed in "${seeds[@]}"; do
                run prepare-ablation --seed "$seed" "ablation=$name"
                run train-reranker --seed "$seed" "ablation=$name"
            done
            run evaluate-reranker --split val "ablation=$name" pipeline.seed=null
        done
        ;;
esac
