#!/usr/bin/env bash
# Run coarse, learned grounding, stage 2, or a stage-2 ablation.
set -euo pipefail

cd "$(dirname "$0")/../.."
python_bin="${PYTHON:-.venv-proposed/bin/python}"
stage="${1:-val}"
if [[ "$stage" == grounding || "$stage" == rerank || "$stage" == ablation ]]; then
    config="${CONFIG:-configs/proposed.yaml}"
    extra=()
    read -r -a extra <<< "${EXTRA:-}"
    if [[ "$stage" == grounding && "$#" -eq 1 ]]; then
        "$python_bin" tools/run.py train-grounding --config "$config" ${extra[@]+--set "${extra[@]}"}
        exit
    fi
    names=()
    if [[ "$stage" == rerank && "$#" -eq 1 ]]; then
        names=(apsi)
    elif [[ "$stage" == ablation && "$#" -eq 2 ]]; then
        read -r -a registered <<< "$("$python_bin" -c '
import sys
sys.path.insert(0, "src")
from rcr.proposed.ablation import REGISTRY
print(" ".join(REGISTRY))
')"
        if [[ "$2" == all ]]; then
            names=(apsi "${registered[@]}")
        elif [[ " ${registered[*]} " == *" $2 "* ]]; then
            names=("$2")
        else
            echo "Unknown ablation: $2 (choose from: ${registered[*]})" >&2
            exit 2
        fi
    else
        echo "Usage: $0 [val|test|grounding|rerank|ablation <name>|ablation all]" >&2
        exit 1
    fi
    for name in "${names[@]}"; do
        ablation="$name"
        [[ "$name" == apsi ]] && ablation=null
        sets=("rerank.output_dir=runs/proposed/stage2/$name"
              "rerank.run_name=proposed-stage2-$name" "ablation=$ablation")
        reference=()
        if [[ "$name" != apsi && -f runs/proposed/stage2/apsi/val-per-query.npz ]]; then
            reference=(rerank.evaluate.reference=runs/proposed/stage2/apsi/val-per-query.npz)
        fi
        "$python_bin" tools/run.py train-rerank --config "$config" --set "${sets[@]}" ${extra[@]+"${extra[@]}"}
        "$python_bin" tools/run.py evaluate-rerank --config "$config" --set "${sets[@]}" ${extra[@]+"${extra[@]}"} ${reference[@]+"${reference[@]}"}
    done
    exit
fi

split="${1:-val}"
if [[ "$#" -gt 1 || ( "$split" != val && "$split" != test ) ]]; then
    echo "Usage: $0 [val|test|grounding|rerank|ablation <name>|ablation all]" >&2
    exit 1
fi
if [[ "$split" == val ]]; then
    "$python_bin" tools/run.py prepare --config configs/proposed.yaml
    "$python_bin" tools/run.py build-cache --config configs/proposed.yaml
    "$python_bin" tools/run.py train --config configs/proposed.yaml
else
    selected_config="$("$python_bin" -c '
import sys
from pathlib import Path
sys.path.insert(0, "src")
from rcr.common.config import load_config
print(Path(load_config("configs/proposed.yaml")["output"]["dir"]) / "selected.yaml")
')"
    "$python_bin" tools/run.py run --config "$selected_config" --split test
fi
