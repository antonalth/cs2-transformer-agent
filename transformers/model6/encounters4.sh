#!/bin/bash
# Compare the same 45 learned POVs in normal play and three shared DM layouts.
set -euo pipefail
cd "$(dirname "$0")/../.."
tag=${1:?unique experiment name}
[[ $tag =~ ^[a-zA-Z][a-zA-Z0-9_]*$ ]] || exit 2
out=tmp_model6/rl/persistent
mkdir -p "$out"
docker ps --format '{{.Names}} {{.Status}}'
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
cases=(round map wide compact)
for i in 0 1 2 3; do
    run=${tag}_${cases[i]}
    [[ ! -e $out/$run && ! -e $out/$run.log ]] || exit 3
    case $i in
        0) flags=(--seats 5 --worlds 9 --round) ;;
        1) flags=(--radius 0) ;;
        2) flags=(--radius 1400) ;;
        3) flags=(--radius 850) ;;
    esac
    M6_GPU=$i bash transformers/model6/rl.sh encounters "$run" "${flags[@]}" >"$out/$run.log" 2>&1 &
    pids[i]=$!
done
rc=0
for i in 0 1 2 3; do
    wait "${pids[i]}" || rc=1
    tail -n 2 "$out/${tag}_${cases[i]}.log"
done
exit "$rc"
