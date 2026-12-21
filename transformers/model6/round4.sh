#!/bin/bash
# Host only. Each GPU gets a separate policy, optimizer, RNG and output directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
action=${1:?bench, controls, or train}
tag=${2:?unique run prefix}
[[ $tag =~ ^[a-zA-Z][a-zA-Z0-9_]*$ ]] || exit 2
out=tmp_model6/rl/persistent
mkdir -p "$out"
arms=(round mixed temporal replay)
case $action in
    bench) extra=(--benchmark 4 --unfreeze 0); duration=900 ;;
    controls) arms=(native idle policy); duration=1800 ;;
    train) extra=(--worlds 128); duration=86400 ;;
    *) exit 2 ;;
esac
docker ps --format '{{.Names}} {{.Status}}'
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
for gpu in "${!arms[@]}"; do
    nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits |
        awk '$1>1000 {exit 1} END{if(NR!=1)exit 1}'
    [[ ! -e $out/${tag}_${arms[gpu]} && ! -e $out/${tag}_${arms[gpu]}.log ]] || exit 3
done
pids=()
for gpu in "${!arms[@]}"; do
    arm=${arms[gpu]}
    if [[ $action == controls ]]; then
        flags=(--control "$arm")
    else
        flags=(--arm "$arm" "${extra[@]}")
    fi
    if [[ $action == bench && $gpu == 2 ]]; then flags+=(--verify); fi
    log=$out/${tag}_$arm.log
    M6_TIMEOUT=$duration M6_GPU=$gpu bash transformers/model6/rl.sh rounds "${tag}_$arm" "${flags[@]}" >"$log" 2>&1 &
    pids+=("$!")
    echo "GPU $gpu → $log"
done
rc=0
for i in "${!pids[@]}"; do
    wait "${pids[i]}" || rc=1
    tail -n 3 "$out/${tag}_${arms[i]}.log"
done
exit "$rc"
