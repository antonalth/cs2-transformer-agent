#!/bin/bash
# Host launcher. Each GPU runs one independent all-teammate PPO experiment.
set -euo pipefail
cd "$(dirname "$0")/../.."
tag=${1:?unique experiment name}
[[ $tag =~ ^[a-zA-Z][a-zA-Z0-9_]*$ ]] || exit 2
out=tmp_model6/rl/persistent
arms=(outcome human dm dm_damage)
docker ps --format '{{.Names}} {{.Status}}'
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
for gpu in "${!arms[@]}"; do
    nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits |
        awk '$1>1000 {exit 1} END{if(NR!=1)exit 1}'
    run=${tag}_${arms[gpu]}
    [[ ! -e $out/$run && ! -e $out/$run.log ]] || exit 3
done
pids=()
for gpu in "${!arms[@]}"; do
    arm=${arms[gpu]}
    run=${tag}_$arm
    M6_TIMEOUT=129600 M6_GPU=$gpu bash transformers/model6/rl.sh team "$run" \
        --arm "$arm" --worlds 9 --steps 128 --eval-worlds 24 --decisions 10000000 \
        --dm-until 2000000 --radius 0 >"$out/$run.log" 2>&1 &
    pids+=("$!")
    echo "GPU $gpu → $out/$run.log"
done
rc=0
for gpu in "${!arms[@]}"; do
    wait "${pids[gpu]}" || rc=1
    tail -n 2 "$out/${tag}_${arms[gpu]}.log"
done
exit "$rc"
