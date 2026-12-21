#!/bin/bash
# Run after dm_long.sh exits. Score the same POVs at every milestone,
# then replay the final policy on 64 distinct lobbies for the film.
set -euo pipefail
cd "$(dirname "$0")/../.."
prefix=${1:?completed queue prefix}
[[ $prefix =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]]
base=tmp_model6/rl/persistent
queue=$base/${prefix}_long
[[ $(cat "$queue/exit") == 0 ]]
read -r decisions checkpoint reference result < <(tail -1 "$queue/results.tsv")
[[ $decisions == 20000000 && $result == ok && -s $base/$checkpoint.pt ]]
runner=transformers/model6/rl.sh
log=$base/${prefix}_review
mkdir -p "$log"
: > "$log/exit"
exec > >(tee -a "$log/schedule.log") 2>&1
trap 'status=$?; echo "$status" > "$log/exit"; echo "Finished with code $status at $(date -Is)"' EXIT
loss=${prefix}_loss
movie=${prefix}_film

parallel_gpu() {
    local action=$1 rank pid failed=0
    shift
    local -a pids=()
    docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
        awk '$1>1000 {exit 1} END{if(NR!=4)exit 1}'
    for rank in 0 1 2 3; do
        M6_GPU=$rank M6_TIMEOUT=1200 bash "$runner" "$action" "$@" --rank "$rank" \
            > "$log/$action-$rank.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    ((failed == 0))
}

echo "Measuring BC retention at $(date -Is)"
if [[ ! -s $base/$loss/loss.json ]]; then
    parallel_gpu dm_loss "$prefix" "$loss"
    M6_TIMEOUT=90 bash "$runner" dm_loss_report "$prefix" "$loss"
fi
echo "Recording $checkpoint at $(date -Is)"
if [[ ! -s tmp_model6/rl/video/$movie/plan.json ]]; then
    M6_TIMEOUT=90 bash "$runner" dm_film_plan "$reference" "$movie"
fi
parallel_gpu dm_views "$reference" "$movie"
echo "Assembling film at $(date -Is)"
M6_TIMEOUT=1800 bash "$runner" dm_grid "$movie" --label 'MODEL 6   /   20M'
