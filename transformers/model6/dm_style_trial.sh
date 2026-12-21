#!/bin/bash
# Four matched comparisons on the offline simulator. Launch in a fresh host tmux.
set -euo pipefail
cd "$(dirname "$0")/../.."
prefix=${1:?unique experiment name}
[[ $prefix =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]]
base=tmp_model6/rl/persistent
runner=transformers/model6/rl.sh
parent=dm108_m20/53
reference=dm108_m20_eval
test -s "$base/$parent.pt"
test -s "$base/$reference/score.json"
test -s tmp_model6/rl/dm_style_v1_train.npz
log=$base/${prefix}_suite
mkdir "$log"
exec > >(tee -a "$log/schedule.log") 2>&1
trap 'status=$?; echo "$status" > "$log/exit"; echo "Finished with code $status at $(date -Is)"' EXIT
seeds=(971003 971021 971137 971233 971329 971443 971563 971677)

check_idle() {
    docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
        awk '$1>1000 {exit 1} END{if(NR!=4)exit 1}'
}

score() {
    local name=$1 ck=$2 baseline=$3 gpu shard pid failed=0
    shift 3
    local -a pids=() shards=() record=()
    echo "Evaluating $name at $(date -Is)"
    check_idle
    for gpu in 0 1 2 3; do
        shard=${name}_gpu$gpu
        shards+=("$shard")
        record=()
        if [[ $gpu == 0 ]]; then record=(--video); fi
        M6_GPU=$gpu M6_TIMEOUT=650 bash "$runner" dm_score "$shard" --checkpoint "$ck" \
            --solo --level normal --worlds 48 --camera-trace --seeds "${seeds[@]:gpu*2:2}" "${record[@]}" "$@" \
            > "$log/$shard.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    ((failed == 0))
    M6_TIMEOUT=150 bash "$runner" dm_pool "$name" "${shards[@]}" > "$log/$name.pool.log" 2>&1
    M6_TIMEOUT=150 bash "$runner" dm_compare "$baseline" "$name" > "$log/$name.compare.log" 2>&1
    M6_TIMEOUT=150 bash "$runner" dm_behavior "$name" --split dev
    M6_TIMEOUT=150 bash "$runner" dm_style "$name"
    printf '%s\t%s\t%s\n' "$name" "$ck" "$baseline" >> "$log/results.tsv"
}

train_branch() {
    local name=$1 weight=$2
    echo "Training $name at $(date -Is)"
    check_idle
    M6_GPU=all M6_TIMEOUT=1500 bash "$runner" dm_ppo "$name" --joint --checkpoint "$parent" \
        --resume-optimizer --noise .20 --action-noise .15 --lr .0001 --seed 1090173 \
        --worlds 25 --batch 5 --steps 8 --epochs 2 --duration 60 --style-weight "$weight" \
        > "$base/$name.log" 2>&1
    test -s "$base/$name/8.pt"
}

M6_TIMEOUT=150 bash "$runner" dm_style "$reference"
score "${prefix}_strong" "$parent" "$reference" --smooth 10 --gentle 0
score "${prefix}_settle" "$parent" "$reference" --settle .97
train_branch "${prefix}_plain" 0
train_branch "${prefix}_style" .09
score "${prefix}_plain_eval" "${prefix}_plain/8" "$reference"
score "${prefix}_style_eval" "${prefix}_style/8" "${prefix}_plain_eval"
