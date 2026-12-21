#!/bin/bash
# A single offline stage, launched in a new host tmux. The caller supplies
# an absolute deadline, including for every container the stage launches.
set -euo pipefail
cd "$(dirname "$0")/../.."
deadline=${1:?Unix deadline}
name=${2:?fresh stage identifier}
ck=${3:?parent checkpoint}
steps=${4:?number of PPO rollouts, or 0 for an evaluation}
seed=${5:?training seed}
shift 5
[[ $name =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ && $ck =~ ^[a-zA-Z_][a-zA-Z0-9_]*/[0-9]+$ ]]
[[ $deadline =~ ^[0-9]+$ && $steps =~ ^[0-9]+$ && $seed =~ ^[0-9]+$ ]]
base=tmp_model6/rl/persistent
runner=transformers/model6/rl.sh
log=$base/${name}_job
mkdir "$log"
exec > >(tee -a "$log/schedule.log") 2>&1
trap 'status=$?; echo "$status" > "$log/exit"; echo "Finished with code $status at $(date -Is)"' EXIT
test -s "$base/$ck.pt"
reference=${M6_REFERENCE:-dm108_m20_eval}
if [[ $reference != "${name}_eval" ]]; then test -s "$base/$reference/score.json"; fi

guard() {
    docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
        awk '$1>1000 {exit 1} END{if(NR!=4)exit 1}'
    seconds=$((deadline - $(date +%s) - 25))
    ((seconds >= 20))
    if ((seconds > 4800)); then seconds=4800; fi
}

if ((steps > 0)); then
    guard
    test -s "$base/${ck%/*}/optimizer.pt"
    echo "Training $name from $ck for $steps rollouts at $(date -Is)"
    M6_GPU=all M6_TIMEOUT=$seconds bash "$runner" dm_ppo "$name" --joint --checkpoint "$ck" \
        --resume-optimizer --noise .20 --action-noise .15 --lr .0001 --seed "$seed" \
        --worlds 25 --batch 5 --steps "$steps" --epochs 2 --duration 60 "$@" > "$base/$name.log" 2>&1
    ck=$name/$steps
    test -s "$base/$ck.pt"
    test -s "$base/$name/optimizer.pt"
    set --
    if [[ ${M6_TRAIN_ONLY:-0} == 1 ]]; then exit 0; fi
fi

guard
echo "Evaluating $ck at $(date -Is)"
read -ra seeds <<< "${M6_SEEDS:-971003 971021 971137 971233 971329 971443 971563 971677}"
((${#seeds[@]} % 4 == 0))
n=$((${#seeds[@]}/4))
evaluation=${name}_eval
pids=()
shards=()
for gpu in 0 1 2 3; do
    shard=${evaluation}_gpu$gpu
    shards+=("$shard")
    record=()
    if [[ $gpu == 0 && ${M6_VIDEO:-0} == 1 ]]; then record=(--video); fi
    M6_GPU=$gpu M6_TIMEOUT=$seconds bash "$runner" dm_score "$shard" --checkpoint "$ck" \
        --solo --level normal --worlds 48 --camera-trace --seeds "${seeds[@]:gpu*n:n}" \
        "${record[@]}" "$@" > "$log/gpu$gpu.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
((failed == 0))
export M6_TIMEOUT=180
bash "$runner" dm_pool "$evaluation" "${shards[@]}" > "$log/pool.log" 2>&1
if [[ $reference != "$evaluation" ]]; then
    bash "$runner" dm_compare "$reference" "$evaluation" > "$log/compare.log" 2>&1
fi
bash "$runner" dm_behavior "$evaluation" --split dev
bash "$runner" dm_style "$evaluation"
bash "$runner" dm_habits "$evaluation"
