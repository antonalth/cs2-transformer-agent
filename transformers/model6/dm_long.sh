#!/bin/bash
# Run in a new host tmux session. Each stage hands the policy and AdamW
# moments to the next, releasing all four devices for matched evaluations.
set -euo pipefail
cd "$(dirname "$0")/../.."
prefix=${1:?supply a unique run prefix}
[[ $prefix =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]]
base=tmp_model6/rl/persistent
root=$base/${prefix}_long
mkdir "$root"
exec > >(tee -a "$root/schedule.log") 2>&1
trap 'status=$?; echo "$status" > "$root/exit"; echo "Finished with code $status at $(date -Is)"' EXIT
runner=transformers/model6/rl.sh
reference=dm107_joint
test -s "$base/$reference/score.json"
test -s "$base/dm106_joint/optimizer.pt"
df -Pk "$root" | awk 'NR==2 && $4<60000000 { exit 1 }'
seeds=(971003 971021 971137 971233 971329 971443 971563 971677)
stages=(start m05 m10 m15 m20)
steps=(2 50 52 52 53)
parent=dm106_joint/8
decisions=0

benchmark() {
    local name=$1 ck=$2 gpu shard pid failed=0
    local -a pids=() shards=()
    for gpu in 0 1 2 3; do
        shard=${name}_gpu$gpu
        shards+=("$shard")
        M6_GPU=$gpu M6_TIMEOUT=650 bash "$runner" dm_score "$shard" --checkpoint "$ck" \
            --solo --level normal --worlds 48 --camera-trace --seeds "${seeds[@]:gpu*2:2}" \
            > "$root/$shard.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    ((failed == 0)) || return 1
    M6_TIMEOUT=240 bash "$runner" dm_pool "$name" "${shards[@]}" > "$root/$name.pool.log" 2>&1 || return 1
    M6_TIMEOUT=240 bash "$runner" dm_compare "$reference" "$name" > "$root/$name.compare.log" 2>&1 || return 1
    M6_TIMEOUT=240 bash "$runner" dm_behavior "$name" --split dev > "$root/$name.behavior.log" 2>&1 || return 1
    cat "$base/$name/paired.json"
    echo
}

for i in "${!stages[@]}"; do
    name=${prefix}_${stages[i]}
    n=${steps[i]}
    extra=()
    tail_seconds=60
    if [[ ${stages[i]} == m20 ]]; then
        tail_seconds=20
        extra=(--last-duration "$tail_seconds")
    fi
    decisions=$((decisions + 4*25*16*((n-1)*60+tail_seconds)))
    echo "Training $name from $parent to $decisions decisions at $(date -Is)"
    if [[ $i == 0 && ${2:-} == --after-start ]]; then
        # Attach to the initial two rollouts already launched in their own tmux.
        while tmux has-session -t "=$name" 2>/dev/null; do sleep 3; done
    else
        M6_GPU=all M6_TIMEOUT=7200 bash "$runner" dm_ppo "$name" --joint --checkpoint "$parent" \
            --resume-optimizer --noise .20 --action-noise .15 --lr .0001 --seed "$((1005101+i*4000))" \
            --worlds 25 --batch 5 --steps "$n" --epochs 2 --duration 60 "${extra[@]}" \
            > "$base/$name.log" 2>&1
    fi
    parent=$name/$n
    test -s "$base/$parent.pt"
    test -s "$base/$name/optimizer.pt"
    echo "Evaluating $parent on 384 matches at $(date -Is)"
    if benchmark "${name}_eval" "$parent"; then
        result=ok
    else
        echo "Benchmark failed for $parent. See $root/${name}_eval*.log"
        result=failed
    fi
    printf '%s\t%s\t%s\t%s\n' "$decisions" "$parent" "${name}_eval" "$result" >> "$root/results.tsv"
done
[[ $decisions == 20000000 ]]
if grep -q 'failed$' "$root/results.tsv"; then exit 2; fi
