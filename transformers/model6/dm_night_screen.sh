#!/bin/bash
# Matched low-cost controller screen. The default score comparisons use
# disjoint starts, and are collected separately from this selection set.
set -euo pipefail
cd "$(dirname "$0")/../.."
deadline=${1:?Unix deadline}
prefix=${2:?fresh prefix}
ck=${3:?parent checkpoint}
[[ $prefix =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ && $ck =~ ^[a-zA-Z_][a-zA-Z0-9_]*/[0-9]+$ ]]
[[ $deadline =~ ^[0-9]+$ ]]
base=tmp_model6/rl/persistent
runner=transformers/model6/rl.sh
log=$base/${prefix}_job
mkdir "$log"
exec > >(tee -a "$log/schedule.log") 2>&1
trap 'status=$?; echo "$status" > "$log/exit"; echo "Finished with code $status at $(date -Is)"' EXIT
test -s "$base/$ck.pt"
names=()
batch() {
    local options name gpu=0 seconds pid failed=0
    local -a pids=() params=()
    docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
        awk '$1>1000 {exit 1} END{if(NR!=4)exit 1}'
    seconds=$((deadline - $(date +%s) - 25))
    ((seconds >= 20))
    if ((seconds > 600)); then seconds=600; fi
    for options in "$@"; do
        read -ra params <<< "$options"
        name=${prefix}_${params[0]}
        echo "$name at $(date -Is) $options"
        names+=("$name")
        M6_GPU=$gpu M6_TIMEOUT=$seconds bash "$runner" dm_score "$name" --checkpoint "$ck" \
            --solo --level normal --worlds 48 --camera-trace --seeds 1134113 1134199 "${params[@]:1}" \
            > "$log/$name.log" 2>&1 &
        pids+=("$!")
        gpu=$((gpu+1))
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    ((failed == 0))
}

if [[ ${M6_BLEND:-0} == 3 ]]; then
    batch 'base' 'threshold --threshold .55' 'center --focus 2' 'cool --local-temp .25'
    batch 'still --local-temp .26 --focus 2 --threshold .35' \
        'near --local-temp .3 --focus 1.5 --threshold .55 --continuity 2.2' \
        'stable --local-temp .28 --focus 2.5 --glide .4 --damping .10 --continuity 2.2' \
        'smooth --local-temp .25 --focus 1.5 --damping .14 --continuity 2'
    batch 'move --damping .09 --glide .3 --threshold .35 --local-temp .25 --lateral 3.45' \
        'pause --focus 1 --glide .36 --persist 1.65 --drive -.65 --threshold .3' \
        'button --continuity 1.75 --feedback 3.8 --local-temp .25 --lateral 3.45' \
        'light --local-temp .3 --focus 1.5 --damping .055 --continuity 1.8 --feedback 4'
elif [[ ${M6_BLEND:-0} == 2 ]]; then
    batch 'base' 'center --focus 2' 'focus --focus 4' 'mild --focus 1'
    batch 'cool --local-temp .25' 'warm --local-temp .5' 'threshold --threshold .8' \
        'calm --focus 2 --smooth 5.5 --gentle 1.6'
    batch 'turns --glide .32 --damping 0 --continuity 0' \
        'button --continuity 2.6 --feedback 3.2' \
        'tempo --continuity 2.6 --feedback 4.7 --damping .045 --lateral 3.25' \
        'keep --focus 1 --glide .33 --damping .025 --continuity 1.85 --lateral 3.15'
elif [[ ${M6_BLEND:-0} == 1 ]]; then
    batch 'base' 'glide --glide .34' 'active --damping .25 --glide .005' \
        'quarter --damping .25'
    movement='--lateral 3 --persist 1.8'
    batch "feet $movement" "flow $movement --glide .37 --damping .11" \
        "timing $movement --continuity 2.25" "slow $movement --glide .46 --damping .19"
    batch "walk $movement --glide .34 --damping .135 --continuity 1.75" \
        "timed $movement --glide .28 --damping .18 --continuity 2.5" \
        "fast $movement --travel-camera .65 --damping .16 --continuity 1.5" \
        'quiet --lateral 3.25 --persist 2.35 --damping .14 --glide .4 --continuity 2.25'
else
batch 'base' 'damp --damping .16' 'firm --damping .34' 'travel --travel-camera .50'
batch 'held --continuity 2.5' 'long --continuity 4' 'lateral --persist 1.6 --lateral 3.2' \
    'soft --settle .80'
batch 'light --damping .16 --continuity 2 --persist 1.35 --lateral 2.9' \
    'balanced --damping .22 --continuity 3 --travel-camera .65 --persist 1.6 --lateral 3.2' \
    'steady --damping .14 --settle .75 --continuity 2.5 --travel-camera .7 --persist 1.4 --lateral 3' \
    'walk --travel-camera .6 --persist 1.6 --lateral 3.2 --continuity 2.5'
fi
export M6_TIMEOUT=400
bash "$runner" dm_style "${names[@]}"
bash "$runner" dm_habits "${names[@]}"
printf '%s\n' "${names[@]}" > "$log/names"
