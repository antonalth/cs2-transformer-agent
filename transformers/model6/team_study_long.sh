#!/bin/bash
# A single four-rank run, with planned checkpoint handoffs to closed-loop evaluation.
set -euo pipefail
cd "$(dirname "$0")/../.."
arm=${1:?selected study arm}
name=${2:?new run name}
seed=${3:-70619}
[[ $arm =~ ^[a-z_]+$ && $name =~ ^[a-z][a-z0-9_]*$ && $seed =~ ^[0-9]+$ ]]
dir=tmp_model6/rl/squad7/study19/$name/$arm
run() { bash transformers/model6/team_study.sh run "$@"; }
cutoff=${TRAIN_END:-$(date -d '2026-12-19 12:36:00 CET' +%s)}
(( cutoff > $(date +%s) ))
steps=0
resume=()
if [[ ${4:-} == resume ]]; then
    [[ -s $dir/latest.pt ]]
    resume=(--resume)
    steps=$(grep '"event": "save"' "$dir/events.jsonl" | tail -1 | sed -E 's/.*"step": ([0-9]+).*/\1/')
elif [[ -e $dir/latest.pt ]]; then
    echo 'Existing run. Use the same name, arm, seed and resume for a planned continuation.'
    exit 1
fi
for stop in 2000 6000 12000 20000 32000 48937; do
    (( stop>steps )) || continue
    run "${name}_train$stop" 43200 full "$name" --seed "$seed" --arms "$arm" \
        --until "$stop" --deadline "$cutoff" "${resume[@]}"
    resume=(--resume)
    steps=$(grep '"event": "full_stop"' "$dir/events.jsonl" | tail -1 | sed -E 's/.*"step": ([0-9]+).*/\1/')
    [[ $steps =~ ^[0-9]+$ && -s $dir/step$steps.pt ]]
    (( steps<stop || steps==48937 || $(date +%s)+360>cutoff )) && break
    run "${name}_dev$steps" 950 eval "$name" --arms "$arm" --parallel \
        --steps "$steps" --blocks 105 106 107 108 --split dev
done
# Commit the training cursor before any evaluation. Fresh test games have no role in the optimizer.
run "${name}_final$steps" 1100 eval "$name" --arms "$arm" --parallel --steps "$steps" \
    --blocks 111 112 113 114 115 116 117 118 --split test \
    --probes normal no_plan hold reverse silence no_motion personal frame_only no_visual no_sound ears
run "${name}_rounds$steps" 900 eval "$name" --arms "$arm" --parallel --steps "$steps" \
    --blocks 111 112 113 114 --kinds full late --probes
run "${name}_wav$steps" 450 realaudio "$name" --arms "$arm" --steps "$steps"
run "${name}_controls$steps" 950 eval "$name" --arms "$arm" --parallel --steps "$steps" \
    --blocks 111 112 113 114 --probes \
    --modes cool_no_plan cool_hold cool_reverse cool_personal cool_mute cool_ears cool_no_visual
