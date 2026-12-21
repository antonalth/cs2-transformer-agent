#!/bin/bash
# Host launcher for the Model 6.2 ablations. The four independent jobs share
# one cache. Pass four treatment names for a fit or an evaluation wave.
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=${1:?cache, fit, dev or test with optional slow_ or plan_ prefix, plan_ppo or plan_dm}
prefix=""
if [[ $stage == slow_* || $stage == plan_* || $stage == roam_* ]]; then
    prefix=${stage%%_*}_
    stage=${stage#*_}
fi
name=${2:?use a new run name for cache}
shift 2
[[ $name =~ ^[a-zA-Z][a-zA-Z0-9_]*$ ]]
root=tmp_model6/rl/$name
docker ps --format '{{.Names}} {{.Status}}'
if docker ps --format '{{.Names}}' |grep -Eq '^(model6-rl-executor-|model6-rl-dm_ppo|arena-policy|arena-client_eval)'; then exit 1; fi
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
    awk '$1>1000 {exit 1} END{if(NR!=4)exit 1}'
if [[ $stage == cache ]]; then
    mkdir "$root"
    arms=(0 1 2 3)
else
    [[ $# == 4 && $stage =~ ^(fit|dev|test|ppo|dm)$ ]]
    if [[ $stage == ppo || $stage == dm ]]; then [[ $prefix == plan_ || $stage == dm && $prefix == roam_ ]]; fi
    arms=("$@")
    for g in 0 1 2 3; do
        test -s "$root/train$g.pt"
        test -s "$root/dev$g.pt"
        test -s "$root/test$g.pt"
    done
    if [[ $prefix == roam_ && $stage != fit ]]; then
        for model in prev carry short long; do test -s "$root/$model.pt"; done
    fi
fi
for arm in "${arms[@]}"; do
    [[ $arm =~ ^[a-zA-Z0-9_]+$ ]]
    test ! -e "$root/${stage}_$arm.log"
    if [[ $stage =~ ^(dev|test)$ && $prefix != roam_ ]]; then test -s "$root/$arm.pt"; fi
done
for g in 0 1 2 3; do
    arm=${arms[g]}
    session=${name}_${stage}_$arm
    action=$stage
    extra=""
    if [[ $stage =~ ^(fit|ppo|dm)$ ]]; then extra="--arm $arm"; fi
    if [[ $stage =~ ^(dev|test)$ ]]; then action=evaluate; extra="--arm $arm --split $stage"; fi
    tmux new-session -d -s "$session" -c "$PWD" \
        "M6_GPU=$g M6_TIMEOUT=1600 bash transformers/model6/rl.sh executor $prefix$action $name --gpu $g $extra > $root/${stage}_$arm.log 2>&1"
    echo "GPU $g tmux $session"
done
