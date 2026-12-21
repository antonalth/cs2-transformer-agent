#!/bin/bash
# Four independent PPO jobs. Identical seeds, initial state and decision budget.
set -euo pipefail
cd "$(dirname "$0")/../.."
prefix=${1:?supply a new experiment prefix}
[[ $prefix =~ ^[a-zA-Z][a-zA-Z0-9_]*$ ]]
root=tmp_model6/rl/persistent
test -s "$root/dm125_finish/55.pt"
test -s "$root/dm125_finish/optimizer.pt"
test -s tmp_model6/build/curriculum/libtransfer.so
docker ps --format '{{.Names}} {{.Status}}'
if docker ps --format '{{.Names}}' | grep -Eq '^(model6-rl-dm_ppo|arena-policy|arena-client_eval)'; then
    echo "Training or benchmarking is still active" >&2
    exit 1
fi
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
    awk '$1>1000 {exit 1} END{if(NR!=4)exit 1}'
profiles=(matched latency visual both)
for profile in "${profiles[@]}"; do
    test ! -e "$root/${prefix}_$profile"
    test ! -e "$root/${prefix}_$profile.log"
    ! tmux has-session -t "=${prefix}_$profile" 2>/dev/null || exit 1
done
args=(--single-gpu --joint --checkpoint dm125_finish/55 --resume-optimizer
      --worlds 16 --batch 4 --steps 20 --duration 30 --epochs 2 --players 24 --seed 1341011
      --noise .14 --action-noise .09 --lr .00009 --backbone-lr .000004
      --action-lr .000022 --local-lr .0000025 --style-weight .09
      --habits .03 .23 .14 --exploration 1.25)
for gpu in 0 1 2 3; do
    profile=${profiles[gpu]}
    name=${prefix}_$profile
    tmux new-session -d -s "$name" -c "$PWD" \
        "M6_GPU=$gpu M6_TIMEOUT=2400 bash transformers/model6/rl.sh dm_ppo $name --client-profile $profile ${args[*]} > $root/$name.log 2>&1"
    echo "GPU $gpu, tmux $name, output $root/$name.log"
done
