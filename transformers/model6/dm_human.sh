#!/bin/bash
# Paired solo FFA trials. One optimizer per treatment, one GPU per optimizer.
set -euo pipefail
cd "$(dirname "$0")/../.."
prefix=${1:?supply an unused trial prefix}
[[ $prefix =~ ^[a-zA-Z][a-zA-Z0-9_]*$ ]]
root=tmp_model6/rl/persistent
test -s "$root/dm134_both/20.pt"
test -s "$root/dm134_both/optimizer.pt"
test -s tmp_model6/rl/dm_human_v1.npz
test -s tmp_model6/build/curriculum/libtransfer.so
docker ps --format '{{.Names}} {{.Status}}'
if docker ps --format '{{.Names}}' | grep -Eq '^(model6-rl-dm_ppo|arena-policy|arena-client_eval)'; then
    echo "Training or benchmarking is still active" >&2
    exit 1
fi
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
    awk '$1>1000 {exit 1} END{if(NR!=4)exit 1}'
arms=(a b c d)
for arm in "${arms[@]}"; do
    test ! -e "$root/${prefix}_$arm"
    test ! -e "$root/${prefix}_$arm.log"
    ! tmux has-session -t "=${prefix}_$arm" 2>/dev/null || exit 1
done
args=(--single-gpu --joint --client-profile both --checkpoint dm134_both/20 --resume-optimizer
      --worlds 16 --batch 4 --steps 20 --duration 60 --epochs 2 --players 24 --seed 1351011
      --noise .14 --action-noise .09 --lr .00009 --backbone-lr .000004
      --action-lr .000022 --local-lr .0000025)
for gpu in 0 1 2 3; do
    arm=${arms[gpu]}
    name=${prefix}_$arm
    case "$arm" in
        a) prior=(--style-weight .09 --habits .03 .23 .14 --exploration 1.25) ;;
        b) prior=(--exploration 0 --pro-kl .035) ;;
        c) prior=(--exploration 0 --discriminator .1) ;;
        d) prior=(--exploration 0 --pro-kl .035 --discriminator .1) ;;
    esac
    tmux new-session -d -s "$name" -c "$PWD" \
        "M6_GPU=$gpu M6_TIMEOUT=2600 bash transformers/model6/rl.sh dm_ppo $name ${args[*]} ${prior[*]} > $root/$name.log 2>&1"
    echo "GPU $gpu, tmux $name, output $root/$name.log"
done
