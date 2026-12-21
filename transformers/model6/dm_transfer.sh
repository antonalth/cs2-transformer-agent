#!/bin/bash
# Host launcher for one synchronized policy across the four local devices.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:?supply a new experiment identifier}
root=tmp_model6/rl/persistent
[[ $name =~ ^[a-zA-Z][a-zA-Z0-9_]*$ && ! -e $root/$name && ! -e $root/$name.log ]]
test -s "$root/dm125_finish/55.pt"
test -s "$root/dm125_finish/optimizer.pt"
test -s tmp_model6/build/curriculum/libtransfer.so
docker ps --format '{{.Names}} {{.Status}}'
if docker ps --format '{{.Names}}' | grep -Eq '^(model6-rl-dm_ppo|arena-policy)'; then
    echo "Training or benchmarking is still active" >&2
    exit 1
fi
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
    awk '$1>1000 {exit 1} END{if(NR!=4)exit 1}'
args=(--joint --transfer --checkpoint dm125_finish/55 --resume-optimizer
      --worlds 25 --batch 5 --steps 20 --duration 60 --epochs 2 --players 10 --seed 1301011
      --noise .14 --action-noise .09 --lr .00009 --backbone-lr .000004
      --action-lr .000022 --local-lr .0000025 --style-weight .09
      --habits .03 .23 .14 --exploration 1.25)
tmux new-session -d -s "m64_$name" -c "$PWD" \
    "M6_GPU=all M6_TIMEOUT=2400 bash transformers/model6/rl.sh dm_ppo $name ${args[*]} > $root/$name.log 2>&1"
echo "Session m64_$name, output $root/$name.log"
