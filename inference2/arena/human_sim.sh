#!/bin/bash
# Paired evaluation from a host tmux session on a free evaluation GPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=${M6_GPU:?choose the simulation GPU}
[[ $gpu =~ ^[0-3]$ && $# -gt 0 && $(($#%2)) == 0 ]]
seeds=(81011 92117 93511 97037 136031 136153 136267 136409
       136519 136649 136721 136841 136963 137077 137191 137303)
while (( $# )); do
    label=$1 checkpoint=$2
    shift 2
    [[ $label =~ ^[a-zA-Z0-9_]+$ && $checkpoint =~ ^[a-zA-Z0-9_]+/[0-9]+$ ]]
    test -s "tmp_model6/rl/persistent/$checkpoint.pt"
    test ! -e ".local-cs2dm/media/$label.json"
    docker ps --format '{{.Names}} {{.Status}}'
    nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits |
        awk '$1>1000 {exit 1} END{if(NR!=1)exit 1}'
    TIMEOUT=850 inference2/arena/arena policy --client-eval --checkpoint "$checkpoint" \
        --save "$label" --motion --seeds "${seeds[@]}"
    test -s ".local-cs2dm/media/$label.json"
done
