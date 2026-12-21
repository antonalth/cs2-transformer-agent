#!/bin/bash
# Host tmux continuation of a specific WSD job with an exit marker.
set -euo pipefail
cd "$(dirname "$0")/../.."
source_run=${1:?expected source run}
name=${2:?expected new benchmark name}
[[ $source_run =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ && $name =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]]
folder=${M6_SEVEN:-/mnt/trainingdata/model6-features/seven}/runs/$source_run
marker=tmp_model6/wsd/$source_run.exit
test -f "$folder/metrics.jsonl"
test ! -e "tmp_model6/heads/$name"
echo "Waiting for $source_run to finish at $(date -Is)"
while [[ ! -s $marker ]]; do sleep 15; done
test "$(cat "$marker")" = 0
test -s "$folder/final-cooled.pt"
tail -1 "$folder/metrics.jsonl" | grep '"stage": "done"'
docker ps
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
jobs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [[ -n $jobs || -n $(docker ps --filter name=model6-heads -q) ]]; then
    echo 'GPUs or head benchmark already in use, leaving other processes untouched'
    exit 1
fi
df -Pk tmp_model6 | awk 'NR==2 && $4<5242880 { exit 1 }'
echo "Starting $name at $(date -Is)"
M6_TIMEOUT=5400 bash transformers/model6/docker.sh heads "$source_run/final-cooled.pt" "$name" \
    --lanes 64 --batches 16 --sim-seed 956100
docker ps
M6_TIMEOUT=300 bash transformers/model6/docker.sh head-probe "$name"
echo "Completed $name at $(date -Is)"
