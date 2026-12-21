#!/bin/bash
# Secondary comparison on fresh games, isolated from the selection results.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:?run name}
[[ $name =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]]
export M6_TIMEOUT=5400
docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
echo "$(date -Is) fresh seeds"
bash transformers/model6/rl.sh squad7 eval "$name" --until 4096 --suite confirm --blocks {20..27}
bash transformers/model6/rl.sh squad7_report "$name" --until 4096 --suite confirm
echo "$(date -Is) compact navigation"
bash transformers/model6/rl.sh squad7 empty "$name" --until 4096 --suite lite
bash transformers/model6/rl.sh squad7_report "$name" --until 4096 --suite empty_lite
echo "$(date -Is) confirmation complete"
