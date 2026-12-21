#!/bin/bash
# Secondary tests selected after inspecting blocks 0-3. Reuse normal starts on blocks 40-47.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:-static01}
[[ $name =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ && $name != night01 ]]
[[ -s tmp_model6/rl/squad7/$name/confirm4096.json ]]
export M6_TIMEOUT=5400
docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
bash transformers/model6/rl.sh squad7 eval "$name" --until 4096 --suite static_check --blocks {40..47}
bash transformers/model6/rl.sh squad7_report "$name" --until 4096 --suite confirm
echo "$(date -Is) temperature check complete"
bash transformers/model6/rl.sh squad7 empty "$name" --until 4096 --suite empty_check
bash transformers/model6/rl.sh squad7_report "$name" --until 4096 --suite empty_check
bash transformers/model6/rl.sh squad7_report "$name" --until 4096 --suite pooled_static
echo "$(date -Is) follow-up complete"
