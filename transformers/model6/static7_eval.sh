#!/bin/bash
# Host tmux. Resume by omitting finished files, all decisions come from live views.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:-static01}
[[ $name =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ && $name != night01 ]]
root=tmp_model6/rl/squad7/$name
arms=(B_static B_static_sim A_static_sim B_goal_sim B_limit_sim)
for arm in "${arms[@]}"; do
    [[ -s "$root/$arm/step4096.pt" && -s "$root/$arm/step1536.pt" ]]
done
export M6_TIMEOUT=7200
run_suite() {
    echo "$(date -Is) $*"
    docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
    bash transformers/model6/rl.sh "$@"
}
run_suite squad7 eval "$name" --until 4096 --suite static_confirm --blocks 40
run_suite squad7_report "$name" --until 4096 --suite confirm
echo "$(date -Is) replay checks ready"
run_suite squad7 eval "$name" --until 4096 --suite static --blocks 0 1 2 3
run_suite squad7_report "$name" --until 4096 --suite static
echo "$(date -Is) primary complete"
run_suite squad7 empty "$name" --until 4096 --suite static
run_suite squad7_report "$name" --until 4096 --suite empty_static
echo "$(date -Is) navigation complete"
run_suite squad7 eval "$name" --until 4096 --suite static_confirm --blocks {40..47}
run_suite squad7_report "$name" --until 4096 --suite confirm
echo "$(date -Is) confirmation complete"
run_suite squad7 eval "$name" --until 1536 --suite quick --arms "${arms[@]}" --blocks 0 1
run_suite squad7_report "$name" --until 1536 --suite quick
echo "$(date -Is) evaluation complete"
