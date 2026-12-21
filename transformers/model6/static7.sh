#!/bin/bash
# Host tmux. Use the same G200 source and training boundaries as the B_static control.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:-static01}
[[ $name =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ && $name != night01 ]]
root=tmp_model6/rl/squad7/$name
old=tmp_model6/rl/squad7/night01
sha256sum -c "$old/resume.sha256"
mkdir -p "$root/B_static"
for file in resume.pt B_static/step{256,1536,4096}.pt; do
    if [[ ! -e "$root/$file" ]]; then
        ln -sr "$old/$file" "$root/$file"
    fi
    [[ "$root/$file" -ef "$old/$file" ]]
done
export M6_TIMEOUT=11000
arms=(B_static_sim A_static_sim B_goal_sim B_limit_sim)
for step in 256 1536 4096; do
    ready=1
    for arm in "${arms[@]}"; do
        [[ -s "$root/$arm/step$step.pt" ]] || ready=0
    done
    if [[ $ready == 0 ]]; then
        echo "$(date -Is) training through $step"
        docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
        nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
        bash transformers/model6/rl.sh squad7 train "$name" --until "$step" --arms "${arms[@]}"
    fi
done
echo "$(date -Is) training complete"
