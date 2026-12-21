#!/bin/bash
# Follow-up to the observed forecast bias. Same source, batches, LR and intermediate steps.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:?run name}
[[ $name =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]]
root=tmp_model6/rl/squad7/$name
sha256sum -c "$root/resume.sha256"
export M6_TIMEOUT=14400
arms=(A_lite B_lite A_sim B_sim)
for step in "${@:2}"; do
    case "$step" in
      1536) blocks=(0 1) ;;
      4096) blocks=(0 1 2 3) ;;
      *) exit 2 ;;
    esac
    docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
    echo "$(date -Is) compact train $step"
    bash transformers/model6/rl.sh squad7 train "$name" --until "$step" --arms "${arms[@]}"
    echo "$(date -Is) compact eval $step"
    bash transformers/model6/rl.sh squad7 eval "$name" --until "$step" --suite lite --blocks "${blocks[@]}" --arms "${arms[@]}"
    bash transformers/model6/rl.sh squad7_report "$name" --until "$step"
done
echo "$(date -Is) compact complete"
