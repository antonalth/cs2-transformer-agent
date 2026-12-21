#!/bin/bash
# Host tmux. Independent weights, one branch per device, no DDP gradient sharing.
set -euo pipefail
cd "$(dirname "$0")/../.."
run=${1:?name}
shift
task=train
if [[ ${1:-} == standard ]]; then
    task=standard
    shift
fi
[[ $run =~ ^[a-z][a-z0-9_]+$ ]]
dir=tmp_model6/rl/squad7/study19/pro19/null_xy_deep/ppo/duel
[[ -s $dir/parent.json && -s $dir/style.pt ]]
mkdir -p "$dir/$run"
exec >>"$dir/$run/launcher.log" 2>&1
exec 8>"$dir/$run/lock"
flock -n 8
date -Is
docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
if docker ps --filter name=model6-rl-pro_check -q | grep -q .; then
    echo "Another check is active"
    exit 2
fi
export M6_REPLAY=scoped-v5 M7_HRTF=steam M7_SOUND=balanced M6_TIMEOUT=5400
arms=(A B C D)
pids=()
for rank in 0 1 2 3; do
    arm=${arms[$rank]}
    if [[ $task == train && -s $dir/$run/$arm/events.jsonl ]] && grep -q '"event": "complete"' "$dir/$run/$arm/events.jsonl"; then
        continue
    fi
    M6_GPU=$rank bash transformers/model6/rl.sh pro_check duel "$task" "$rank" --run "$run" "$@" >>"$dir/$run/$arm.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
echo "$task exit $rc $(date -Is)"
if ((rc)); then exit "$rc"; fi
if [[ $task == train ]]; then
    bash transformers/model6/rl.sh squad7_report duel report --run "$run"
else
    bash transformers/model6/rl.sh squad7_report duel combined --run "$run"
fi
echo "Report finished $(date -Is)"
