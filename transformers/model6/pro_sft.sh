#!/bin/bash
# Host tmux. Each rank has an independent set of SFT weights.
set -euo pipefail
cd "$(dirname "$0")/../.."
task=${1:?cache, train, eval or vision}
name=${2:-paired}
[[ $task =~ ^(cache|train|eval|vision)$ && $name =~ ^[a-z][a-z0-9_]+$ ]]
dir=tmp_model6/rl/squad7/study19/pro19/null_xy_deep/ppo/sft326
mkdir -p "$dir/$name"
exec >>"$dir/$name/launcher.log" 2>&1
exec 8>"$dir/lock"
flock -n 8
echo "$task start $(date -Is)"
docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
if docker ps --filter name=model6-rl-pro_check -q | grep -q .; then
    echo "Another check is active"
    exit 2
fi
export M6_REPLAY=scoped-v5 M7_HRTF=steam M7_SOUND=balanced M6_TIMEOUT=3600
pids=()
for rank in 0 1 2 3; do
    M6_GPU=$rank bash transformers/model6/rl.sh pro_check sft "$task" "$rank" --name "$name" >>"$dir/$name/$task-$rank.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
echo "$task exit $rc $(date -Is)"
exit "$rc"
