#!/bin/bash
# Keep the independent PPO trainer running. Fit only one copy of C, then shard starts.
set -euo pipefail
cd "$(dirname "$0")/../.."
task=${1:?fit or eval}
[[ $task == fit || $task == eval ]]
step=${2:-730}
[[ $step == 730 || ( $step == 913 && $task == fit ) ]]
dir=tmp_model6/rl/squad7/study19/pro19/null_xy_deep/ppo/sft$step/paired
mkdir -p "$dir"
exec >>"$dir/launcher.log" 2>&1
exec 8>"$dir/lock"
flock -n 8
export M6_REPLAY=scoped-v5 M7_HRTF=steam M7_SOUND=balanced M6_TIMEOUT=2400
launch() {
    local phase=$1 ranks=$2 rc=0 rank pid
    local pids=()
    echo "$phase start $(date -Is)"
    docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
    nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
    if docker ps --filter name=model6-rl-pro_check -q | grep -q .; then
        echo "Another check is active"
        exit 2
    fi
    for ((rank=0;rank<ranks;rank++)); do
        M6_GPU=$rank bash transformers/model6/rl.sh pro_check sft "$phase" "$rank" --step "$step" >>"$dir/$phase-$rank.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    echo "$phase exit $rc $(date -Is)"
    return "$rc"
}
if [[ $task == fit ]]; then
    launch cache 4
    launch train 1
else
    launch eval 4
fi
