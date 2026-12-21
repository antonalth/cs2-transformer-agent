#!/bin/bash
# Bounded integration check after the final supervised evaluation has released the GPUs.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:-pro19}
[[ $name =~ ^pro[a-z0-9_]+$ ]]
dir=tmp_model6/rl/squad7/study19/$name/null_xy_deep
exec >>"$dir/ppo_preflight.log" 2>&1
echo "Waiting for supervised job $name at $(date -Is)"
while tmux has-session -t "=$name" 2>/dev/null; do sleep 60; done
grep -q '^Finished ' "$dir/train.log"
grep -q '"event": "full_stop".*"completed": true' "$dir/events.jsonl"
[[ -s $dir/step48937.pt ]]
echo "Checking PPO at $(date -Is)"
bash transformers/model6/pro_ppo.sh "$name" smoke
grep -q '"event": "ppo_stop".*"complete": true' "$dir/ppo_smoke_48937/events.jsonl"
echo "PPO integration passed at $(date -Is)"
