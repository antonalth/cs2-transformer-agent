#!/bin/bash
# Host tmux continuation of the already queued pro_after_bc.sh check.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:-pro19}
[[ $name =~ ^pro[a-z0-9_]+$ ]]
dir=tmp_model6/rl/squad7/study19/$name/null_xy_deep
exec >>"$dir/ppo_train.log" 2>&1
trap 'rc=$?; echo "PPO launcher exited with status $rc at $(date -Is)"' EXIT
exec 9>"$dir/ppo_launch.lock"
flock -n 9
echo "Waiting for $name and $name-ppo-check at $(date -Is)"
while tmux has-session -t "=$name" 2>/dev/null || tmux has-session -t "=$name-ppo-check" 2>/dev/null; do
    sleep 30
done
# Both programs signal success only after their Docker workers have exited.
grep -q '^Finished ' "$dir/train.log"
grep -q '^PPO integration passed ' "$dir/ppo_preflight.log"
[[ -s $dir/step48937.pt && ! -e $dir/ppo/latest.pt ]]
python3 - "$dir" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
def last(path,kind):
    return [r for r in map(json.loads,path.open()) if r['event']==kind][-1]
bc=last(root/'events.jsonl','full_stop')
smoke=root/'ppo_smoke_48937'/'events.jsonl'
cfg=last(smoke,'ppo_start')['identity']
end=last(smoke,'ppo_stop')
bench=last(smoke,'ppo_benchmark')
if not (bc['completed'] and bc['step']==cfg['step']==48937 and bc['seen']==cfg['seen']
        and cfg['smoke'] and cfg['world_size']==4 and cfg['version']==2
        and cfg['individual_gamma']==.995 and cfg['rates']['planner']==1e-5
        and end['complete'] and bench['step']==end['step']
        and set(bench['matches'])=={'ffa','tdm','full','late'}):
    raise SystemExit('Incomplete or incompatible PPO preflight')
PY
echo "Starting production PPO at $(date -Is)"
bash transformers/model6/pro_ppo.sh "$name" start
grep -q '"event": "ppo_stop".*"complete": true' "$dir/ppo/events.jsonl"
echo "Production PPO finished at $(date -Is)"
