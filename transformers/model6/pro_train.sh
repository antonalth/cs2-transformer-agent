#!/bin/bash
# Host tmux entry point. Run one full pass with fresh weights unless explicitly resumed.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:-pro19}
arm=null_xy_deep
[[ $name =~ ^pro[a-z0-9_]+$ ]]
dir=tmp_model6/rl/squad7/study19/$name/$arm
export M6_REPLAY=scoped-v5 M7_HRTF=steam M7_SOUND=balanced
mkdir -p "$dir"
exec >>"$dir/train.log" 2>&1
stage() {
    local timeout=$1; shift
    date -Is
    docker ps --format '{{.Names}} {{.Command}}'
    if docker ps --filter name=model6-rl-squad7-cpu -q | grep -q .; then
        echo "Existing trainer detected"
        return 2
    fi
    M6_TIMEOUT=$timeout bash transformers/model6/rl.sh squad7 study "$@" --stereo
}
cursor=0
resume=()
if [[ ${2:-} == resume ]]; then
    [[ -s $dir/latest.pt ]]
    resume=(--resume)
    cursor=$(grep '"event": "save"' "$dir/events.jsonl" | tail -1 | sed -E 's/.*"step": ([0-9]+).*/\1/')
elif [[ -e $dir/latest.pt || -e $dir/events.jsonl ]]; then
    echo "Choose a new run directory or explicitly resume"
    exit 1
fi
# Do not alter the WSD schedule or use test starts for intermediate decisions.
for stop in 2000 6000 12000 20000 32000 40000 48937; do
    (( stop>cursor )) || continue
    stage 86400 full "$name" --seed 70619 --arms "$arm" --pro --until "$stop" "${resume[@]}"
    [[ -s $dir/step$stop.pt ]]
    resume=(--resume)
    if (( stop==48937 )); then
        grep -q '"event": "full_stop".*"completed": true' "$dir/events.jsonl"
        echo "Full supervised pass complete at $(date -Is)"
        blocks=(111 112 113 114 115 116 117 118)
        split=test
    else
        blocks=(105 106 107 108)
        split=dev
    fi
    # A failed optional benchmark must not lose the next segment of training.
    stage 1800 eval "$name" --arms "$arm" --parallel --steps "$stop" --blocks "${blocks[@]}" --split "$split" ||
        echo "WARNING evaluation failed at $stop"
    if (( stop==12000 || stop==32000 || stop==48937 )); then
        stage 1800 eval "$name" --arms "$arm" --parallel --steps "$stop" --blocks "${blocks[@]:0:4}" --split "$split" --kinds full late --probes ||
            echo "WARNING round evaluation failed at $stop"
    fi
done
echo "Finished $(date -Is)"
