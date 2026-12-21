#!/bin/bash
# Explicit smoke, start and resume entry points. Run under a separate host tmux.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:-pro19}
stage=${2:-smoke}
step=${3:-48937}
[[ $name =~ ^pro[a-z0-9_]+$ && $step =~ ^[0-9]+$ ]]
dir=tmp_model6/rl/squad7/study19/$name/null_xy_deep
[[ -s $dir/step$step.pt ]]
export M6_REPLAY=scoped-v5 M7_HRTF=steam M7_SOUND=balanced
docker ps --format '{{.Names}} {{.Command}}'
if docker ps --filter name=model6-rl-squad7-cpu -q | grep -q .; then
    echo "A training container is already running"
    exit 2
fi
run() {
    M6_TIMEOUT=$1 bash transformers/model6/rl.sh squad7 ppo "$name" --stereo --step "$step" "${@:2}"
}
case "$stage" in
    smoke) run 1800 --smoke ;;
    smoke-resume) run 1800 --smoke --resume ;;
    start) run 345600 ;;
    resume) run 345600 --resume ;;
    combat-start) run 345600 --combat913 ;;
    combat-resume) run 345600 --combat913 --resume ;;
    switch-sticky50)
        [[ ${4:-} =~ ^[1-9][0-9]*$ ]]
        run 345600 --resume --switch-sticky50-at "$4" ;;
    *) echo "Use smoke, smoke-resume, start, resume, combat-start, combat-resume or switch-sticky50"; exit 2 ;;
esac
