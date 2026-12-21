#!/bin/bash
# Invoke inside a new host tmux session. Each stage runs in a disposable container.
set -euo pipefail
cd "$(dirname "$0")/../.."
export M6_REPLAY=scoped-v5 M7_HRTF=steam M7_SOUND=balanced
dir=tmp_model6/rl/squad7/study19/logs
mkdir -p "$dir"
end=${STUDY_END:-$(date -d '2026-12-19 12:59:00 CET' +%s)}
stage() {
    local label=$1 limit=$2 remain
    shift 2
    remain=$(( end - $(date +%s) ))
    (( remain>60 )) || return 88
    if (( remain<limit )); then limit=$remain; fi
    echo "$(date -Is) $label $*" | tee -a "$dir/jobs"
    docker ps --format '{{.Names}} {{.Command}}'
    if docker ps --filter name=model6-rl-squad7-cpu -q | grep -q .; then
        echo 'A model training container is already running' >&2
        return 2
    fi
    local status=0
    M6_TIMEOUT=$limit bash transformers/model6/rl.sh squad7 study "$@" --stereo >"$dir/$label.log" 2>&1 || status=$?
    echo "$status" >"$dir/$label.exit"
    echo "$(date -Is) $label exited $status" | tee -a "$dir/jobs"
    if (( status!=0 )); then tail -50 "$dir/$label.log"; return "$status"; fi
}
case "$1" in
    screen)
        while [[ ! -e $dir/prepare.exit ]]; do sleep 5; done
        [[ $(cat "$dir/prepare.exit") == 0 ]]
        stage smoke 240 smoke smoke --steps 3 --arms null_xy_spec null_xy_head_deep null_xy_channel null_xy_branch --blocks 90 --modes cool
        stage old 3200 fit screen --arms legacy direct pooled classic
        stage location 3200 fit screen --arms null xy null_xy null_xy_boost
        stage gates 3200 fit screen --arms null_xy_head null_xy_channel null_xy_vgate null_xy_branch
        stage capacity 3200 fit screen --arms null_xy_wide null_xy_glu null_xy_max null_xy_hold
        stage audio 3200 fit screen --arms null_xy_silent null_xy_deep null_xy_audiogain null_xy_spec
        stage wav 1600 recorded screen --arms direct
        stage recorded 900 realaudio screen --arms null_xy null_xy_deep null_xy_audiogain null_xy_spec
        ;;
    repeat)
        while [[ ! -e $dir/screen.exit ]]; do sleep 8; done
        [[ $(cat "$dir/audio.exit") == 0 ]]
        stage verify1 700 full verifyddp --arms direct --until 2
        stage verify2 800 full verifyddp --arms direct --until 8 --resume
        stage archive 900 eval screen --arms archive --parallel --blocks 101 102 103 104 --steps 4096
        stage rbase 3200 fit repeat --seed 2441 --arms pooled classic legacy direct
        stage rloc 3200 fit repeat --seed 2441 --arms null_xy null_xy_boost null xy
        stage rgate 3200 fit repeat --seed 2441 --arms null_xy_vgate null_xy_branch null_xy_head null_xy_channel
        stage rcap 3200 fit repeat --seed 2441 --arms null_xy_max null_xy_hold null_xy_wide null_xy_glu
        stage raud 3200 fit repeat --seed 2441 --arms null_xy_audiogain null_xy_spec null_xy_silent null_xy_deep
        stage rrecorded 900 realaudio repeat --seed 2441 --arms null_xy null_xy_deep null_xy_audiogain null_xy_spec
        ;;
    followup)
        # Isolate access to the planner, sharing between seats, and planner depth.
        stage planner1 3200 fit screen --arms direct_slim direct_solo direct_flat null_sink
        stage planner2 3200 fit repeat --seed 2441 --arms direct_flat null_sink direct_slim direct_solo
        # Separate the acoustic choice from the spatial detector read.
        stage stereo1 3200 fit screen --arms direct_level direct_spec direct_deep direct_silent
        stage stereo2 3200 fit repeat --seed 2441 --arms direct_deep direct_silent direct_level direct_spec
        stage real1 900 realaudio screen --arms direct direct_level direct_deep direct_spec
        stage real2 900 realaudio repeat --seed 2441 --arms direct direct_level direct_deep direct_spec
        ;;
    run)
        shift
        stage "$@"
        ;;
    *) exit 2 ;;
esac
