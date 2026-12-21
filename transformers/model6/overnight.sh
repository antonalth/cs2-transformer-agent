#!/bin/bash
# Host tmux continuation after the first pass and its action-head comparison.
set -euo pipefail
cd "$(dirname "$0")/../.."
export TZ=Europe/Berlin
deadline=$(date -d "${1:?expected a local date and time}" +%s)
logs=tmp_model6/wsd
runs=${M6_SEVEN:-/mnt/trainingdata/model6-features/seven}/runs
note() { printf '%s %s\n' "$(date -Is)" "$*"; }
check_time() {
    if (( $(date +%s) >= deadline - 90 )); then
        note 'Too little time to launch another pass.'
        exit 0
    fi
}
wait_for_exit() {
    note "Waiting for $1"
    while [[ ! -s $1 ]]; do
        check_time
        sleep 5
    done
    note "$1 returned $(cat "$1")"
}
check_time
test -s "$runs/full01/metrics.jsonl"
test ! -e "$runs/full02"
test ! -e "$runs/full03"
note "Deadline $(date -d "@$deadline" -Is). Continuing full01 after headsFinal."
wait_for_exit "$logs/full01.exit"
test "$(cat "$logs/full01.exit")" = 0
wait_for_exit tmp_model6/heads/headsFinal.exit
# The benchmark uses cooled weights and has no effect on the stable optimizer.
parent=full01
for pass in 2 3; do
    check_time
    name=full0$pass
    test -s "$runs/$parent/latest.pt"
    test -s "$runs/$parent/final-stable.pt"
    tail -1 "$runs/$parent/metrics.jsonl" | grep '"stage": "done"'
    test ! -e "$runs/$name"
    test ! -e "$logs/$name.log"
    test ! -e "$logs/$name.exit"
    docker ps
    nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
    while true; do
        check_time
        jobs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
        containers=$(docker ps --filter name=model6-wsd --filter name=model6-heads -q)
        if [[ -z $jobs && -z $containers ]]; then break; fi
        note 'Waiting for running GPU jobs to release the devices.'
        sleep 15
    done
    note "Launching $name from $parent/latest.pt on all four GPUs."
    # Save just before the deadline. The independent Docker timeout is a backstop.
    rc=0
    M6_TIMEOUT=$((deadline - $(date +%s) - 16)) bash transformers/model6/docker.sh \
        wsd full "$name" --next-pass-from "$parent" --seed "$((60+pass))" \
        --lr 0.0006 --wd 0.05 --warmup 1500 --fused-motion --dev-per-map 16 \
        --log-every 50 --save-every 1000 --until "$((deadline - 35))" \
        > "$logs/$name.log" 2>&1 || rc=$?
    echo "$rc" > "$logs/$name.exit"
    note "$name exited with code $rc"
    if (( rc != 0 )); then tail -30 "$logs/$name.log"; exit "$rc"; fi
    if tail -1 "$runs/$name/metrics.jsonl" | grep -q '"stage": "deadline"'; then
        note "Time limit reached. Saved $runs/$name/latest.pt and deadline-stable.pt."
        exit 0
    fi
    parent=$name
done
