#!/bin/bash
# Host runner. Save only game observations, metrics and the private plugin's own events.
set -euo pipefail
cd "$(dirname "$0")/../.."
label=${1:?new result directory}
checkpoint=${2:?run/step}
loadout=${3:-native}
test "$(<.local-cs2dm/player-mode)" = 1 || { echo "Start the private player server first"; exit 1; }
lens_gain=${4:-1}
[[ $label =~ ^[a-zA-Z0-9_]+$ && $checkpoint =~ ^[a-zA-Z0-9_]+/[0-9]+$ ]]
[[ $loadout == native || $loadout == mixed ]]
test -s "tmp_model6/rl/persistent/$checkpoint.pt"
inference2/arena/arena status
run=.local-cs2dm/results/$label
mkdir -p .local-cs2dm/results
mkdir "$run"
printf '%s %s lens_gain=%s\n' "$checkpoint" "$loadout" "$lens_gain" > "$run/run.txt"
start=$(date --iso-8601=seconds)
logs() {
    docker logs --since "$start" --timestamps arena-server 2>&1 | grep -F '[Arena]' >"$run/server.log" || true
    tail -5 "$run/server.log"
    tail -6 "$run/policy.log"
}
trap logs EXIT
inference2/arena/arena policy --match --control --snapshot --trace --graph --checkpoint "$checkpoint" \
    --loadout "$loadout" --lens-gain "$lens_gain" >"$run/policy.log" 2>&1
for f in .local-cs2dm/bridge/{engaged,observation}.png; do
    if [[ -f $f && $f -nt "$run/run.txt" ]]; then cp "$f" "$run/"; fi
done
mv .local-cs2dm/bridge/trace.npz "$run/"
if [[ .local-cs2dm/bridge/game.mjpg -nt "$run/run.txt" ]]; then
    mv .local-cs2dm/bridge/game.mjpg "$run/"
fi
logs
trap - EXIT
if [[ ${ARENA_MOTION:-0} == 1 ]]; then
    docker exec arena-server timeout 5 cat /tmp/arena-motion.csv >"$run/motion.csv"
    test -s "$run/motion.csv"
fi
docker run --rm --network none --user 1000:1000 --read-only --cap-drop ALL \
    --security-opt no-new-privileges -v "$PWD/inference2/arena:/code:ro" -v "$PWD/$run:/run:ro" \
    --entrypoint timeout 36f9b4f8758d 10 python -B /code/match_report.py /run |tee "$run/result.json"
