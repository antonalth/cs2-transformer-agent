#!/bin/bash
# Run against the existing private, recording-enabled Gamescope player only.
set -euo pipefail
cd "$(dirname "$0")/../.."
label=${1:?new preview name}
[[ $label =~ ^[a-zA-Z0-9_]+$ ]]
test "$(<.local-cs2dm/player-mode)" = 1
test ! -e .local-cs2dm/bridge/game.mjpg
test ! -e .local-cs2dm/bridge/trace.npz
docker exec arena-steam-1 timeout 5 bash -ec '
    pid=$(pgrep -x cs2)
    test "$(cat /frames/seat/record)" = 1
    grep -Fxzq -- "-insecure" /proc/"$pid"/cmdline
    grep -Fxzq arena_join.cfg /proc/"$pid"/cmdline'
inference2/arena/arena status
out=.local-cs2dm/results/$label
mkdir "$out"
start=$(date --iso-8601=seconds)
printf '%s\n' 'dm135_d/20 + roam63a/rank · 120 second private preview' > "$out/run.txt"
TIMEOUT=330 inference2/arena/arena policy --checkpoint dm135_d/20 --roam-rank --no-graph \
    --control --trace --preview --seconds 120 --loadout mixed 2>&1 | tee "$out/policy.log"
docker logs --since "$start" --timestamps arena-server 2>&1 | grep -F '[Arena]' >"$out/server.log"
mv .local-cs2dm/bridge/{trace.npz,game.mjpg} "$out/"
test -s "$out/game.mjpg"
tail -5 "$out/server.log"
