#!/bin/bash
# Host launcher. Every match uses a new private server and a fresh game process.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $# -ge 2 && $(($#%2)) == 0 ]]
arena=inference2/arena/arena
docker ps --format '{{.Names}} {{.Status}}'
while (( $# )); do
    label=$1 checkpoint=$2
    shift 2
    [[ $label =~ ^[a-zA-Z0-9_]+$ && $checkpoint =~ ^[a-zA-Z0-9_]+/[0-9]+$ ]]
    test -s "tmp_model6/rl/persistent/$checkpoint.pt"
    test ! -e ".local-cs2dm/results/$label"
    if docker ps --format '{{.Names}}' | grep -Eq '^arena-(server|policy)$'; then exit 1; fi
    docker exec arena-steam-1 timeout 4 bash -ec 'if pgrep -x cs2; then exit 1; fi'
    PLAY=1 LAN=0 PROBE= RECORD="${RECORD:-1}" "$arena" server
    sleep 4
    docker exec arena-steam-1 timeout 15 bash -ec 'steam steam://run/730 >/tmp/arena-launch.log 2>&1; sleep 4'
    sleep 24
    pid=$(docker exec arena-steam-1 timeout 4 pgrep -x cs2)
    [[ $pid =~ ^[0-9]+$ ]]
    bash inference2/arena/match.sh "$label" "$checkpoint" mixed 1
    test -s ".local-cs2dm/results/$label/result.json"
    if (( $# )); then
        docker exec arena-steam-1 timeout 20 bash -ec '
            test "$(pgrep -x cs2)" = "$1"
            grep -Fxzq -- "-insecure" /proc/"$1"/cmdline
            grep -Fxzq arena_join.cfg /proc/"$1"/cmdline
            kill -TERM "$1"
            for n in {1..30}; do pgrep -x cs2 >/dev/null || exit 0; sleep .5; done
            exit 1' _ "$pid"
        docker stop -t 10 arena-server
    fi
done
