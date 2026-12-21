#!/bin/bash
# Start inside a new host tmux session. Each stage runs in a fresh offline container.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:?run name}
[[ $name =~ ^[a-zA-Z][a-zA-Z_0-9]*$ ]] || exit 2
out=tmp_model6/rl
launch=transformers/model6/rl.sh
stage=start
trap 'rc=$?; echo "$(date -Is) exit $rc stage $stage"' EXIT

function run_team_stage() {
    stage=$1
    local seconds=$2
    shift 2
    echo "$(date -Is) start $stage"
    docker ps --format '{{.Names}} {{.Status}}'
    M6_TIMEOUT=$seconds bash "$launch" "$@"
    echo "$(date -Is) finished $stage"
}

if [[ -n ${M67_FIRST_CACHE_SESSION:-} ]]; then
    stage=wait_for_initial_features
    while tmux has-session -t "=$M67_FIRST_CACHE_SESSION" 2>/dev/null; do sleep 2; done
    grep -qx 'status=0' "$out/$M67_FIRST_CACHE_SESSION.log"
else
    run_team_stage cache0 7200 squad67_cache --wave 0
fi
# Validation produces its own weights and never contributes to the production run.
pilot="${name}_check${M67_CHECK_SUFFIX:-}"
run_team_stage check_bc 600 squad67 bc "$pilot" --smoke
run_team_stage check_rl 900 squad67 rl "$pilot" --smoke --worlds 12 --dm 1 --rounds 1
for wave in {0..8}; do
    if (( wave > 0 )); then
        run_team_stage "cache$wave" 10800 squad67_cache --wave "$wave"
    fi
    run_team_stage "bc$wave" 5400 squad67 bc "$name" --wave "$wave"
done
run_team_stage rl 21600 squad67 rl "$name" --worlds 12 --dm 32 --rounds 24
stage=done
