#!/bin/bash
set -euo pipefail
out=${6:?expected baseline, planner and unique output directory}
mkdir "$out"
args=("${@:1:5}" "${@:7}")
pids=()
for rank in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$rank python -um model6.loop "${args[@]}" --rank "$rank" --output "$out" \
        >"$out/$rank.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
tail -n 3 "$out"/*.log
exit "$rc"
