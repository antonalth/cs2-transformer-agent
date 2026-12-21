#!/bin/bash
# Keep each offline training-map build in its own local cache.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p tmp_model6/seven
root=${M6_SEVEN:-/mnt/trainingdata/model6-features/seven}/maps
for map in de_ancient de_anubis de_inferno de_mirage de_nuke de_overpass; do
    [[ -s $root/$map/$map.cs2map ]] && continue
    export M6_EXPORT=$root/$map
    M6_TIMEOUT=1800 bash transformers/model6/docker.sh bake "$map" > "tmp_model6/seven/$map.log" 2>&1 &
done
wait
for map in de_ancient de_anubis de_inferno de_mirage de_nuke de_overpass; do
    test -s "$root/$map/$map.cs2map" || { echo "incomplete $map"; exit 1; }
done
