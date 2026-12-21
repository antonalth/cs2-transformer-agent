#!/bin/bash
# Recompute the comparison entirely offline. Result directories are read-only.
set -euo pipefail
cd "$(dirname "$0")/../.."
prefix=${1:-dm135}
[[ $prefix =~ ^[a-zA-Z][a-zA-Z0-9_]*$ ]]
state=$PWD/.local-cs2dm
docker ps --format '{{.Names}} {{.Status}}'
docker run --rm --init --name arena-human-audit --network none --read-only --user 1000:1000 \
    --cap-drop ALL --security-opt no-new-privileges --tmpfs /tmp:size=256m --cpus=8 \
    -e PYTHONPATH=/pkg:/lib-m6 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$PWD/inference2/arena:/code:ro" -w /code -v "$PWD/transformers/model6:/pkg/model6:ro" \
    -v "$PWD/tmp_model6/lib:/lib-m6:ro" -v "$PWD/tmp_model6/rl:/out:ro" \
    -v "${M6_SEVEN:-/mnt/trainingdata/model6-features/seven}:/seven:ro" \
    -v "${OPENCS2_ROOT:-/mnt/trainingdata/opencs2}/scenes:/archive/scenes:ro" \
    -v "$state/results:/results:ro" -v "$state/media:/media" -v /usr/share/fonts/truetype/dejavu:/fonts:ro \
    --entrypoint timeout sha256:36f9b4f8758d6a21b8f86268ef0428d442ce9955914cf974fa2244c16f507880 \
    400 bash -ec '
    python -B -m unittest test_match_report test_human_motion
    python -B test_controls.py
    python -B human_motion.py
    python -B human_motion.py human_{a,b,c,d,parent}
    if [[ ! -s /media/human-review.mp4 || ! -s /media/human-review.json ]]; then
        python -B human_video.py human_{a,b,c,d}
    fi
    python -B human_report.py --prefix "$1"
    ' _ "$prefix"
