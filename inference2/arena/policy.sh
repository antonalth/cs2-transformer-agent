#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=${M6_GPU:-0}
program=policy
state=$PWD/.local-cs2dm
frames=${FRAMES:-$state/frames}
name=arena-policy
mounts=(-v "$frames:/frames:ro" -v "${BRIDGE:-$state/bridge}:/bridge")
if [[ -f $state/player-mode && $(<"$state/player-mode") == 1 ]]; then
    mounts+=(-v "$frames/seat:/seat")
fi
case "${1:-}" in
    --camera-check) program=calibrate; shift ;;
    --sim-check|--scope-eval|--latency-eval|--test-controls|--client-eval|--gate-probe)
        program=${1:2}
        program=${program//-/_}
        name="arena-$program-$gpu"
        shift
        mkdir -p "$state/media"
        mounts=(-v "$PWD/tmp_model6/build:/work/build:ro" -v "$PWD/tmp_model6/export:/assets:ro"
            -v "$state/media:/media")
        ;;
esac
docker ps --format '{{.Names}} {{.Status}}'
exec docker run --rm --init --name "$name" --network none --read-only --user 1000:1000 \
    --group-add 2001 --security-opt no-new-privileges --cap-drop ALL --gpus "device=$gpu" \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics -e HOME=/tmp -e USER=model6 -e HF_HUB_OFFLINE=1 \
    -e PYTHONPATH=/code:/work/lib -e OMP_NUM_THREADS=2 --tmpfs /tmp:exec,size=2g \
    -v "$PWD/transformers/model6:/code/model6:ro" -v "$PWD/inference2/arena:/arena:ro" \
    -v "$PWD/tmp_model6/lib:/work/lib:ro" -v "$PWD/tmp_model6/rl:/out:ro" \
    -v "/mnt/trainingdata/model6-features/seven/runs/full02:/seven/runs/full02:ro" \
    -v "$PWD/cache/hf/hub/models--facebook--dinov3-vits16-pretrain-lvd1689m:/vision:ro" \
    "${mounts[@]}" --entrypoint timeout \
    sha256:36f9b4f8758d6a21b8f86268ef0428d442ce9955914cf974fa2244c16f507880 \
    --kill-after=5 "${TIMEOUT:-900}" python -Bu "/arena/$program.py" "$@"
