#!/bin/bash
# Isolated demo-to-live evaluation. Both checkpoints and the demo archive are read-only.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$PWD/tmp_model6
mkdir -p "$work/handover"
image=${M6_IMAGE:-sha256:36f9b4f8758d6a21b8f86268ef0428d442ce9955914cf974fa2244c16f507880}
docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
flags=(--rm --pull=never --network none --user "$(id -u):$(id -g)" --read-only --cap-drop=ALL
       --security-opt no-new-privileges --tmpfs /tmp:rw,exec,size=2g --cpus=8 --memory=32g
       --pids-limit=512 -e HOME=/tmp -e USER=model6 -e PYTHONDONTWRITEBYTECODE=1
       -e HF_HUB_OFFLINE=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e PYTHONPATH=/work/lib
       -v "$PWD/transformers/model6:/code/model6:ro" -w /code -v "$work:/work:ro"
       -v "$work/handover:/out" -v "$work/export:/assets:ro"
       -v "$PWD/cs2.c/src/engine:/engine:ro" -v /usr/share/fonts/opentype/inter:/fonts:ro
       -v "${M6_SEVEN:-/mnt/trainingdata/model6-features/seven}:/seven:ro"
       -v "${OPENCS2_ROOT:-/mnt/trainingdata/opencs2}/scenes:/archive/scenes:ro")
action=${1:?prepare, evaluate, report or video}
shift
case "$action" in
    prepare|video|report) flags+=(-e NVIDIA_VISIBLE_DEVICES=void) ;;
    evaluate)
        gpu=${M6_GPU:-0}
        nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
        nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000 {exit 1} END{if(NR!=1)exit 1}'
        flags+=(--gpus "device=$gpu" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
            -v "$PWD/cache/hf/hub/models--facebook--dinov3-vits16-pretrain-lvd1689m:/vision:ro") ;;
    *) exit 2 ;;
esac
exec docker run "${flags[@]}" --name "model6-handover-$action" --entrypoint /usr/bin/timeout "$image" \
    --kill-after=10 480 python -um "model6.handover_${action}" "$@"
