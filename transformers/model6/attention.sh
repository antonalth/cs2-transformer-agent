#!/bin/bash
# Offline analysis of the epoch-two model. Mount the dataset and model read-only.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$PWD/tmp_model6
mkdir -p "$work/attention"
image=${M6_IMAGE:-sha256:36f9b4f8758d6a21b8f86268ef0428d442ce9955914cf974fa2244c16f507880}
docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
flags=(--rm --pull=never --network none --user "$(id -u):$(id -g)" --read-only --cap-drop=ALL
       --security-opt no-new-privileges --tmpfs /tmp:rw,exec,size=2g --cpus=8 --memory=32g
       --pids-limit=512 -e HOME=/tmp -e USER=model6 -e PYTHONDONTWRITEBYTECODE=1
       -e HF_HUB_OFFLINE=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e PYTHONPATH=/work/lib
       -v "$PWD/transformers/model6:/code/model6:ro" -w /code -v "$work:/work:ro"
       -v "$work/attention:/out" -v /usr/share/fonts/opentype/inter:/fonts:ro
       -v "${M6_SEVEN:-/mnt/trainingdata/model6-features/seven}:/seven:ro")
action=${1:?probe, heads, queries, bands, maps or report}
shift
case "$action" in
    report) flags+=(-e NVIDIA_VISIBLE_DEVICES=void) ;;
    probe|maps|heads|queries|bands)
        gpu=${M6_GPU:-0}
        nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
        nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000 {exit 1} END{if(NR!=1)exit 1}'
        flags+=(--gpus "device=$gpu"
            -v "$PWD/cache/hf/hub/models--facebook--dinov3-vits16-pretrain-lvd1689m:/vision:ro") ;;
    *) exit 2 ;;
esac
exec docker run "${flags[@]}" --name "model6-attention-$action" --entrypoint /usr/bin/timeout "$image" \
    --kill-after=10 600 python -um "model6.attention_${action}" "$@"
