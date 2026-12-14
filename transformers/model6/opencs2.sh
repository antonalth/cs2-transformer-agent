#!/bin/bash
# Host launcher. Start download before extraction, in separate host tmux sessions.
set -euo pipefail
cd "$(dirname "$0")/../.."
data=${OPENCS2_ROOT:-/mnt/trainingdata/opencs2}
case ${1:-} in
    download)
        mkdir -p "$data"/{demos,scenes,logs}
        if [[ ! -s "$data/manifest.json" ]]; then
            curl -fsSL --max-time 60 --retry 3 'https://huggingface.co/api/datasets/blanchon/opencs2_dataset_demo?blobs=true' -o "$data/manifest.json.tmp"
            mv -n "$data/manifest.json.tmp" "$data/manifest.json"
        fi
        exec python3 -u transformers/model6/download_opencs2.py "$data" >>"$data/logs/download.log" 2>&1 ;;
    extract)
        docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
        test -f "$data/download.lock"
        if [[ -n $(docker ps -aq --filter name=^/model6-opencs2$) ]]; then
            echo "model6-opencs2 already exists" >&2
            exit 1
        fi
        exec docker run --rm --pull=never --name model6-opencs2 --network none \
            --user "$(id -u):$(id -g)" --cap-drop=ALL --security-opt no-new-privileges \
            --read-only --tmpfs /tmp:rw,size=2g --cpus=12 --memory=40g --pids-limit=384 \
            -e USER=model6 -e HOME=/tmp -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
            -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
            -e PYTHONPATH=/work/lib -e RAYON_NUM_THREADS=2 -e POLARS_MAX_THREADS=2 \
            -v "$PWD/transformers/model6:/code/model6:ro" -v "$PWD/tmp_model6/lib:/work/lib:ro" \
            -v "$data:/input:ro" -v "$data/scenes:/scenes" -w /code --entrypoint /usr/bin/timeout \
            "${M6_IMAGE:-sha256:36f9b4f8758d6a21b8f86268ef0428d442ce9955914cf974fa2244c16f507880}" \
            --kill-after=15 72h python -um model6.extract_opencs2 \
            >"$data/conversions.jsonl" 2>>"$data/logs/extract.log" ;;
    status)
        jq -r '[.siblings[] | select(.rfilename | endswith(".dem"))] |
            "Target \(length) demos, \(map(.size) | add) bytes"' "$data/manifest.json"
        for pattern in 'demos/*.dem' 'demos/*.part' 'scenes/*.npz'; do
            printf '%s ' "$pattern"
            find "$data/${pattern%/*}" -name "${pattern#*/}" -printf '%s\n' | awk '{s+=$1} END{printf "%d files, %.2f GB\n",NR,s/1e9}'
        done
        if [[ -s "$data/conversions.jsonl" ]]; then
            jq -s -r 'map(.windows_64) | add |
                "\(.) windows, \(. / 900 * 10 | floor / 10) POV-hours before splitting"' "$data/conversions.jsonl"
        fi
        tail -n 2 "$data/logs/download.log" "$data/logs/extract.log" ;;
    *) echo "usage: $0 download|extract|status" >&2; exit 2 ;;
esac
