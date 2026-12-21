#!/usr/bin/env bash
# Build in a private staging directory. Never truncate a running mixer's mapped PCM.
# Usage: bash tools/model7_audio_bank.sh [new-output-dir]
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
dest=${1:-"$PWD/tmp_model6/audio"}
source_dir=${CS2_AUDIO_ROOT:-"$HOME/cs2-audio"}
image=${M6_IMAGE:-sha256:36f9b4f8758d6a21b8f86268ef0428d442ce9955914cf974fa2244c16f507880}
if [[ -e "$dest" ]]; then
    echo "Output exists. Pass a new directory to keep the current bank available to running jobs." >&2
    exit 1
fi
for path in "$source_dir"/{soundevents,sounds,scripts} "$PWD/tmp_model6/lib" \
            /usr/share/libmysofa/default.sofa /lib/x86_64-linux-gnu/libmysofa.so.1; do
    [[ -e "$path" ]] || { echo "Missing $path" >&2; exit 1; }
done
mkdir -p "$(dirname "$dest")"
stage=$(mktemp -d "$(realpath "$(dirname "$dest")")/.audio-XXXXXXXX")
common=(--rm --name model7-audio-bank --pull=never --network none --user "$(id -u):$(id -g)"
        --read-only --cap-drop=ALL --security-opt no-new-privileges
        --tmpfs /tmp:rw,exec,size=2g --cpus=8 --memory=8g --pids-limit=384
        -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e HOME=/tmp -e USER=model6
        -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2
        -e PYTHONPATH=/work/lib:/code:/tools -v "$PWD/tools:/tools:ro" -w /tmp)
run_stage() {
    docker ps --format '{{.Names}} {{.Status}}'
    timeout 300 docker run "${common[@]}" "$@"
}
# The installed system libmysofa requires a newer glibc than the training image.
run_stage -v "$stage:/work/audio" -v /usr/share/libmysofa:/usr/share/libmysofa:ro \
    -v /lib/x86_64-linux-gnu/libmysofa.so.1:/opt/sofa.so:ro --entrypoint /usr/bin/python \
    "${M6_HRTF_IMAGE:-cs2-arena:desktop}" -Bu /tools/model7_audio_bank.py hrtf --library /opt/sofa.so
code=(-v "$PWD/transformers/model6:/code/model6:ro" -v "$PWD/tmp_model6/lib:/work/lib:ro")
build=("${code[@]}" -v "$stage:/work/audio" -v "$source_dir:/sounds:ro" "$image" python -u)
run_stage "${build[@]}" /tools/model7_audio_bank.py build
run_stage "${build[@]}" -m model6.audio_ambient
run_stage "${code[@]}" -v "$stage:/work/audio:ro" "$image" python -m unittest -v \
    model6.test_audio_mixer model6.test_audio_ambient
mv -T "$stage" "$dest"
echo "Private audio bank ready in $dest"
