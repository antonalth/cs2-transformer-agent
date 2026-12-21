#!/bin/bash
# Host tmux entry. Use a fresh name, or --resume after inspecting an interrupted run.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:?run name required}
shift
[[ $name =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]] || exit 2
out=tmp_model6/rl/squad69/$name
resume=0
for flag in "$@"; do
    case "$flag" in
        --resume) resume=1 ;;
        --smoke) ;;
        *) exit 2 ;;
    esac
done
if [[ -e "$out" && $resume != 1 ]]; then
    echo "Run name already exists" >&2
    exit 1
fi
stage() {
    docker ps --format '{{.Names}} {{.Status}}'
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
    echo "$(date -Is) starting $1 for $name"
    M6_TIMEOUT=432000 bash transformers/model6/rl.sh squad69_full "$1" "$name" --large "${@:2}"
}
if [[ ! -s "$out/winner.json" ]]; then
    stage sweep "$@"
fi
[[ -s "$out/winner.json" ]]
if [[ ! -s "$out/bc_complete.pt" ]]; then
    stage bc "$@"
fi
[[ -s "$out/bc_complete.pt" ]]
stage rl "$@"
echo "$(date -Is) finished $name"
