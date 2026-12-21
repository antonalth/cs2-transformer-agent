#!/bin/bash
# Run in a new host tmux session. Each stage has its own offline Docker container.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:?run name required}
[[ $name =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ && $# -le 2 && ( -z ${2:-} || ${2:-} == --resume ) ]] || exit 2
out=tmp_model6/rl/squad69/$name
if [[ -e "$out" && ${2:-} != --resume ]]; then
    echo "Run name already exists" >&2
    exit 1
fi
stage() {
    docker ps --format '{{.Names}} {{.Status}}'
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
    M6_TIMEOUT=259200 bash transformers/model6/rl.sh squad69_full "$@"
}
if [[ ! -s "$out/bc_complete.pt" ]]; then
    stage bc "$@"
fi
[[ -s "$out/bc_complete.pt" ]]
stage rl "$@"
