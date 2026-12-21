#!/bin/bash
# Host launcher. Keep the four workers, shared NCCL transport and timeout in one container.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:?new run identifier}
checkpoint=${2:?parent run/milestone}
[[ $name =~ ^[a-zA-Z][a-zA-Z0-9_]*$ && $checkpoint =~ ^[a-zA-Z][a-zA-Z0-9_]*/[0-9]+$ ]]
root=tmp_model6/rl/persistent
[[ -s $root/$checkpoint.pt && ! -e $root/$name && ! -e $root/$name.log ]]
session="m64_$name"
tmux new-session -d -s "$session" -c "$PWD" \
    "M6_GPU=all M6_TIMEOUT=9000 bash transformers/model6/rl.sh dm4 '$name' \
      --checkpoint '$checkpoint' --minutes 120 --interval 30 --level medium \
      --worlds 3 --steps 128 2>&1 | tee '$root/$name.log'"
echo "Session $session, outputs $root/$name"
