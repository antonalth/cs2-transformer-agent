#!/bin/bash
# Host tmux. Resume by rerunning the same command with the original immutable resume.pt.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:?run name}
[[ $name =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]]
root=tmp_model6/rl/squad7/$name
test -s "$root/resume.pt"
test -s "$root/resume.sha256"
sha256sum -c "$root/resume.sha256"
export M6_TIMEOUT=43200
stage() {
    echo "$(date -Is) $*"
    docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
    bash transformers/model6/rl.sh "$@"
}
for step in 256 1536 4096; do
    for arms in 'A B C D' 'G B_static B_one B_noprev'; do
        read -r -a names <<< "$arms"
        ready=1
        for arm in "${names[@]}"; do
            [[ -s "$root/$arm/step$step.pt" ]] || ready=0
        done
        if [[ $ready == 0 ]]; then
            stage squad7 train "$name" --until "$step" --arms "${names[@]}"
        fi
    done
    case "$step" in
      256) suites=(initial causal); blocks=(0) ;;
      1536) suites=(main causal simplify); blocks=(0 1) ;;
      4096) suites=(main causal simplify); blocks=(0 1 2 3) ;;
    esac
    for suite in "${suites[@]}"; do
        stage squad7 eval "$name" --until "$step" --suite "$suite" --blocks "${blocks[@]}"
    done
    stage squad7_report "$name" --until "$step"
done
echo "$(date -Is) complete"
