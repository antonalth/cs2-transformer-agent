#!/bin/bash
# Evaluate one branch of the overnight runs, keeping identical POVs to dm108.
set -euo pipefail
cd "$(dirname "$0")/../.."
deadline=${1:?Unix deadline}
name=${2:?fresh name}
ck=${3:?end checkpoint}
[[ $name =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ && $ck =~ ^[a-zA-Z_][a-zA-Z0-9_]*/[0-9]+$ ]]
[[ $deadline =~ ^[0-9]+$ ]]
base=tmp_model6/rl/persistent
runner=transformers/model6/rl.sh
log=$base/${name}_job
mkdir "$log"
exec > >(tee -a "$log/schedule.log") 2>&1
trap 'status=$?; echo "$status" > "$log/exit"; echo "Finished with code $status at $(date -Is)"' EXIT
test -s "$base/$ck.pt"
test ! -e "$base/$name"
docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
    awk '$1>1000 {exit 1} END{if(NR!=4)exit 1}'
seconds=$((deadline - $(date +%s) - 25))
((seconds >= 20))
if ((seconds > 900)); then seconds=900; fi
pids=()
for rank in 0 1 2 3; do
    M6_GPU=$rank M6_TIMEOUT=$seconds bash "$runner" dm_loss dm108 "$name" --end "$ck" --rank "$rank" \
        > "$log/gpu$rank.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
((failed == 0))
M6_TIMEOUT=90 bash "$runner" dm_loss_report dm108 "$name" --end "$ck"
